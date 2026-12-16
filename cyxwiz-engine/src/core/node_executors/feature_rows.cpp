#include "feature_rows.h"
#include "../arrow_number.h"

#include <arrow/compute/api.h>

#include <algorithm>
#include <cmath>

namespace cyxwiz {
namespace {
constexpr int64_t kFeatureBlock = 4096;

// One cursor per selected column. A chunk ending in one column must not
// force a slice and a fresh cast of every other column.
struct FeatureColumn {
    explicit FeatureColumn(const std::shared_ptr<arrow::ChunkedArray>& source) : chunks(source) {}

    arrow::Status Load() {
        while (next < chunks->num_chunks() && start == chunks->chunk(next)->length()) {
            ++next;
            start = 0;
        }
        if (next == chunks->num_chunks()) return arrow::Status::Invalid("Incomplete feature column");
        const auto& chunk = chunks->chunk(next);
        values = chunk;
        index = start;
        remaining = chunk->length() - start;
        const auto type = chunk->type_id();
        // Widen small integers and floats directly. Keep Arrow's checked
        // conversion for 64-bit integers and less common input types.
        if (!IsArrowNumber(type) || type == arrow::Type::HALF_FLOAT ||
            type == arrow::Type::INT64 || type == arrow::Type::UINT64) {
            remaining = std::min(remaining, kFeatureBlock);
            ARROW_ASSIGN_OR_RAISE(values, arrow::compute::Cast(*chunk->Slice(start, remaining), arrow::float64()));
            index = 0;
        }
        start += remaining;
        return arrow::Status::OK();
    }

    std::shared_ptr<arrow::ChunkedArray> chunks;
    int next = 0;
    int64_t start = 0;
    std::shared_ptr<arrow::Array> values;
    int64_t index = 0;
    int64_t remaining = 0;
};
}  // namespace

arrow::Status ReadFeatureRows(const std::shared_ptr<arrow::Table>& table, const std::vector<std::string>& names,
                              const std::string& op_name, bool standardise, FeatureRows& out,
                              const std::function<bool()>& cancelled) {
    out = FeatureRows{};
    if (!table) return arrow::Status::Invalid(op_name + ": input table is null");
    out.total = table->num_rows();
    const size_t d = names.size();
    std::vector<FeatureColumn> columns;
    columns.reserve(d);
    for (const auto& name : names) {
        const auto column = table->GetColumnByName(name);
        if (!column) return arrow::Status::KeyError(op_name + ": feature column '" + name + "' not found");
        if (column->length() != out.total)
            return arrow::Status::Invalid(op_name + ": feature '" + name + "' has a different row count");
        columns.emplace_back(column);
    }
    std::vector<double> features;
    std::vector<double> mean(standardise ? d : 0, 0.0);
    int64_t offset = 0;
    while (offset < out.total) {
        if (cancelled && cancelled()) return arrow::Status::Cancelled(op_name + ": cancelled while reading features");
        int64_t count = std::min(kFeatureBlock, out.total - offset);
        for (auto& column : columns) {
            if (!column.remaining) ARROW_RETURN_NOT_OK(column.Load());
            count = std::min(count, column.remaining);
        }
        for (int64_t r = 0; r < count; ++r) {
            features.clear();
            features.reserve(d);
            for (const auto& column : columns) {
                const double value = ArrowNumberAt(*column.values, column.index + r);
                if (!std::isfinite(value)) break;
                features.push_back(value);
            }
            if (features.size() != d) continue;
            if (standardise) {
                for (size_t j = 0; j < d; ++j) mean[j] += features[j];
            }
            out.data.push_back(std::move(features));
            out.rows.push_back(offset + r);
        }
        for (auto& column : columns) {
            column.index += count;
            column.remaining -= count;
        }
        offset += count;
    }
    if (!standardise || out.data.empty()) return arrow::Status::OK();
    // Traverse rows in storage order. Each column's reductions keep the
    // original addition order while the row data is still in cache.
    const double n = static_cast<double>(out.data.size());
    for (double& value : mean) value /= n;
    std::vector<double> sd(d, 0.0);
    for (const auto& row : out.data) {
        for (size_t j = 0; j < d; ++j) {
            const double delta = row[j] - mean[j];
            sd[j] += delta * delta;
        }
    }
    for (size_t j = 0; j < d; ++j) {
        sd[j] = std::sqrt(sd[j] / n);  // population SD
        if (!(sd[j] > 0.0))
            return arrow::Status::Invalid(op_name + ": feature '" + names[j] + "' has the same value in every row, so it cannot be standardised");
    }
    for (auto& row : out.data)
        for (size_t j = 0; j < d; ++j) row[j] = (row[j] - mean[j]) / sd[j];
    return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::Table>> AppendFittedInt32(const std::shared_ptr<arrow::Table>& table, const std::string& name,
                                                               const std::vector<int64_t>& rows, const std::vector<int>& values) {
    if (rows.size() != values.size()) return arrow::Status::Invalid("AppendFittedInt32: " + name + " has a value per fitted row");
    arrow::Int32Builder builder;
    ARROW_RETURN_NOT_OK(builder.Reserve(table->num_rows()));
    size_t next = 0;
    for (int64_t r = 0; r < table->num_rows(); ++r) {
        if (next < rows.size() && rows[next] == r) ARROW_RETURN_NOT_OK(builder.Append(values[next++]));
        else ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
    ARROW_ASSIGN_OR_RAISE(auto array, builder.Finish());
    return table->AddColumn(table->num_columns(), arrow::field(name, arrow::int32()), std::make_shared<arrow::ChunkedArray>(array));
}

arrow::Result<std::shared_ptr<arrow::Table>> AppendFittedColumns(const std::shared_ptr<arrow::Table>& table,
                                                                 const std::vector<std::string>& names,
                                                                 const std::vector<int64_t>& rows,
                                                                 const std::vector<std::vector<double>>& values) {
    if (rows.size() != values.size()) return arrow::Status::Invalid("AppendFittedColumns: a value row per fitted row");
    std::shared_ptr<arrow::Table> result = table;
    for (size_t k = 0; k < names.size(); ++k) {
        arrow::DoubleBuilder builder;
        ARROW_RETURN_NOT_OK(builder.Reserve(table->num_rows()));
        size_t next = 0;
        for (int64_t r = 0; r < table->num_rows(); ++r) {
            if (next < rows.size() && rows[next] == r) {
                const auto& v = values[next++];
                ARROW_RETURN_NOT_OK(k < v.size() ? builder.Append(v[k]) : builder.AppendNull());
            } else {
                ARROW_RETURN_NOT_OK(builder.AppendNull());
            }
        }
        ARROW_ASSIGN_OR_RAISE(auto array, builder.Finish());
        ARROW_ASSIGN_OR_RAISE(result, result->AddColumn(result->num_columns(), arrow::field(names[k], arrow::float64()),
                                                         std::make_shared<arrow::ChunkedArray>(array)));
    }
    return result;
}

}  // namespace cyxwiz
