#include "data_studio_results.h"

#include "arrow_number.h"
#include "test_predictions_table.h"

#include <arrow/api.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>

namespace cyxwiz::studio {

namespace fs = std::filesystem;

namespace {

// The error columns of a regression table: "error", or "error_0", "error_1", ...
std::vector<std::string> ErrorColumns(const std::shared_ptr<arrow::Table>& table) {
    if (table->GetColumnByName("error")) return {"error"};
    std::vector<std::string> names;
    for (int t = 0; table->GetColumnByName("error_" + std::to_string(t)); ++t) names.push_back("error_" + std::to_string(t));
    return names;
}

std::string Number(double x) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", x);
    return buf;
}

}  // namespace

TestRowErrors RowErrorsFromPredictions(const std::shared_ptr<arrow::Table>& table) {
    TestRowErrors out;
    if (!table) {
        out.error = "no test predictions";
        return out;
    }
    if (const auto metadata = table->schema()->metadata()) {
        const int at = metadata->FindKey(kTestPredictionsSourceKey);
        if (at >= 0) out.source_dataset = metadata->value(at);
    }
    if (out.source_dataset.empty() || table->num_rows() == 0 || !table->GetColumnByName("row_id")) {
        out.error = "this test run did not record which rows of the dataset it tested";
        return out;
    }
    if (!ReadPredictionIntegers(*table, "row_id", out.row_ids) ||
        std::any_of(out.row_ids.begin(), out.row_ids.end(), [](int64_t id) { return id < 0; })) {
        out.error = "row_id must contain non-negative whole numbers";
        return out;
    }
    const size_t rows = out.row_ids.size();
    out.errors.assign(rows, 0.0);
    out.classifier = table->GetColumnByName("true_class") != nullptr;
    if (out.classifier) {
        std::vector<int64_t> truth, pred;
        if (!ReadPredictionIntegers(*table, "true_class", truth) ||
            !ReadPredictionIntegers(*table, "predicted_class", pred)) {
            out.error = "true_class and predicted_class must contain whole numbers";
            return out;
        }
        for (size_t i = 0; i < rows; ++i) {
            if (truth[i] < 0 || pred[i] < 0) {
                out.error = "a class index is negative";
                return out;
            }
            out.errors[i] = truth[i] == pred[i] ? 0.0 : 1.0;
        }
    } else {
        const auto names = ErrorColumns(table);
        if (names.empty()) {
            out.error = "the table has no regression error columns";
            return out;
        }
        // Accumulate each chunk directly. Keep row alignment even when a
        // target is missing, so gathering still uses the original row IDs.
        std::vector<size_t> counts(rows);
        for (const auto& name : names) {
            const auto column = table->GetColumnByName(name);
            if (!IsArrowNumber(column->type()->id()) || column->length() != table->num_rows()) {
                out.error = "'" + name + "' is not a complete number column";
                return out;
            }
            size_t row = 0;
            for (const auto& chunk : column->chunks()) {
                for (int64_t i = 0; i < chunk->length(); ++i, ++row) {
                    const double value = ArrowNumberAt(*chunk, i);
                    if (std::isnan(value)) continue;
                    if (!std::isfinite(value)) {
                        out.error = "'" + name + "' contains an infinite error";
                        return out;
                    }
                    out.errors[row] += std::abs(value);
                    ++counts[row];
                }
            }
        }
        bool measured = false;
        for (size_t i = 0; i < rows; ++i) {
            if (counts[i]) {
                out.errors[i] /= static_cast<double>(counts[i]);
                measured = true;
            } else {
                out.errors[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
        if (!measured) {
            out.error = "no test row has a measured error";
            return out;
        }
    }
    out.ok = true;
    return out;
}

// ---- ColumnGatherer ---------------------------------------------------------

namespace {

bool IsArrowInteger(arrow::Type::type id) {
    switch (id) {
        case arrow::Type::INT8: case arrow::Type::INT16: case arrow::Type::INT32: case arrow::Type::INT64:
        case arrow::Type::UINT8: case arrow::Type::UINT16: case arrow::Type::UINT32: case arrow::Type::UINT64:
            return true;
        default:
            return false;
    }
}

// An integer array's value at `i` as its exact digits (a double holds integers
// exactly only up to 2^53).
template <typename ArrayType>
std::string DigitsOf(const arrow::Array& array, int64_t i) {
    char buf[24];
    const auto end = std::to_chars(buf, buf + sizeof(buf), static_cast<const ArrayType&>(array).Value(i));
    return std::string(buf, end.ptr);
}

std::string IntegerDigits(const arrow::Array& array, int64_t i) {
    switch (array.type_id()) {
        case arrow::Type::INT8: return DigitsOf<arrow::Int8Array>(array, i);
        case arrow::Type::INT16: return DigitsOf<arrow::Int16Array>(array, i);
        case arrow::Type::INT32: return DigitsOf<arrow::Int32Array>(array, i);
        case arrow::Type::INT64: return DigitsOf<arrow::Int64Array>(array, i);
        case arrow::Type::UINT8: return DigitsOf<arrow::UInt8Array>(array, i);
        case arrow::Type::UINT16: return DigitsOf<arrow::UInt16Array>(array, i);
        case arrow::Type::UINT32: return DigitsOf<arrow::UInt32Array>(array, i);
        case arrow::Type::UINT64: return DigitsOf<arrow::UInt64Array>(array, i);
        default: return std::string();
    }
}

}  // namespace

ColumnGatherer::ColumnGatherer(const std::vector<int64_t>& row_ids, bool exact_integers)
    : row_ids_(row_ids), order_(row_ids.size()), exact_integers_(exact_integers) {
    // Monotone selections already have a traversal order. Equal IDs
    // land in separate output slots and can be visited in either order.
    if (std::is_sorted(row_ids_.rbegin(), row_ids_.rend())) {
        std::iota(order_.rbegin(), order_.rend(), size_t{0});
    } else {
        std::iota(order_.begin(), order_.end(), size_t{0});
        if (!std::is_sorted(row_ids_.begin(), row_ids_.end()))
            std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) { return row_ids_[a] < row_ids_[b]; });
    }
    column_.valid.assign(row_ids_.size(), 0);
}

bool ColumnGatherer::Add(const std::shared_ptr<arrow::ChunkedArray>& piece, std::string& error) {
    if (!piece) {
        error = "the column could not be read";
        return false;
    }
    if (!typed_) {
        const auto& type = piece->type();
        if (arrow::is_nested(type->id()) || type->id() == arrow::Type::BINARY || type->id() == arrow::Type::LARGE_BINARY) {
            error = "a " + type->ToString() + " column cannot be sliced by value";
            return false;
        }
        column_.numeric = IsArrowNumber(type->id());
        column_.integer = exact_integers_ && column_.numeric && IsArrowInteger(type->id());
        if (column_.numeric) column_.numbers.assign(row_ids_.size(), 0.0);
        if (!column_.numeric || column_.integer) column_.labels.assign(row_ids_.size(), std::string());
        typed_ = true;
    }
    int64_t chunk_start = offset_;
    for (const auto& chunk : piece->chunks()) {
        const int64_t chunk_end = chunk_start + chunk->length();
        while (cursor_ < order_.size() && row_ids_[order_[cursor_]] < chunk_end) {
            const size_t at = order_[cursor_++];
            const int64_t row = row_ids_[at];
            if (row < chunk_start) {
                error = "row " + std::to_string(row) + " is not a row of the table";
                return false;
            }
            const int64_t local = row - chunk_start;
            if (chunk->IsNull(local)) continue;
            if (column_.numeric) {
                const double v = ArrowNumberAt(*chunk, local);
                if (std::isnan(v)) continue;
                column_.numbers[at] = v;
                if (column_.integer) column_.labels[at] = IntegerDigits(*chunk, local);
            } else {
                const auto scalar = chunk->GetScalar(local);
                if (!scalar.ok()) continue;
                column_.labels[at] = (*scalar)->ToString();
            }
            column_.valid[at] = 1;
        }
        chunk_start = chunk_end;
    }
    offset_ = chunk_start;
    return true;
}

bool ColumnGatherer::Finish(GatheredColumn& out, std::string& error) {
    if (cursor_ < order_.size()) {
        error = "the test used row " + std::to_string(static_cast<uint64_t>(row_ids_[order_[cursor_]]) + 1) +
                ", but the table has " +
                std::to_string(offset_) + " rows now (it changed since the test)";
        return false;
    }
    out = std::move(column_);
    return true;
}

// ---- SliceErrors ------------------------------------------------------------

std::vector<std::string> GatheredTexts(const GatheredColumn& column) {
    const size_t rows = column.numeric ? column.numbers.size() : column.labels.size();
    std::vector<std::string> out(rows);
    for (size_t i = 0; i < rows; ++i) {
        if (i < column.valid.size() && !column.valid[i]) continue;
        if (!column.numeric || column.integer) {
            out[i] = column.labels[i];
            continue;
        }
        const double v = column.numbers[i];
        if (!std::isfinite(v)) continue;
        char buf[40];
        if (v == std::floor(v) && std::abs(v) < 9.0e15) {
            std::snprintf(buf, sizeof(buf), "%.0f", v);
            out[i] = buf;
        } else {
            const auto end = std::to_chars(buf, buf + sizeof(buf), v);
            out[i] = std::string(buf, end.ptr);
        }
    }
    return out;
}

ErrorSlices SliceErrors(const GatheredColumn& column, const std::vector<double>& errors, size_t max_values, size_t bins) {
    ErrorSlices out;
    const size_t rows = std::min(errors.size(), column.valid.size());
    if (rows == 0) return out;
    double total = 0.0;
    struct Acc {
        int64_t rows = 0;
        double sum = 0.0;
    };
    Acc missing;
    std::vector<ValueSlice> slices;
    const auto add = [&](const std::string& value, const Acc& a) {
        if (a.rows) slices.push_back({value, a.rows, a.sum / static_cast<double>(a.rows)});
    };

    std::map<double, Acc> by_number;
    std::map<std::string, Acc> by_label;
    for (size_t i = 0; i < rows; ++i) {
        if (!std::isfinite(errors[i])) continue;
        total += errors[i];
        ++out.measured_rows;
        Acc& a = !column.valid[i] ? missing : column.numeric ? by_number[column.numbers[i]] : by_label[column.labels[i]];
        ++a.rows;
        a.sum += errors[i];
    }

    if (!out.measured_rows) return out;
    out.overall = total / static_cast<double>(out.measured_rows);
    if (column.numeric && by_number.size() > max_values && bins > 1) {
        // Ranges of about rows / bins each; a value never splits across two.
        out.binned = true;
        int64_t valid = 0;
        for (const auto& [v, a] : by_number) valid += a.rows;
        const double per_bin = static_cast<double>(valid) / static_cast<double>(bins);
        Acc bin;
        double lo = by_number.begin()->first, hi = lo;
        int64_t seen = 0;
        size_t made = 0;
        for (auto it = by_number.begin(); it != by_number.end(); ++it) {
            if (bin.rows == 0) lo = it->first;
            hi = it->first;
            bin.rows += it->second.rows;
            bin.sum += it->second.sum;
            seen += it->second.rows;
            const bool last = std::next(it) == by_number.end();
            if (last || (made + 1 < bins && static_cast<double>(seen) >= per_bin * static_cast<double>(made + 1))) {
                add(Number(lo) + " to " + Number(hi), bin);
                bin = {};
                ++made;
            }
        }
    } else {
        std::vector<std::pair<std::string, Acc>> values;
        if (column.numeric)
            for (const auto& [v, a] : by_number) values.emplace_back(Number(v), a);
        else
            for (const auto& [v, a] : by_label) values.emplace_back(v.empty() ? "(empty)" : v, a);
        std::stable_sort(values.begin(), values.end(), [](const auto& a, const auto& b) { return a.second.rows > b.second.rows; });
        Acc other;
        for (size_t i = 0; i < values.size(); ++i) {
            if (i < max_values) add(values[i].first, values[i].second);
            else {
                other.rows += values[i].second.rows;
                other.sum += values[i].second.sum;
            }
        }
        add("(other values)", other);
    }
    add("(missing)", missing);
    std::stable_sort(slices.begin(), slices.end(), [](const ValueSlice& a, const ValueSlice& b) {
        return a.error > b.error || (a.error == b.error && a.rows > b.rows);
    });
    out.slices = std::move(slices);
    return out;
}

}  // namespace cyxwiz::studio
