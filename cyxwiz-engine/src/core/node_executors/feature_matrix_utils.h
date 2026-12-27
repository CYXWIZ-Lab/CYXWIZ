#pragma once

#include "ts_column_utils.h"
#include "../column_list.h"

#include <arrow/api.h>
#include <arrow/util/key_value_metadata.h>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// Field metadata key that marks a column a classic model step appended (a
// prediction, a class probability, a residual, a risk). Auto-detected feature
// lists leave these columns out, so a second model step does not learn from
// the first one's output unless the user names the column. Every classic
// model step and every forecast step (ARIMA, Exp. Smoothing, Seasonal Naive)
// marks its columns through ModelOutputField. A step that runs as
// SQL gets plain fields back and marks its result again by column name
// (KeepModelOutputMarks); a column it renames or computes is a new, unmarked
// column, and so is one of a step that builds new fields itself.
inline constexpr const char* kModelOutputMetadataKey = "cyxwiz.model_output";

inline bool IsModelOutputField(const arrow::Field& field) {
    const auto& metadata = field.metadata();
    return metadata && metadata->FindKey(kModelOutputMetadataKey) >= 0;
}

// The same field with the model-output mark added; other metadata is kept.
inline std::shared_ptr<arrow::Field> ModelOutputField(
    const std::shared_ptr<arrow::Field>& field) {
    if (!field || IsModelOutputField(*field)) return field;
    std::shared_ptr<arrow::KeyValueMetadata> metadata =
        field->metadata() ? field->metadata()->Copy()
                          : std::make_shared<arrow::KeyValueMetadata>();
    metadata->Append(kModelOutputMetadataKey, "true");
    return field->WithMetadata(metadata);
}

// The mark carried over a step that rebuilt the table: a column of `table`
// with the name of a marked field of one of `sources` (the step's inputs) is
// marked again. `new_outputs` names the columns the step itself adds as a
// model output (a blend of predictions, TOFIX274 274.4a): they are marked too.
inline std::shared_ptr<arrow::Table> KeepModelOutputMarks(
    std::shared_ptr<arrow::Table> table,
    const std::vector<std::shared_ptr<arrow::Schema>>& sources,
    const std::vector<std::string>& new_outputs = {}) {
    if (!table) return table;
    for (int index = 0; index < table->num_columns(); ++index) {
        const std::shared_ptr<arrow::Field> field = table->schema()->field(index);
        if (IsModelOutputField(*field)) continue;
        bool marked = false;
        for (const auto& name : new_outputs) marked = marked || name == field->name();
        for (const auto& source : sources) {
            const auto original = (!marked && source) ? source->GetFieldByName(field->name()) : nullptr;
            marked = marked || (original && IsModelOutputField(*original));
        }
        if (!marked) continue;
        auto with_mark = table->SetColumn(index, ModelOutputField(field), table->column(index));
        if (with_mark.ok()) table = *with_mark;
    }
    return table;
}

// Auto-detect rule used by clustering / PCA / any multi-feature operator
// that treats the table as "all numeric columns are features".
// Mirrors ArrowDatasetBatcher's feature detection: skip label_col and
// any `__`-prefixed internal metadata column.
inline bool IsNumericChunked(const std::shared_ptr<arrow::ChunkedArray>& col) {
    if (!col || col->num_chunks() == 0) return false;
    switch (col->chunk(0)->type_id()) {
        case arrow::Type::DOUBLE:
        case arrow::Type::FLOAT:
        case arrow::Type::INT64:
        case arrow::Type::INT32:
        case arrow::Type::INT16:
        case arrow::Type::INT8:
        case arrow::Type::UINT64:
        case arrow::Type::UINT32:
        case arrow::Type::UINT16:
        case arrow::Type::UINT8:
            return true;
        default:
            return false;
    }
}

// Resolve the set of feature columns. If explicit_names is non-empty,
// validate each exists + is numeric (a model-output column the user names is
// taken). Otherwise auto-detect numeric columns, skipping label_col,
// __-prefixed metadata and the columns earlier model steps added.
inline arrow::Status ResolveFeatureColumns(
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<std::string>& explicit_names,
    const std::string& label_col,
    const std::string& op_name,
    std::vector<std::string>& out) {

    out.clear();
    if (!explicit_names.empty()) {
        for (const auto& name : explicit_names) {
            auto col = table->GetColumnByName(name);
            if (!col) {
                return arrow::Status::KeyError(
                    op_name + ": feature column '" + name + "' not found");
            }
            if (!IsNumericChunked(col)) {
                return arrow::Status::TypeError(
                    op_name + ": feature column '" + name + "' is not numeric");
            }
            out.push_back(name);
        }
        return arrow::Status::OK();
    }
    for (const auto& field : table->schema()->fields()) {
        const std::string& name = field->name();
        if (name == label_col) continue;
        if (name.rfind("__", 0) == 0) continue;
        if (IsModelOutputField(*field)) continue;
        auto col = table->GetColumnByName(name);
        if (!col || !IsNumericChunked(col)) continue;
        out.push_back(name);
    }
    if (out.empty()) {
        return arrow::Status::Invalid(
            op_name + ": no numeric feature columns found (auto-detect). "
            "Specify feature_cols explicitly.");
    }
    return arrow::Status::OK();
}

// Read resolved feature columns into a row-major double matrix
// suitable for Clustering::KMeans / DimensionalityReduction::ComputePCA
// / any backend expecting [n_samples][n_features] double.
inline arrow::Status ReadFeatureMatrix(
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<std::string>& feature_names,
    const std::string& op_name,
    std::vector<std::vector<double>>& out_matrix,
    int64_t& out_n_samples,
    const std::function<bool()>& cancellation_requested = {}) {

    const size_t n_features = feature_names.size();
    std::vector<std::vector<float>> feat_cols(n_features);
    int64_t n_samples = 0;
    for (size_t f = 0; f < n_features; ++f) {
        auto col = table->GetColumnByName(feature_names[f]);
        std::string bad_type;
        bool cancelled = false;
        if (!ReadColumnAsFloat(
                col, feat_cols[f], bad_type, cancellation_requested,
                &cancelled)) {
            if (cancelled) {
                return arrow::Status::Cancelled(
                    op_name + ": materialization cancelled while reading features");
            }
            return arrow::Status::TypeError(
                op_name + ": feature '" + feature_names[f] +
                "' read failed (type='" + bad_type + "')");
        }
        if (f == 0) {
            n_samples = static_cast<int64_t>(feat_cols[f].size());
        } else if (static_cast<int64_t>(feat_cols[f].size()) != n_samples) {
            return arrow::Status::Invalid(
                op_name + ": feature '" + feature_names[f] +
                "' has different row count than first feature");
        }
    }

    out_matrix.assign(n_samples, std::vector<double>(n_features, 0.0));
    for (size_t f = 0; f < n_features; ++f) {
        const auto& col = feat_cols[f];
        for (int64_t i = 0; i < n_samples; ++i) {
            if ((i & 1023) == 0 && cancellation_requested &&
                cancellation_requested()) {
                return arrow::Status::Cancelled(
                    op_name + ": materialization cancelled while building features");
            }
            out_matrix[i][f] = static_cast<double>(col[i]);
        }
    }
    out_n_samples = n_samples;
    return arrow::Status::OK();
}

// Rows in one slice of PredictInSlices: as many as the fit read
// (`fitted_rows`), so a slice's matrix is no larger than the fit's and the
// step's memory estimate of its fit covers its predictions. A fit of fewer
// than 4,194,304 cells (32 MB of doubles) still gets slices of that many
// cells, and no slice passes 65,536 rows.
inline int64_t PredictSliceRows(int64_t fitted_rows, size_t features) {
    constexpr int64_t kMostRows = 65536;
    constexpr int64_t kFloorCells = 4194304;
    const int64_t width = std::max<int64_t>(1, static_cast<int64_t>(features));
    return std::clamp<int64_t>(std::max<int64_t>(fitted_rows, kFloorCells / width), 1, kMostRows);
}

// Calls predict(matrix) on consecutive slices of `table`'s rows and joins the
// answers in row order: a step that predicts rows it did not fit (every row,
// after fitting on `fitted_rows` Train rows) holds one slice's matrix at a
// time, of the size PredictSliceRows gives.
template <typename T>
inline arrow::Result<std::vector<T>> PredictInSlices(
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<std::string>& feature_names,
    const std::string& op_name,
    int64_t fitted_rows,
    const std::function<std::vector<T>(const std::vector<std::vector<double>>&)>& predict,
    const std::function<bool()>& cancellation_requested = {}) {
    const int64_t rows_per_slice = PredictSliceRows(fitted_rows, feature_names.size());
    std::vector<T> answers;
    answers.reserve(static_cast<size_t>(table->num_rows()));
    for (int64_t offset = 0; offset < table->num_rows(); offset += rows_per_slice) {
        std::vector<std::vector<double>> matrix;
        int64_t n = 0;
        ARROW_RETURN_NOT_OK(ReadFeatureMatrix(table->Slice(offset, rows_per_slice), feature_names, op_name,
                                              matrix, n, cancellation_requested));
        std::vector<T> slice = predict(matrix);
        if (static_cast<int64_t>(slice.size()) != n) {
            return arrow::Status::Invalid(op_name + ": prediction count does not match row count");
        }
        answers.insert(answers.end(), slice.begin(), slice.end());
    }
    return answers;
}

// Parse a comma-separated list of column names (trimmed, empties skipped,
// quoted names as core/column_list.h). Used for `columns` / `feature_cols`
// params across operators.
inline void ParseCommaList(const std::string& s, std::vector<std::string>& out) {
    out = ParseColumnList(s);
}

} // namespace cyxwiz
