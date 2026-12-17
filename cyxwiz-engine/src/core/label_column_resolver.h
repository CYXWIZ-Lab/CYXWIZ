#pragma once

#include <arrow/type.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

// A column name that looks like a label, whatever its case. Only the Data
// Input dialog asks, to offer the column ("looks like the label", Use it):
// nothing picks a label by its name. A graph's label is the column chosen on
// its Data Input or Data Split, and "(none)" means no label.
inline bool LooksLikeLabelColumnName(std::string_view name) {
    std::string lower(name);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower == "label" || lower == "labels" || lower == "class" || lower == "target" || lower == "y";
}

// A table's column names, comma separated: what a refusal lists when the
// label column a run names is not among them.
inline std::string ColumnNamesOf(const arrow::Schema& schema) {
    std::string names;
    for (const auto& field : schema.fields()) names += (names.empty() ? "" : ", ") + field->name();
    return names;
}

inline bool IsNumericBatchFeatureType(
    const std::shared_ptr<arrow::DataType>& type) {
    if (!type) return false;
    switch (type->id()) {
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

// The feature columns a table batcher reads, by position in `schema` and in
// order: every numeric column but the labels (`label_indices`: the label and
// a continuous target's ordered <label>_1 ... columns), the run's own "__"
// columns, the partition column and the columns the Data Input's roles keep
// out (`excluded`: ID, Group, Weight, Ignore ...;
// TrainingConfiguration::excluded_feature_columns). The one selection: the
// Arrow and Parquet batchers set their features with it (at construction,
// after their targets and after their roles), and its names are the trained
// model's inputs in training order (NumericBatchFeatureColumnNames).
inline std::vector<int> NumericBatchFeatureColumns(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::vector<int>& label_indices = {},
    std::string_view partition_column = {},
    const std::vector<std::string>& excluded = {}) {
    std::vector<int> columns;
    if (!schema) return columns;
    for (int i = 0; i < schema->num_fields(); ++i) {
        if (std::find(label_indices.begin(), label_indices.end(), i) != label_indices.end()) continue;
        const auto& field = schema->field(i);
        if (!field) continue;
        const std::string& name = field->name();
        if (name.rfind("__", 0) == 0 ||
            (!partition_column.empty() && name == partition_column)) {
            continue;
        }
        if (std::find(excluded.begin(), excluded.end(), name) != excluded.end()) continue;
        if (IsNumericBatchFeatureType(field->type())) columns.push_back(i);
    }
    return columns;
}

// Their names, in order: the model's inputs (the input width is their count).
inline std::vector<std::string> NumericBatchFeatureColumnNames(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::vector<int>& label_indices = {},
    std::string_view partition_column = {},
    const std::vector<std::string>& excluded = {}) {
    std::vector<std::string> names;
    for (const int i : NumericBatchFeatureColumns(schema, label_indices, partition_column, excluded))
        names.push_back(schema->field(i)->name());
    return names;
}

} // namespace cyxwiz
