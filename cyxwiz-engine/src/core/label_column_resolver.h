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

// `excluded`: columns the Data Input's roles keep out of the features (ID,
// Group, Weight, Ignore ...; TrainingConfiguration::excluded_feature_columns).
inline size_t CountNumericBatchFeatureColumns(
    const std::shared_ptr<arrow::Schema>& schema,
    int label_column_index = -1,
    std::string_view partition_column = {},
    const std::vector<std::string>& excluded = {}) {
    if (!schema) return 0;
    size_t count = 0;
    for (int i = 0; i < schema->num_fields(); ++i) {
        if (i == label_column_index) continue;
        const auto& field = schema->field(i);
        if (!field) continue;
        const std::string& name = field->name();
        if (name.rfind("__", 0) == 0 ||
            (!partition_column.empty() && name == partition_column)) {
            continue;
        }
        if (std::find(excluded.begin(), excluded.end(), name) != excluded.end()) continue;
        if (IsNumericBatchFeatureType(field->type())) {
            ++count;
        }
    }
    return count;
}

} // namespace cyxwiz
