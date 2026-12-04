#include "label_vocabulary.h"

#include <arrow/compute/api.h>

#include <algorithm>
#include <set>
#include <string_view>

namespace cyxwiz {

namespace {

template <typename ArrayType>
void CollectValues(const arrow::Array& chunk, std::set<std::string>& out) {
    const auto& strings = static_cast<const ArrayType&>(chunk);
    // An empty text is a missing label, never a class "" (as IS NOT EMPTY reads it).
    for (int64_t i = 0; i < strings.length(); ++i)
        if (!strings.IsNull(i) && !strings.GetView(i).empty()) out.emplace(strings.GetView(i));
}

}  // namespace

int32_t LabelVocabulary::IndexOf(const std::string& name) const {
    const auto it = index.find(name);
    return it == index.end() ? -1 : it->second;
}

bool IsTextLabelType(const arrow::DataType& type) {
    return type.id() == arrow::Type::STRING || type.id() == arrow::Type::LARGE_STRING;
}

LabelVocabulary BuildLabelVocabulary(const std::vector<std::shared_ptr<arrow::ChunkedArray>>& columns) {
    std::set<std::string> distinct;  // sorted
    for (const auto& column : columns) {
        if (!column) continue;
        for (const auto& chunk : column->chunks()) {
            if (chunk->type_id() == arrow::Type::STRING) CollectValues<arrow::StringArray>(*chunk, distinct);
            else if (chunk->type_id() == arrow::Type::LARGE_STRING) CollectValues<arrow::LargeStringArray>(*chunk, distinct);
        }
    }
    LabelVocabulary vocabulary;
    vocabulary.names.assign(distinct.begin(), distinct.end());
    for (size_t i = 0; i < vocabulary.names.size(); ++i)
        vocabulary.index.emplace(vocabulary.names[i], static_cast<int32_t>(i));
    return vocabulary;
}

LabelVocabulary BuildLabelVocabulary(const std::vector<std::string>& values) {
    std::set<std::string> distinct;
    for (const auto& value : values)
        if (!value.empty()) distinct.insert(value);
    LabelVocabulary vocabulary;
    vocabulary.names.assign(distinct.begin(), distinct.end());
    for (size_t i = 0; i < vocabulary.names.size(); ++i)
        vocabulary.index.emplace(vocabulary.names[i], static_cast<int32_t>(i));
    return vocabulary;
}

std::optional<size_t> LabelClassCount(const std::shared_ptr<arrow::Table>& table, const std::string& label_column) {
    if (!table || label_column.empty()) return std::nullopt;
    const auto column = table->GetColumnByName(label_column);
    if (!column || column->null_count() == column->length()) return std::nullopt;
    if (IsTextLabelType(*column->type())) return BuildLabelVocabulary({column}).names.size();
    if (column->type()->id() == arrow::Type::BOOL) return 2;
    if (!arrow::is_integer(column->type()->id()) && !arrow::is_floating(column->type()->id())) return std::nullopt;
    // A safe cast refuses fractions (and NaN), so only whole numbers pass.
    const auto whole = arrow::compute::Cast(column, arrow::int64(), arrow::compute::CastOptions::Safe());
    if (!whole.ok()) return std::nullopt;
    // A plain scan: min_max lives in Arrow's separate compute library, which this build does not register.
    int64_t high = -1;
    for (const auto& chunk : whole->chunked_array()->chunks()) {
        const auto& values = static_cast<const arrow::Int64Array&>(*chunk);
        for (int64_t i = 0; i < values.length(); ++i) {
            if (values.IsNull(i)) continue;
            if (values.Value(i) < 0) return std::nullopt;
            high = std::max(high, values.Value(i));
        }
    }
    return static_cast<size_t>(high) + 1;
}

}  // namespace cyxwiz
