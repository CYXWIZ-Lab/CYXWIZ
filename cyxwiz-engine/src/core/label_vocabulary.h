#pragma once

// Class labels held as text (TOFIX145), for the panels that read a column's
// classes (Properties' class count, the feature importance panel): the
// distinct values sorted, as scikit-learn's LabelEncoder and pandas order
// categories. Training numbers a run's classes by its label policy
// (label_policy.h, from the Train rows).

#include <arrow/api.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

struct LabelVocabulary {
    std::vector<std::string> names;                 // index -> class name, sorted
    std::unordered_map<std::string, int32_t> index;  // class name -> index

    int32_t IndexOf(const std::string& name) const;  // -1 when unknown
    bool empty() const { return names.empty(); }
};

// utf8 / large_utf8.
bool IsTextLabelType(const arrow::DataType& type);

// The distinct non-null, non-empty values of text label columns, sorted. An
// empty text is a missing label (as the Row Filter's IS NOT EMPTY reads it; a
// text of spaces is a value there and here), never a class "".
LabelVocabulary BuildLabelVocabulary(const std::vector<std::shared_ptr<arrow::ChunkedArray>>& columns);
// The same from plain values (a Table Viewer / analysis panel column); empty
// strings are missing values.
LabelVocabulary BuildLabelVocabulary(const std::vector<std::string>& values);

// The classes a label column trains: text labels count their vocabulary; whole
// non-negative numbers are class indices, so max + 1 (the width one-hot needs);
// booleans are 2. Empty for a missing or all-null column and for fractional or
// negative values (a regression target, not classes).
std::optional<size_t> LabelClassCount(const std::shared_ptr<arrow::Table>& table, const std::string& label_column);

}  // namespace cyxwiz
