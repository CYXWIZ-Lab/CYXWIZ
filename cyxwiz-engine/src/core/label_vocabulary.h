#pragma once

// Class labels for the panels that read a column's classes (Properties'
// class count, the feature importance panel). They read them as training
// does (TOFIX242 2.7f): the run's label policy when there is one (label_policy.h),
// else the policy's own order (texts sorted, all-number texts as numbers,
// class_order.h).

#include <arrow/api.h>

#include <cstdint>
#include <memory>
#include <string_view>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;

struct LabelVocabulary {
    std::vector<std::string> names;                 // index -> class name, sorted
    std::unordered_map<std::string, int32_t> index;  // class name -> index

    int32_t IndexOf(const std::string& name) const;  // -1 when unknown
    bool empty() const { return names.empty(); }
};

// utf8 / large_utf8.
bool IsTextLabelType(const arrow::DataType& type);

// The distinct values of a plain column (a Table Viewer / analysis panel
// column) in the label policy's order (SortClassNames: "2" before "10").
// Empty strings are missing values, never a class "" (as the Row Filter's IS
// NOT EMPTY reads them; a text of spaces is a value).
LabelVocabulary BuildLabelVocabulary(const std::vector<std::string>& values);

// The classes a label column trains, as the run's label policy reads them:
// its different labels (texts, or whole numbers: 1..3 is 3 classes, -1 / +1
// 2; true / false 2). Empty for a missing or all-null column, a fraction (a
// measurement) and more than 65,536 different values (an id or a
// measurement); `why_not` then says which. Kept per (table, column): the
// column is read once, not on every look.
std::optional<size_t> LabelClassCount(const std::shared_ptr<arrow::Table>& table, const std::string& label_column,
                                      std::string* why_not = nullptr);

// Preserve the stored double when converting a numeric table cell for analysis.
std::string AnalysisNumberText(double value);

// The class of each target cell for an analysis of a trained model (the
// feature importance panel, Q-b2): through `policy` (the trained run's, when
// the column is its label) for texts and renumbered numbers alike; without
// one, texts in the policy's order and numbers as they are. The trained
// policy takes precedence over the panel's `text` guess. Binary soft targets
// use Run Test's 0.5 threshold. Missing, invalid or unknown cells give NaN (no
// class: the analysis leaves the row out; -1 can be a class, as in -1 / +1
// labels read as they are).
std::vector<double> AnalysisClassTargets(const std::vector<std::string>& cells, bool text, const LabelPolicy* policy);

}  // namespace cyxwiz
