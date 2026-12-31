#pragma once

// What the Data Loader's settings read of a table's rows (RowFacts in
// row_order.h): each row's class, and how often it is drawn. Every list is by
// the row's number in the table, for the rows asked for.

#include "row_order.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;

// The classes of `rows`, -1 for a row without one: through the run's label
// policy (`role` names the part in its refusals), or, without a policy, the
// label's whole numbers, numbered from 0 as they rise. Fails when the label is
// no column of whole numbers.
arrow::Result<std::vector<int>> TableRowClasses(const std::shared_ptr<arrow::Table>& table, int label_column,
                                                const LabelPolicy* policy, std::span<const size_t> rows,
                                                std::string_view role);

// Labels of any size as classes from 0, numbered as they rise.
std::vector<int> NumberClasses(std::span<const int64_t> labels, std::span<const size_t> rows);

// Throws, in words for the user, when a table has no column of numbers named
// `column` to weigh its rows by.
void CheckWeightColumn(const arrow::Schema& schema, const std::string& column);

// The Weight column's values of `rows`, NaN for an empty cell
// (CheckWeightColumn's refusals).
std::vector<float> TableRowWeights(const arrow::Table& table, const std::string& column, std::span<const size_t> rows);

// Rows to use of a table read from disk a part at a time: the rows, in file
// order, that the same rows in memory would keep. Choosing them takes `bytes`
// for as long as it lasts; refused above the data budget.
void CheckChoiceMemory(size_t rows, uint64_t bytes);
std::vector<uint32_t> ChooseUsedRows(const RowOrderSettings& settings, std::span<const size_t> rows, const RowFacts& facts);

}  // namespace cyxwiz
