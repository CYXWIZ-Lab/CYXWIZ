#pragma once

// What the Data Loader's settings read of a table's rows (RowFacts in
// row_order.h): each row's class, and how often it is drawn. Every list is by
// the row's number in the table, for the rows asked for.

#include "row_order.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;

// The classes of `rows`, -1 for a row without one: through the run's label
// policy (`role` names the part in its refusals), or, without a policy, as
// NumberedClasses.
arrow::Result<std::vector<int>> TableRowClasses(const std::shared_ptr<arrow::Table>& table, int label_column,
                                                const LabelPolicy* policy, std::span<const size_t> rows,
                                                std::string_view role);

// The classes of labels that no policy reads, a piece of their column at a
// time: each label's whole part, numbered from 0 as they rise, however the
// column is cut.
class NumberedClasses {
public:
    explicit NumberedClasses(std::string column) : column_(std::move(column)) {}
    // The classes of the rows `rows` of this piece, into their places in
    // `classes`. Fails for a column that is no numbers, or when one of them is
    // empty.
    arrow::Status Read(const arrow::ChunkedArray& labels, std::span<const size_t> rows, std::span<int> classes);
    // When every piece was read: the numbers of `classes` (below 0: none) as
    // the labels rise.
    void Finish(std::span<int> classes) const;

private:
    std::string column_;
    std::map<int64_t, int> numbers_;  // by label, in the order they came
};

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
