#pragma once

// What each type of data checks in its cells (TypeOfData::check): for the
// entries of the types, built in or a plugin's. A screen asks CheckColumns
// (column_check.h).

#include "column_check.h"

#include <arrow/type_fwd.h>

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct ColumnToCheck {
    const ColumnCheckRequest& request;  // the whole table: another column may be needed
    const SetColumn& column;
    std::shared_ptr<arrow::ChunkedArray> cells;  // its own, one a row of the table

    bool Stopped() const { return request.stopped && request.stopped(); }
    // How its cells are read (ColumnReadings).
    const std::map<std::string, std::string>& Reading() const;
};

// Each clears in `usable` the rows of the table that its column has nothing for,
// and adds what a screen says to `found`. One that is stopped returns; what it
// throws is said of the column, which then has no usable row.
void CheckSoundCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found);
void CheckTextCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found);
void CheckCategoryCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found);
void CheckNumberListCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found);

}  // namespace cyxwiz
