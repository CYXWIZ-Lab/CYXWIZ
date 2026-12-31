#pragma once

// Whether two tables hold the same rows. The table package's export runs the
// graph that wrote a file again, and asks it of the file and of the table the
// graph gives now (table_package.h).

#include <memory>
#include <string>

namespace arrow {
class Table;
}

namespace cyxwiz {

struct TableMatch {
    std::string difference;   // what differs, "" when the rows are the same
    bool same_order = false;  // they stand in the same order too
};

// The table a file holds against the one its steps give now: the same columns
// in the same places, and the same rows in any order. Numbers agree to 12
// digits (a sum may add its rows in another order at each run), whole ones
// exactly; text, dates and missing values are the same, and a missing value is
// not NaN.
TableMatch MatchTables(const std::shared_ptr<arrow::Table>& in_file, const std::shared_ptr<arrow::Table>& now);

}  // namespace cyxwiz
