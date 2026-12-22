#pragma once

// A time-to-event target's two columns checked (TOFIX269 269.1): the time
// (the label) and the event column (1 = the event happened, 0 = censored).
//
// Read by the Data Input's summary line and by Compile (a table in memory,
// every row), and before the first batch by TimeToEventPartProblem (every
// Train row of any table, a piece at a time: in memory, a Parquet file a row
// group at a time, a pipeline's output; they must hold an event).

#include <arrow/api.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

struct TimeToEventCounts {
    size_t rows = 0;
    size_t events = 0;
    size_t censored = 0;
    size_t missing = 0;          // rows with a missing time or event
    size_t missing_times = 0;    // a time missing or not a number
    size_t missing_events = 0;   // an event missing or not a number
    size_t bad_times = 0;   // a time that is not a finite number above 0
    // Event values other than 0 and 1, with their rows (the first 8 values).
    std::map<double, size_t> other_events;
    size_t other_event_rows = 0;
    double time_min = 0.0;  // over the rows with a valid time
    double time_max = 0.0;
    bool has_time = false;
};

class TimeToEventCheck {
public:
    TimeToEventCheck(std::string time_column, std::string event_column);

    // The next rows of both columns (the same rows, in order). False with
    // `error` when a column is not a number.
    bool Add(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event, std::string& error);
    // Only `rows` of both columns (row numbers within them). False with
    // `error` when a column is not a number.
    bool AddRows(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event, const std::vector<int64_t>& rows,
                 std::string& error);

    const TimeToEventCounts& All() const { return all_; }

    // What is wrong with the counts, in words for any dataset; empty when
    // nothing is. "the time column 'duration' has 3 rows with no value or
    // one that is not a number", "the time column 'duration' has 3 rows that
    // are not a number above 0", "the event column 'outcome' holds values
    // other than 0 and 1: 2 (31 rows), 3 (12 rows)", "the event column
    // 'event' holds no event (1)" (only when `need_event`: a validation or
    // test part may hold none).
    std::string Problem(const TimeToEventCounts& counts, const std::string& where, bool need_event = true) const;

    // "640 events · 360 censored (36%) · time 1 to 2,400".
    static std::string Summary(const TimeToEventCounts& counts);

    const std::string& TimeColumn() const { return time_column_; }
    const std::string& EventColumn() const { return event_column_; }

private:
    // False with `error` when a column is not a number.
    bool NumberColumns(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event, std::string& error) const;
    std::string time_column_;
    std::string event_column_;
    TimeToEventCounts all_;
};

// The whole table in one pass (no parts). False with `error` when a column is
// missing or not a number.
bool CheckTimeToEventTable(const arrow::Table& table, const std::string& time_column,
                           const std::string& event_column, TimeToEventCounts& counts, std::string& error);

// A column's values at `rows` as text (ColumnTextAtRows), each row counted
// from `first_row`, the column's first row; rows outside [first_row,
// first_row + length) are left as they are. A missing value is empty.
void ColumnTextAt(const arrow::ChunkedArray& column, int64_t first_row, const std::vector<int64_t>& rows,
                  std::vector<std::string>& values);
// The same as numbers (ColumnNumbersAtRows): NaN when missing or not a number.
void ColumnNumbersAt(const arrow::ChunkedArray& column, int64_t first_row, const std::vector<int64_t>& rows,
                     std::vector<double>& values);

}  // namespace cyxwiz
