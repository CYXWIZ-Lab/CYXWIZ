#pragma once

// A time-to-event target's two columns checked (TOFIX269 269.1): the time
// (the label) and the event column (1 = the event happened, 0 = censored).
// One pass over the values, a piece at a time (a table in memory in one
// piece, a file a row group at a time), each row counted in its part of the
// split when the parts are given.
//
// Read by the Data Input's summary line, by Compile (a table in memory, every
// row), and before the first batch (the Train part must hold an event).

#include <arrow/api.h>

#include <array>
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
    size_t missing = 0;     // a missing time or event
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

    // The next rows of both columns (the same rows, in order); `parts`, when
    // given, the rows' parts (0 Train, 1 Validation, 2 Test; others are not
    // counted by part). False with `error` when a column is not a number.
    bool Add(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event, const int8_t* parts,
             std::string& error);

    const TimeToEventCounts& All() const { return all_; }
    const TimeToEventCounts& Part(size_t part) const { return parts_.at(part); }

    // What is wrong with the counts, in words for any dataset; empty when
    // nothing is. "the time column 'duration' has 3 rows that are not a
    // number above 0", "the event column 'outcome' holds values other than
    // 0 and 1: 2 (31 rows), 3 (12 rows)", "the event column 'event' holds
    // no event (1)".
    std::string Problem(const TimeToEventCounts& counts, const std::string& where) const;

    // "640 events · 360 censored (36%) · time 1 to 2,400".
    static std::string Summary(const TimeToEventCounts& counts);

    const std::string& TimeColumn() const { return time_column_; }
    const std::string& EventColumn() const { return event_column_; }

private:
    std::string time_column_;
    std::string event_column_;
    TimeToEventCounts all_;
    std::array<TimeToEventCounts, 3> parts_{};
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

}  // namespace cyxwiz
