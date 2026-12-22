#include "time_to_event_target.h"

#include "arrow_number.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace cyxwiz {

namespace {

bool NumberColumn(const arrow::ChunkedArray& column) {
    return IsArrowNumber(column.type()->id()) || column.type()->id() == arrow::Type::BOOL;
}

// "1,234" / "12.5"
std::string Count(double value) {
    char text[64];
    if (value == std::floor(value) && std::abs(value) < 1e15) {
        std::snprintf(text, sizeof(text), "%.0f", value);
        std::string digits = text;
        const size_t start = digits[0] == '-' ? 1 : 0;
        for (size_t at = digits.size(); at > start + 3; at -= 3) digits.insert(at - 3, ",");
        return digits;
    }
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

void CountRow(TimeToEventCounts& counts, double time, double event) {
    ++counts.rows;
    if (std::isnan(time) || std::isnan(event)) {
        ++counts.missing;
        if (std::isnan(time)) ++counts.missing_times;
        if (std::isnan(event)) ++counts.missing_events;
        return;
    }
    if (!std::isfinite(time) || time <= 0.0) {
        ++counts.bad_times;
    } else {
        counts.time_min = counts.has_time ? std::min(counts.time_min, time) : time;
        counts.time_max = counts.has_time ? std::max(counts.time_max, time) : time;
        counts.has_time = true;
    }
    if (event == 1.0) {
        ++counts.events;
    } else if (event == 0.0) {
        ++counts.censored;
    } else {
        ++counts.other_event_rows;
        const auto it = counts.other_events.find(event);
        if (it != counts.other_events.end()) ++it->second;
        else if (counts.other_events.size() < 8) counts.other_events.emplace(event, 1);
    }
}

}  // namespace

TimeToEventCheck::TimeToEventCheck(std::string time_column, std::string event_column)
    : time_column_(std::move(time_column)), event_column_(std::move(event_column)) {}

bool TimeToEventCheck::NumberColumns(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event,
                                     std::string& error) const {
    if (!NumberColumn(time)) {
        error = "the time column '" + time_column_ + "' holds " + time.type()->ToString() + "; a time is a number";
        return false;
    }
    if (!NumberColumn(event)) {
        error = "the event column '" + event_column_ + "' holds " + event.type()->ToString() +
                "; an event column holds 1 (the event happened) and 0 (censored)";
        return false;
    }
    return true;
}

bool TimeToEventCheck::Add(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event, std::string& error) {
    if (!NumberColumns(time, event, error)) return false;
    if (time.length() != event.length()) {
        error = "the time and event columns have different lengths";
        return false;
    }
    // Walk both columns' chunks side by side (they may be chunked apart).
    int time_chunk = 0, event_chunk = 0;
    int64_t time_at = 0, event_at = 0;
    for (int64_t row = 0; row < time.length(); ++row) {
        while (time_at >= time.chunk(time_chunk)->length()) {
            ++time_chunk;
            time_at = 0;
        }
        while (event_at >= event.chunk(event_chunk)->length()) {
            ++event_chunk;
            event_at = 0;
        }
        const double t = ArrowNumberAt(*time.chunk(time_chunk), time_at++);
        const double e = ArrowNumberAt(*event.chunk(event_chunk), event_at++);
        CountRow(all_, t, e);
    }
    return true;
}

bool TimeToEventCheck::AddRows(const arrow::ChunkedArray& time, const arrow::ChunkedArray& event,
                               const std::vector<int64_t>& rows, std::string& error) {
    if (!NumberColumns(time, event, error)) return false;
    std::vector<double> times, events;
    ColumnNumbersAt(time, 0, rows, times);
    ColumnNumbersAt(event, 0, rows, events);
    for (size_t i = 0; i < rows.size(); ++i) CountRow(all_, times[i], events[i]);
    return true;
}

std::string TimeToEventCheck::Problem(const TimeToEventCounts& counts, const std::string& where,
                                      bool need_event) const {
    const std::string in = where.empty() ? std::string() : " in " + where;
    const auto rows_text = [](size_t n) { return Count(static_cast<double>(n)) + (n == 1 ? " row" : " rows"); };
    if (counts.missing_times > 0 || counts.missing_events > 0) {
        std::string columns;
        if (counts.missing_times > 0)
            columns = "the time column '" + time_column_ + "' has " + rows_text(counts.missing_times);
        if (counts.missing_events > 0)
            columns += (columns.empty() ? "the event column '" : " and the event column '") + event_column_ +
                       "' has " + rows_text(counts.missing_events);
        return columns + in + " with no value or one that is not a number: a time-to-event target needs both on "
               "every row. Fill or drop those rows (Data Studio's missing-value steps) first";
    }
    if (counts.bad_times > 0)
        return "the time column '" + time_column_ + "' has " + Count(static_cast<double>(counts.bad_times)) +
               " row(s)" + in + " that are not a number above 0 (a time to event is a positive duration)";
    if (counts.other_event_rows > 0) {
        std::string values;
        for (const auto& [value, rows] : counts.other_events)
            values += (values.empty() ? "" : ", ") + Count(value) + " (" + Count(static_cast<double>(rows)) + (rows == 1 ? " row)" : " rows)");
        return "the event column '" + event_column_ + "' holds values other than 0 and 1" + in + ": " + values +
               ". An event column takes 1 (the event happened) and 0 (censored): map the codes with a Map Values "
               "or SQL step first";
    }
    if (need_event && counts.rows > counts.missing && counts.events == 0)
        return "the event column '" + event_column_ + "' holds no event (1)" + in +
               ": a time-to-event model learns from the rows whose event happened";
    return {};
}

std::string TimeToEventCheck::Summary(const TimeToEventCounts& counts) {
    const size_t known = counts.events + counts.censored;
    const double share = known > 0 ? 100.0 * static_cast<double>(counts.censored) / static_cast<double>(known) : 0.0;
    std::string text = Count(static_cast<double>(counts.events)) + " events \xC2\xB7 " +
                       Count(static_cast<double>(counts.censored)) + " censored (" + Count(std::round(share)) + "%)";
    if (counts.has_time) text += " \xC2\xB7 time " + Count(counts.time_min) + " to " + Count(counts.time_max);
    if (counts.missing > 0) text += " \xC2\xB7 " + Count(static_cast<double>(counts.missing)) + " missing";
    return text;
}

bool CheckTimeToEventTable(const arrow::Table& table, const std::string& time_column,
                           const std::string& event_column, TimeToEventCounts& counts, std::string& error) {
    const auto time = table.GetColumnByName(time_column);
    const auto event = table.GetColumnByName(event_column);
    if (!time) {
        error = "the time column '" + time_column + "' is not in the table";
        return false;
    }
    if (!event) {
        error = "the event column '" + event_column + "' is not in the table";
        return false;
    }
    TimeToEventCheck check(time_column, event_column);
    if (!check.Add(*time, *event, error)) return false;
    counts = check.All();
    return true;
}

void ColumnTextAt(const arrow::ChunkedArray& column, int64_t first_row, const std::vector<int64_t>& rows,
                  std::vector<std::string>& values) {
    values.resize(rows.size());
    const int64_t length = column.length();
    for (size_t i = 0; i < rows.size(); ++i) {
        const int64_t at = rows[i] - first_row;
        if (at < 0 || at >= length) continue;
        auto scalar = column.GetScalar(at);
        if (!scalar.ok() || !(*scalar)->is_valid) {
            values[i].clear();
            continue;
        }
        values[i] = (*scalar)->ToString();
    }
}

void ColumnNumbersAt(const arrow::ChunkedArray& column, int64_t first_row, const std::vector<int64_t>& rows,
                     std::vector<double>& values) {
    values.resize(rows.size(), std::nan(""));
    // Each chunk's first row, to find a row's chunk by binary search.
    std::vector<int64_t> starts;
    starts.reserve(static_cast<size_t>(column.num_chunks()));
    int64_t length = 0;
    for (const auto& chunk : column.chunks()) {
        starts.push_back(length);
        length += chunk->length();
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        const int64_t at = rows[i] - first_row;
        if (at < 0 || at >= length) continue;
        const auto chunk = std::upper_bound(starts.begin(), starts.end(), at) - starts.begin() - 1;
        values[i] = ArrowNumberAt(*column.chunk(static_cast<int>(chunk)), at - starts[static_cast<size_t>(chunk)]);
    }
}

}  // namespace cyxwiz
