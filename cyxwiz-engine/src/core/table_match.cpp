#include "table_match.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace cyxwiz {

namespace {

bool IsNumber(const arrow::DataType& type) { return arrow::is_integer(type.id()) || arrow::is_floating(type.id()); }

bool SameNumber(double a, double b) {
    if (a == b || (std::isnan(a) && std::isnan(b))) return true;
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= 1e-12 * std::max(std::abs(a), std::abs(b));
}

// -1, 0 or 1; NaN stands before every number.
int OrderOf(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return static_cast<int>(std::isnan(b)) - static_cast<int>(std::isnan(a));
    return a < b ? -1 : a > b ? 1 : 0;
}

// A column's cells: its numbers when it holds fractions, else each value
// written out.
struct Cells {
    std::string name;
    std::shared_ptr<arrow::DoubleArray> numbers;
    std::shared_ptr<arrow::LargeStringArray> texts;

    bool Missing(int64_t row) const { return numbers ? numbers->IsNull(row) : texts->IsNull(row); }

    bool Same(int64_t row, const Cells& other, int64_t other_row) const {
        if (Missing(row) || other.Missing(other_row)) return Missing(row) && other.Missing(other_row);
        return numbers ? SameNumber(numbers->Value(row), other.numbers->Value(other_row))
                       : texts->GetView(row) == other.texts->GetView(other_row);
    }

    // Row `a` before `b` (-1), after it (1) or neither. Numbers as 32-bit
    // floats unless `in_full`, so one that differs in its last digits keeps its
    // row's place.
    int Order(int64_t a, int64_t b, bool in_full) const {
        if (Missing(a) || Missing(b)) return static_cast<int>(Missing(b)) - static_cast<int>(Missing(a));
        if (!numbers) return texts->GetView(a).compare(texts->GetView(b));
        const double x = numbers->Value(a), y = numbers->Value(b);
        return in_full ? OrderOf(x, y) : OrderOf(static_cast<float>(x), static_cast<float>(y));
    }
};

// A table of one row or more has a chunk in each column.
Cells CellsOf(const arrow::Table& table, int column, bool fractions) {
    const auto cast = arrow::compute::Cast(table.column(column), fractions ? arrow::float64() : arrow::large_utf8(),
                                           arrow::compute::CastOptions::Unsafe());
    if (!cast.ok()) throw std::runtime_error(cast.status().ToString());
    const auto whole = arrow::Concatenate(cast->chunked_array()->chunks());
    if (!whole.ok()) throw std::runtime_error(whole.status().ToString());
    Cells cells;
    cells.name = table.field(column)->name();
    if (fractions) cells.numbers = std::static_pointer_cast<arrow::DoubleArray>(*whole);
    else cells.texts = std::static_pointer_cast<arrow::LargeStringArray>(*whole);
    return cells;
}

// The rows in an order two tables with the same rows share.
std::vector<int64_t> SortedRows(const std::vector<Cells>& columns, int64_t rows) {
    std::vector<int64_t> sorted(static_cast<size_t>(rows));
    std::iota(sorted.begin(), sorted.end(), int64_t{0});
    std::sort(sorted.begin(), sorted.end(), [&columns](int64_t a, int64_t b) {
        for (const bool in_full : {false, true})
            for (const Cells& column : columns)
                if (const int order = column.Order(a, b, in_full); order != 0) return order < 0;
        return false;
    });
    return sorted;
}

}  // namespace

TableMatch MatchTables(const std::shared_ptr<arrow::Table>& in_file, const std::shared_ptr<arrow::Table>& now) {
    TableMatch match;
    const auto column_name = [](const arrow::Table& table, int column) {
        return column < table.num_columns() ? "'" + table.field(column)->name() + "'" : std::string("none");
    };
    for (int c = 0; c < std::max(in_file->num_columns(), now->num_columns()); ++c) {
        const std::string was = column_name(*in_file, c), is = column_name(*now, c);
        if (was == is) continue;
        match.difference = "column " + std::to_string(c + 1) + " is " + was + " in the file and " + is + " now";
        return match;
    }
    const int64_t rows = in_file->num_rows();
    if (now->num_rows() != rows) {
        match.difference =
            "the file holds " + std::to_string(rows) + " rows, and there are " + std::to_string(now->num_rows()) + " now";
        return match;
    }

    std::vector<Cells> were, are;
    for (int c = 0; c < in_file->num_columns(); ++c) {
        const auto was = in_file->field(c)->type(), is = now->field(c)->type();
        const bool numbers = IsNumber(*was) && IsNumber(*is);
        if (!numbers && !was->Equals(*is)) {
            match.difference = "column " + column_name(*in_file, c) + " holds " + was->ToString() + " values in the file and " +
                               is->ToString() + " values now";
            return match;
        }
        if (rows == 0) continue;
        const bool fractions = numbers && (arrow::is_floating(was->id()) || arrow::is_floating(is->id()));
        were.push_back(CellsOf(*in_file, c, fractions));
        are.push_back(CellsOf(*now, c, fractions));
    }
    // What must be the same first: a number that differs in its last digits
    // then moves no row past one of another text.
    for (auto* columns : {&were, &are})
        std::stable_partition(columns->begin(), columns->end(), [](const Cells& cells) { return !cells.numbers; });

    // The first column that tells the rows apart, "" when they are the same.
    const auto differs_in = [&](const auto& row_in_file, const auto& row_now) {
        for (int64_t i = 0; i < rows; ++i)
            for (size_t c = 0; c < were.size(); ++c)
                if (!were[c].Same(row_in_file(i), are[c], row_now(i))) return "column '" + were[c].name + "' holds other values now";
        return std::string();
    };
    const auto as_it_stands = [](int64_t row) { return row; };
    match.same_order = differs_in(as_it_stands, as_it_stands).empty();
    if (match.same_order) return match;
    const std::vector<int64_t> sorted_in_file = SortedRows(were, rows), sorted_now = SortedRows(are, rows);
    match.difference = differs_in([&](int64_t i) { return sorted_in_file[static_cast<size_t>(i)]; },
                                  [&](int64_t i) { return sorted_now[static_cast<size_t>(i)]; });
    return match;
}

}  // namespace cyxwiz
