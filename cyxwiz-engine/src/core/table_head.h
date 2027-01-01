#pragma once

// The start of a table's file, read as the load reads it (TOFIX222): the same
// names and stored types, a bounded part of the rows. For a look at a file that
// is not loaded yet. Called from a worker.

#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct TableHeadSource {
    std::string path;    // resolved
    std::string format;  // the id of a file type (data_input_formats.h)
    bool has_header = true;
    bool json_lines = false;  // read a .json file as one object a line
    char delimiter = ',';
    char decimal_point = '.';
    char quote_char = '"';  // '\0': quotes are ordinary characters
    std::string missing_value_tokens;
    std::vector<std::string> as_written;  // ColumnsAsWritten
    // Of a CSV or TSV file; another is read whole.
    int skip_rows = 0;
    int64_t max_rows = 0;  // the load stops there; 0: it reads every row

    bool operator==(const TableHeadSource&) const = default;
};

struct TableHead {
    std::shared_ptr<arrow::Table> table;  // null: `problem` says why
    int64_t rows_in_all = -1;             // of the file; -1: not known
    std::string problem;

    bool Whole() const;  // every row the load takes is here
};

// Whether a file of this type has rows to read before it is loaded.
bool HasTableHead(const std::string& format);
TableHead ReadTableHead(const TableHeadSource& source);

// About max_rows rows, from the start of up to `groups` row groups spread over
// the file. Only the pages that hold them are read.
TableHead ReadParquetHead(const std::string& path, int64_t max_rows, int groups = 1);
// The first record batch of an Arrow / Feather file or stream, at most max_rows
// rows of it.
TableHead ReadArrowHead(const std::string& path, int64_t max_rows);

}  // namespace cyxwiz
