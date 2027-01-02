#pragma once

// The Samples widget without a window (TOFIX222): how a table's columns are
// shown, the files a row names, and a page of rows as the widget draws them.
// The types of data (data_types.h) say which columns name files and how they
// are shown, so a type a plugin adds is shown too.

#include "dashboard_runtime.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz::dashboard {

// The loaded set of files (pictures, recordings) whose index `table` is
// (DataRegistry::ImageIndexName); empty: it is no such table.
std::string SetOfIndex(const std::string& table);
// The columns of such an index are the Engine's own, so their roles are known,
// not guessed: the class is the target, a file's name an ID, a size a number.
// Roles from the graph and the user stay.
void SetRolesOfIndex(DatasetContract& contract);

// How the text columns of `table` are shown, in its order, from kLookRows of
// its rows. `folder`: where the files are that a cell names without a folder of
// their own. Blocks; call it off the UI thread.
inline constexpr size_t kLookRows = 1000;
inline constexpr size_t kLookColumns = 64;  // text columns looked at
ColumnLooks LookAtColumns(const std::string& table, const DatasetProfile& profile, const std::string& folder, const QueryRunner& run);

// Where the files are that a widget's cells name.
struct SampleFiles {
    std::string folder;       // for a name without a folder of its own; empty: not known
    bool loaded_set = false;  // the names are those of a set that is loaded, not only read from a table
};
// `source`: the file the table was read from; relative paths are the project's.
SampleFiles FilesOf(const SamplesSpec& samples, const std::string& table, const std::string& source, const std::string& project_root);

struct Sample {
    struct Value {
        std::string column, text;
        bool picks = false;  // a click filters the other widgets by it
    };
    std::vector<Value> titles;  // those that are not empty
    std::string name;           // the file's name; what is written without titles
    std::string path;           // the file's; empty: the widget shows no files
    std::string problem;        // why the file is not opened; empty: it may be
    std::string words;          // the shown column's text, when it is no file
    std::vector<Value> values;  // no column is shown: the row's other columns
};
struct SamplePage {
    std::vector<Sample> samples;
    int64_t matching = 0;  // rows there are in all, under the filters
};
// `rows`: a result of SamplesQuery.
SamplePage SamplesOf(const SamplesSpec& spec, const arrow::Table& rows, TypeOfData::Preview preview, const DatasetContract& contract,
                     const SampleFiles& files);

int PagesOf(const SamplesSpec& spec, int64_t matching);                     // at least 1
std::string PageText(const SamplesSpec& spec, int64_t matching, size_t shown);  // "6 to 10 of 400", "none"
std::string TitleText(const Sample& sample);                                // "0, george"

// `value` of a sample was clicked: the other widgets show the rows that have
// it; clicked again, the filter goes.
void PickValue(FilterState& filters, const std::string& widget_id, const Sample::Value& value);
bool IsPicked(const FilterState& filters, const std::string& widget_id, const Sample::Value& value);

}  // namespace cyxwiz::dashboard
