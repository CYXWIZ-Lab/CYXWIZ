#pragma once

// The Columns page of the Data Input as data (TOFIX222): a row for each column
// with its type, why it was chosen and what else it can be, what its cells
// hold, its distinct and missing values and the pin it becomes. Built from a
// look at some cells (data_types.h), or from the column profile when there is
// one (dataset_profiler.h), which counts every row. Pure: the page draws it.

#include "data_parts.h"
#include "data_types.h"

#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {
struct DatasetProfile;
}

namespace cyxwiz::data_columns_view {

inline constexpr const char* kHeading =
    "Each column has a type, found from its cells. Change it here if it was read wrong. A column in use becomes a pin on the Data Loader.";

struct ColumnsFacts {
    std::vector<ColumnSample> samples;        // one a column (SampleColumns)
    const DatasetProfile* profile = nullptr;  // when the table was profiled
    std::map<std::string, std::string> types;                    // chosen by the user (ReadColumnTypes)
    std::vector<std::pair<std::string, std::string>> kept_out;  // column, role id (RoleKeptOutColumns)
    std::string label;
    std::vector<std::string> more_targets;  // ColumnSettings::more_targets
    // The Data Loader's (DataAndLabels for one that saved none); empty: there
    // is no loader yet, and the page shows the pins the columns give.
    std::vector<DataPin> pins;
    std::vector<bool> wired;    // by pin
};

struct TypeOption {
    std::string id, word, reason, warning;
    size_t place = 0;    // in the list of types, for its colour; its size for a type that is not there
    bool best = false;   // the one its cells say
};

struct ColumnRow {
    size_t column = 0;  // its position in the table
    std::string name;
    bool in_use = false;
    bool can_turn_off = true;  // the label is turned off by choosing another label
    std::string use_note;      // why it is not in use, or cannot be turned off
    TypeOption type;           // id empty: no type reads it
    bool chosen = false;       // the user chose the type
    std::vector<TypeOption> options;  // best first, `type` among them
    TypeOfData::Preview preview = TypeOfData::Preview::Value;
    std::string in_the_file;   // "mu naf: 3 to 11 characters"
    std::string distinct, missing;
    std::string pin;           // the pin that reads it; "not used"
    std::vector<std::string> warnings;
};

struct ColumnsView {
    std::vector<ColumnRow> rows;
    std::vector<std::string> warnings;  // of the page: equal names, wired pins without a column
    std::vector<DataPin> pins;          // the Data Loader's, else those the columns give
    std::string summary;                // "3 of 5 columns in use, 2 pins"
    std::vector<std::pair<std::string, std::string>> how_found;  // the help: a type's word, how it is found
};

SetColumns SetOf(const ColumnsFacts& facts);
ColumnsView BuildColumnsView(const ColumnsFacts& facts);

// What the Use box and the Type list write, on the facts they were drawn from.
// Off is the role "ignore"; on takes a role that keeps the column out away, and
// for a column that is off because its type is only a guess it chooses that type.
void SetUse(ColumnsFacts& facts, const ColumnRow& row, bool in_use);
// The best guess chosen again takes the choice away, unless the column is in
// use only because it was chosen.
void SetType(ColumnsFacts& facts, const ColumnRow& row, const std::string& type);

}  // namespace cyxwiz::data_columns_view
