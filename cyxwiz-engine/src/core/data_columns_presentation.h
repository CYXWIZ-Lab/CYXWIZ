#pragma once

// The Columns page of the Data Input as data (TOFIX222): a row for each column
// with its type, why it was chosen, what its cells hold, what the column is
// used for and the pin it becomes, and the card of the chosen one: the settings
// its type has, and what Apply found in its cells. A look at the table's cells is
// made once, on a worker (LookAtColumns), and keeps no cell; the rows are built
// again from it at every edit. What the user chose is held by the node's
// parameters alone (SavedColumns), the same ones Data Studio and Compile read.
// Pure: the page draws it.

#include "column_check.h"
#include "data_parts.h"
#include "data_types.h"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {
struct DatasetProfile;
}

namespace cyxwiz::data_columns_view {

inline constexpr const char* kHeading =
    "Each column has a type, found from its cells. Change it here if it was read wrong. A column in use becomes a pin on the Data Loader.";
inline constexpr const char* kNotUsed = "not used";
inline constexpr const char* kNextStep = "to the next step";

// --- What was found in the columns ----------------------------------------

struct TypeOption {
    std::string id, word, reason, warning;
    std::string in_the_file;  // what the cells hold, read as this type
    size_t place = 0;    // in the list of types, for its colour; its size for a type that is not there
    bool best = false;   // the one its cells say
};

struct ColumnLook {
    std::string name;
    std::shared_ptr<arrow::DataType> stored;
    std::vector<TypeOption> options;   // the types that can read it, best first
    std::vector<TypeOption> as_label;  // the same when it is the label
    std::string example;
    std::string distinct, missing;     // of the rows looked at, in words
    std::string no_type;               // why no type reads it, when none does
};
// One a column of `table`, in order. `options.label` is not needed: a column is
// looked at as an input and as the label.
std::vector<ColumnLook> LookAtColumns(const arrow::Table& table, ColumnSampleOptions options = {});

// The columns of a file, as it was read. In a CSV or TSV file "0001" may be a
// number, a text or the name of a sound: which one is the load's to know, and a
// chosen type tells it (TypeOfData::as_written).
struct FileLooks {
    std::vector<ColumnLook> loaded;   // of the table in memory or on disk; empty: not loaded
    bool part = false;                // it has only some of the file's columns
    std::vector<ColumnLook> found;    // of the file's first rows, each column with the type its cells have
    std::vector<ColumnLook> written;  // the same rows as they are written; empty: a file that has types of its own
};
// What the page shows of them, when the columns of these names are read as they
// are written: their cells so. Each column has the types of both readings, and
// the one it is found to be is the same whatever was chosen.
std::vector<ColumnLook> LooksOf(const FileLooks& read, const std::vector<std::string>& as_written);

// --- What the node saves of its columns -----------------------------------

inline constexpr const char* kLabelParameter = "label_column";
inline constexpr const char* kEventParameter = "event_column";
inline constexpr const char* kLoadedParameter = "selected_columns";
inline constexpr const char* kRolesParameter = "column_roles";

struct SavedColumns {
    std::string label;
    std::string event;                         // the loss reads it with the label
    std::vector<std::string> loaded;           // the columns read from the file; empty: all
    std::map<std::string, std::string> types;  // column -> type of data, chosen by the user
    std::map<std::string, std::string> roles;  // column -> role id, every one as saved
    ColumnReadings readings;                   // how a column's cells are read, where the user changed it

    bool Loads(const std::string& column) const;
    bool operator==(const SavedColumns&) const = default;
};
// `problems`: a sentence for each parameter that cannot be read; it is then
// taken as not set, and stays on the node until the user changes it.
SavedColumns ReadSavedColumns(const std::map<std::string, std::string>& parameters, std::vector<std::string>& problems);
// Writes only what differs between the two, so a node nothing was changed on
// keeps its parameters to the byte.
void WriteSavedColumns(const SavedColumns& before, const SavedColumns& now, std::map<std::string, std::string>& parameters);
// `now` with what `edited` changed of `before`: the node was written elsewhere
// while its page was edited.
SavedColumns EditsOn(const SavedColumns& before, const SavedColumns& edited, SavedColumns now);
// Fits the choices to the columns the data has: a label or a column to read
// that it lacks goes, and the label, the event and `needed` are read whatever
// the list says. A list that changes is in the data's order. False: none of the
// columns to read is there (the list is then left as it was).
bool KeepColumnsThere(SavedColumns& saved, const std::vector<std::string>& there, const std::vector<std::string>& needed = {});

// --- What Apply found -----------------------------------------------------

struct CheckedTable {
    TableCheck found;
    std::string read_with;  // ReadWith, when it was made
    std::string problem;    // why it could not be made; empty: it was
};

// --- The page -------------------------------------------------------------

// What the graph makes of the sounds of a column. Found by the page, as
// audio_input_view::SoundBecomes says it.
struct MadeOfSound {
    std::string words;    // "Mel Spectrogram: 40 bands, n_fft 256, hop 128"
    std::string frames;   // what a recording gives of it, for the hover
    std::string warning;  // what is wrong, or missing
    int node = -1;        // the node that makes it; -1: none does yet
    bool can_add = true;  // one can be put after its pin; false: it has none
    bool operator==(const MadeOfSound&) const = default;
};
// The shares of the Data Split the rows go to.
struct RowShares {
    std::string split;  // its name
    double train = 0.0, validation = 0.0, test = 0.0;
    bool about = false;  // it splits class by class, or whole classes: the counts are near these shares
    bool operator==(const RowShares&) const = default;
};

struct ColumnsFacts {
    std::vector<ColumnLook> looks;
    bool looks_whole = true;  // every column of the data has a look; false: those that were loaded
    const DatasetProfile* profile = nullptr;  // when the table was profiled: it counts every row
    SavedColumns saved;
    std::string weight_column;  // the Data Loader's: it draws rows by it
    // The loss's, when the graph was compiled: how it reads the label (a type's
    // id; empty: as its column), and what it reads after it.
    std::string label_type;
    std::string label_note;  // why the label is not chosen here; empty: it is
    std::optional<std::vector<std::string>> more_targets;
    bool has_loader = false;     // a Data Loader without pins of its own has Data and Labels
    bool steps_between = false;  // a step reads the columns before the Data Loader: its pins are not these
    std::string split_label;     // the label the Data Split of the graph names itself
    std::vector<DataPin> pins;   // the Data Loader's own; empty: it saved none
    std::vector<bool> wired;     // by pin
    // The columns read by a use that names them itself (a folder of files, a
    // text and its label), one without a type as its cells say: the others are
    // not in use, and nothing of them is chosen here. The note says why.
    std::optional<SetColumns> fixed;
    std::string fixed_note;
    bool can_leave = true;    // the load can leave columns in the file
    std::string time_column;  // the rows are sorted by it, so it is always read
    std::map<std::string, MadeOfSound> made_of;  // by Sound column
    std::string feature;      // the node whose frames a list counts in, with its settings, as one text: a check reads with them
    size_t rows = 0;          // of the loaded table; 0: it is not loaded
    std::optional<RowShares> shares;
    std::shared_ptr<const CheckedTable> check;  // of the loaded table; null: it was not checked
    bool checking = false;    // Apply's check is being made
};

// What a column is for. Off, Id, Group and Weight are roles that keep it out of
// the inputs.
enum class ColumnUse { Input, Label, Event, Group, Weight, Id, Off };

struct ColumnRow {
    size_t look = 0;  // its position in the looks
    std::string name;
    ColumnUse use = ColumnUse::Input;
    std::string use_word;      // "Label"; empty for an input and a column that is off
    bool in_use = false;       // it is given to the graph; `pin` says whether anything reads it
    bool can_turn = true;      // the Use box can be clicked
    std::string use_note;      // why it is not in use, or cannot be turned
    TypeOption type;           // id empty: no type reads it
    bool chosen = false;       // the user chose the type
    std::string type_note;     // why its type is not chosen here; empty: it is
    std::string in_the_file;   // "mu naf: 3 to 11 characters"
    std::string distinct, missing;
    std::string pin;           // the pin that reads it, else kNotUsed
    std::vector<std::string> warnings;
};

struct ColumnsView {
    std::vector<ColumnRow> rows;
    std::string usable;      // "358 of 360 rows usable", as the cells were read last; empty: not checked
    bool all_usable = true;
    std::string check_line;  // that the cells are being read, are not read yet, or are to be read again
    bool check_warns = false;
    std::string parts;       // "Rows: Train 288, Validation 36, Test 36 (Data Split)"
    std::vector<std::string> warnings;  // of the page: equal names, wired pins without a column
    std::vector<DataPin> pins;          // the Data Loader's, else those the columns give
    std::string summary;                // "3 of 5 columns in use, 2 pins": those a pin reads
    std::string label_line;             // what is the label, or what it means that none is
    // The row of a column named like a label, when none is chosen: an offer,
    // nothing picks a label by its name.
    std::optional<size_t> label_offer;
};

SetColumns SetOf(const ColumnsFacts& facts);
ColumnsView BuildColumnsView(const ColumnsFacts& facts);

// Whether Apply reads the cells of these columns: a Sound column in use, or a
// Number list that counts in one. No other table pays for it.
bool NeedsCheck(const SetColumns& set, const ColumnReadings& readings);
// What a check reads the cells with, as one text: another one means that the
// cells are to be read again.
std::string ReadWith(const ColumnsFacts& facts);

// The help under the rows: how each type is found.
std::string HowFoundText();

// The types for a row's buttons, every one that is there in the order they were
// registered; one that cannot read the column says why.
struct TypeChoiceRow {
    std::string id, word;
    size_t place = 0;
    bool can_read = false;
    std::string words;  // the reason for it, or against it
};
std::vector<TypeChoiceRow> TypeChoicesOf(const ColumnsFacts& facts, const ColumnRow& row);

struct UseChoice {
    ColumnUse use = ColumnUse::Input;
    std::string word, help;
    std::string problem;  // why it cannot be chosen; empty: it can
};
std::vector<UseChoice> UseChoicesOf(const ColumnsFacts& facts, const ColumnRow& row);

// --- The card of a column -------------------------------------------------

// A setting of its type, drawn by its kind alone: which settings a type has,
// and every word of them, is one table in the .cpp.
struct CardSetting {
    struct Button {
        std::string word, help;
        bool chosen = false;
        bool can_press = true;  // false: it is chosen, or the only way there is
        std::string press;      // what a press writes; empty: the setting goes
    };
    std::string key;            // of ColumnReadings
    std::string label;          // empty: it follows the setting before it on its line
    std::string before, after;  // the words around a number
    std::string help;
    std::vector<Button> buttons;  // none: it is a whole number
    std::optional<int> number;    // empty: not set
    int least = 0, most = 0;
    std::string clear;            // the words of what takes the number away; empty: nothing does
    std::string note;             // under it: what the chosen way means
    bool note_warns = false;
};
struct CardLine {
    std::string label;
    std::vector<std::string> values;  // more than one: a chip each
    std::string hover;
    CheckTone tone = CheckTone::Plain;
    std::string link;    // the words of a link beside it; empty: none
    int show_node = -1;  // the link shows this node; -1: it adds the node that is missing
};
struct CardHint {
    ReadingHint hint;
    bool taken = false;  // the settings are these, and the cells are still to be read with them
};
struct ColumnCard {
    std::string title;  // empty: nothing more to say of this column
    std::vector<CardSetting> settings;
    std::vector<CardLine> lines;  // what becomes of it, and what Apply found
    std::vector<CardHint> hints;
    std::string closing_label, closing;
};
ColumnCard CardOf(const ColumnsFacts& facts, const ColumnsView& view, const ColumnRow& row);

inline constexpr const char* kNotReadYet = "Not read yet: Apply reads every row and opens the files its cells name.";
inline constexpr const char* kReadAgain = "Settings changed since these rows were read: Apply reads them again.";
inline constexpr const char* kReadingRows = "Reading the rows and opening the files their cells name...";
inline constexpr const char* kReadingStopped = "Reading the rows was stopped. Apply reads them again.";
inline constexpr const char* kHintTaken = "Chosen: select Apply to read the rows again.";

// --- Edits, on the facts the row was drawn from ---------------------------

// The label and the event column are one column each: choosing another gives the
// former one back as an input. Input chooses the type of a column that is off
// because its type is only a guess, and reads one that was not loaded.
void SetUse(ColumnsFacts& facts, const ColumnRow& row, ColumnUse use);
// The best guess chosen again takes the choice away, unless the column is in
// use only because it was chosen.
// Settings the new type does not have go.
void SetType(ColumnsFacts& facts, const ColumnRow& row, const std::string& type);
// An empty value takes the setting away. Those that hang on it come and go with
// it: other frames have a hop and a rate, seconds have none.
void SetReading(ColumnsFacts& facts, const ColumnRow& row, const std::string& key, const std::string& value);
void TakeHint(ColumnsFacts& facts, const ColumnRow& row, const ReadingHint& hint);
// Whether the column is read from the file at all. WhyLoaded: why it must be;
// empty: it can be left there.
void SetLoaded(ColumnsFacts& facts, const ColumnRow& row, bool loaded);
std::string WhyLoaded(const ColumnsFacts& facts, const ColumnRow& row);

}  // namespace cyxwiz::data_columns_view
