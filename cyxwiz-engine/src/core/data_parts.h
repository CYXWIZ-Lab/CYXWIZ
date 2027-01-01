#pragma once

// The pins of a Data Loader as data (TOFIX222): each has a name, a type of data
// (data_types.h), the columns it reads and a few settings. The node saves the
// list in one parameter; its pins, Compile's checks and the readers of a batch
// (part_reader.h) all come from that list, never from the order of a file's
// columns: a link is saved by the position of its pin, so a new pin goes to the
// end, and a change says which positions moved.
//
//   text: text(text); speaker: category(speaker); durations: number_list(durations) as=int32
//   Data: numbers(*); Labels: category(*label)
//
// (*) every column of the type that no other pin reads; (*label) the column
// chosen as the label on the Data Input. A node without the parameter has Data
// and Labels, as every graph saved before it. What a pin is for, an input or an
// answer, is said by its wire, not here.
//
// Reads no data: a set is its columns' names and types.

#include "data_types.h"

#include <arrow/type_fwd.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kPinsParameter = "pins";  // of the Data Loader
inline constexpr const char* kDataPin = "Data";
inline constexpr const char* kLabelsPin = "Labels";
// The two columns of a set that is a folder of files.
inline constexpr const char* kFilesColumn = "file";
inline constexpr const char* kFolderColumn = "folder";

struct DataPin {
    enum class From {
        Columns,   // the columns named
        Together,  // every column of the type that no other pin reads
        // The column chosen as the label on the Data Input. Whether it is read
        // as a class or as a number is the loss's (RunLabelMode), not its type's.
        Label,
    };

    std::string name;
    std::string type;  // the id of a type of data
    From from = From::Columns;
    std::vector<std::string> columns;   // From::Columns; none: the pin waits for one
    std::string shorter_rows;           // the id of one of the type's choices; empty: its first
    int64_t cut_after = 0;              // the steps kept of a longer row; 0: all
    std::optional<DataType> stored_as;  // empty: the type's first

    bool operator==(const DataPin&) const = default;
};

// A column of the set the pins are matched to.
struct SetColumn {
    enum class Known {
        Guessed,  // from a look at some cells
        Stored,   // told by how the column is stored
        Chosen,   // by the user
    };

    std::string name;
    std::string type;  // the id of its type; empty: not known, or none reads it
    // A pin that reads columns together takes only those whose type is not a
    // guess, so what a run reads never depends on a look at some rows.
    Known known = Known::Guessed;
    bool in_use = true;  // false: turned off, or kept out by its role
    bool label = false;  // chosen as the label on the Data Input
    // 1, 2, ...: the loss reads it after the label, in this order; never an
    // input. 0: it is no further target.
    size_t target = 0;

    bool operator==(const SetColumn&) const = default;
};
using SetColumns = std::vector<SetColumn>;

// What the Data Input says of its columns.
struct ColumnSettings {
    std::map<std::string, std::string> types;  // chosen by the user: column -> type id (kColumnTypesParameter)
    std::vector<std::string> kept_out;         // turned off, or kept out by a role (RoleKeptOutColumns)
    std::string label;
    // What the loss reads after the label (TrainingTargetColumns): a continuous
    // target's <label>_1, <label>_2 ..., a time-to-event loss's event column.
    std::vector<std::string> more_targets;
};
inline constexpr const char* kColumnTypesParameter = "column_types";  // of the Data Input
// {"code": "category"}, as column_roles is held; empty for no choices. False,
// with a sentence, for a text that is not such an object.
std::string ColumnTypesText(const std::map<std::string, std::string>& types);
bool ReadColumnTypes(const std::string& text, std::map<std::string, std::string>& types, std::string& error);
// The columns whose chosen type reads texts or names (TypeOfData::as_written):
// what the load of the Data Input's file is told. None where the choices cannot
// be read, which Compile says.
std::vector<std::string> ColumnsAsWritten(const std::map<std::string, std::string>& data_input);
std::vector<std::string> ColumnsReadAsWritten(const std::map<std::string, std::string>& types);  // of the choices themselves

inline constexpr const char* kColumnReadingParameter = "column_reading";  // of the Data Input
// How the cells of a column are read, by column, then by setting; only what the
// user changed is there. Each type says which settings it takes:
//   Sound        sample_rate   Hz (none: the files' own)
//   Text         lower_case    "false" keeps the case
//   Number list  counted_in    what its numbers count in a sound: "mel_frames",
//                              "frames", "seconds", "milliseconds"; none: they
//                              are only numbers
//                hop, rate     with "frames": one frame every `hop` samples at `rate` Hz
//                sound, text   the columns it counts in and for, where the
//                              table has more than one of them in use
inline constexpr const char* kSampleRateReading = "sample_rate";
inline constexpr const char* kLowerCaseReading = "lower_case";
inline constexpr const char* kCountedInReading = "counted_in";
inline constexpr const char* kCountedHopReading = "hop";
inline constexpr const char* kCountedRateReading = "rate";
inline constexpr const char* kCountedSoundReading = "sound";
inline constexpr const char* kCountedTextReading = "text";
using ColumnReadings = std::map<std::string, std::map<std::string, std::string>>;
// {"text": {"lower_case": "false"}}; a column without settings is not written.
std::string ColumnReadingText(const ColumnReadings& readings);
bool ReadColumnReading(const std::string& text, ColumnReadings& readings, std::string& error);

// The columns of a table: a type the user chose, else the one its storage says,
// else, with `samples` (one a column, SampleColumns), the best guess. Numbers
// that are stored as text are guessed and stay turned off until the user
// chooses their type: they were no input before.
SetColumns TableColumns(const arrow::Schema& schema, const ColumnSettings& settings,
                        const std::vector<ColumnSample>* samples = nullptr);
// The same with the guesses made before: `best(i)` is the id of the type the
// cells of column i say, empty for none. Asked only for a column that needs it.
SetColumns TableColumns(const arrow::Schema& schema, const ColumnSettings& settings,
                        const std::function<std::string(size_t)>& best);
// A folder of files of type `type`, and with `classes` the folders' names.
SetColumns FolderColumns(const std::string& type, bool classes);

// --- The saved list -------------------------------------------------------

// Reads back as the same pins. Names are written in double quotes, a quote
// inside doubled, when they hold a mark of the format, or are empty.
std::string PinsText(const std::vector<DataPin>& pins);
// False, with a sentence that says where, for a text that is not a list; `pins`
// is then left as it was. A type nobody registered is kept (its plugin may come
// back): PinsProblem names it.
bool ParsePins(const std::string& text, std::vector<DataPin>& pins, std::string& error);
// The pins of a list as far as it can be read, each at its place in it: one with
// a setting this version does not know keeps its name, type and columns, and
// the wires saved by the places stay on their pins. ParsePins' for a whole list.
std::vector<DataPin> ReadablePins(const std::string& text);

// A list that cannot be used, whatever the data: no pins, a pin without a name,
// two of one name, a type that is not there, a setting the type does not have.
// Empty: it can.
std::string PinsProblem(const std::vector<DataPin>& pins);

// --- The pins of a set ----------------------------------------------------

// What a node without a saved list has: Data at 0 (the number columns, else the
// set's first input) and Labels at 1.
std::vector<DataPin> DataAndLabels(const SetColumns& set);
// The pins a set gives: one input and an answer are Data and Labels; more
// inputs have a pin each (the number columns share one), by the column's name,
// in the set's order, and the label last.
std::vector<DataPin> PinsForSet(const SetColumns& set);
// `name`, or "name 2", "name 3" when a pin has it.
std::string FreePinName(const std::string& name, const std::vector<DataPin>& pins);

// The columns pin `pin` reads, by position in `set`, in order; for the label's
// pin the label, then the further targets. Of columns of one name a pin that
// names it reads the first.
std::vector<int> ColumnsOfPin(const std::vector<DataPin>& pins, size_t pin, const SetColumns& set);

// --- Changing the list ----------------------------------------------------

struct PinMove {
    int from = 0;
    int to = -1;  // -1: the pin is gone, and its links with it
    bool operator==(const PinMove&) const = default;
};
struct PinsChange {
    std::vector<DataPin> pins;
    std::vector<PinMove> moves;        // only the pins whose position changed
    std::vector<std::string> reports;  // in words, for the user
};
PinsChange AddPin(std::vector<DataPin> pins, DataPin pin);  // at the end, its name made free
PinsChange RemovePin(std::vector<DataPin> pins, size_t at);
PinsChange MovePin(std::vector<DataPin> pins, size_t from, size_t to);

// "Match to the data again". A pin keeps its column when the set has it; else
// it takes the column of the pin's own name, else the first of its type, that no
// pin reads. A pin without a column goes when nothing is wired to it, and stays
// and is reported when something is. The columns in use that no pin reads get
// one at the end, and a type the user chose for a column becomes its pin's.
// Data and Labels stay the two of a set with one input.
// `wired`: by position; a missing one is not wired.
PinsChange MatchPins(const std::vector<DataPin>& pins, const SetColumns& set, const std::vector<bool>& wired);
// What keeps wired pins from being read, a sentence a pin: its column is not in
// the set, is turned off, or it has none.
std::vector<std::string> WiredPinProblems(const std::vector<DataPin>& pins, const SetColumns& set,
                                          const std::vector<bool>& wired);

// --- Recordings with their texts -------------------------------------------

// The columns of such a table; empty: it has none.
struct RecordingColumns {
    std::string audio, text, speaker, durations;
    bool operator==(const RecordingColumns&) const = default;
};
// The pins its Data Loader starts with, in this order, and their names.
inline constexpr const char* kSpeechTextField = "text";
inline constexpr const char* kSpeechSpeakerField = "speaker";
inline constexpr const char* kSpeechAudioField = "audio";
inline constexpr const char* kSpeechDurationsField = "durations";
std::vector<DataPin> RecordingPins(const RecordingColumns& columns);
// Each column's type of data.
std::map<std::string, std::string> RecordingColumnTypes(const RecordingColumns& columns);

}  // namespace cyxwiz
