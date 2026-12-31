#pragma once

// The Data Loader as Properties and its dialog show it (TOFIX222): its pins
// with what they read and where they go, the columns no pin reads, what each
// setting means for the data at hand, and the edits a screen holds until they
// are applied. Pure: the facts of the data and the graph are handed in
// (data_loader_facts.h gathers them), the screens draw what is here.

#include "data_parts.h"
#include "loader_settings.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gui {
struct MLNode;
struct NodeLink;
}  // namespace gui

namespace cyxwiz::loader_view {

// What is known of the data that reaches a Data Loader. Nothing known dims
// nothing: a setting is only called meaningless when the data says so.
struct Facts {
    bool linked = false;         // a Data Input reaches it
    std::string source;          // that node's name
    bool loaded = false;         // its data is loaded: `set` and `rows` are its own
    bool looking = false;        // the types of its columns are being found
    SetColumns set;
    // By column of `set`, the types that can read it, the best first; empty:
    // the types are not found yet.
    std::vector<std::vector<std::string>> readable_as;
    bool table = false;          // the rows of a table, not a folder of files
    bool one_length = false;     // every recording is cut or filled to one length before the batches
    std::vector<std::string> number_columns;  // of a table, for the Weight column
    std::string weight_column;   // the node's; never an input
    int64_t rows = -1;           // -1: not known
    double train_share = 0.8;    // the Data Split's
    std::string no_classes;      // why no row has a class, for what the graph learns; empty: they have, or not known
    std::optional<bool> random;  // a step of the graph changes a row at random; empty: not known
};

// --- Settings -------------------------------------------------------------

// The settings of a node with the edits made over them. An edit is what the
// user changed and nothing else: a value put back takes its edit away, and a
// setting the node lacks is not added by choosing what lacking it means.
class Settings {
public:
    Settings() = default;
    explicit Settings(std::map<std::string, std::string> saved);

    std::string Text(const std::string& key) const;  // the edit, else the node's, else what a missing one means
    int Int(const std::string& key) const;
    double Number(const std::string& key) const;
    bool On(const std::string& key) const { return Text(key) == "true"; }

    void Set(const std::string& key, const std::string& value);
    void Set(const std::string& key, const char* value) { Set(key, std::string(value)); }
    void Set(const std::string& key, int value) { Set(key, std::to_string(value)); }
    void Set(const std::string& key, double value);
    void Set(const std::string& key, bool value) { Set(key, std::string(value ? "true" : "false")); }
    void Remove(const std::string& key);  // the node is to lack it

    // The node changed under an open screen: the edits stay over what it has now.
    // True: it did.
    bool Follow(const std::map<std::string, std::string>& saved) {
        if (saved == saved_) return false;
        saved_ = saved;
        return true;
    }

    bool Changed() const { return !edits_.empty(); }
    void WriteTo(std::map<std::string, std::string>& parameters) const;
    std::map<std::string, std::string> Values() const;  // the node's with the edits

private:
    std::map<std::string, std::string> saved_;
    std::map<std::string, std::optional<std::string>> edits_;  // empty: removed
};
// What a Data Loader without the setting does, as a graph saved before the
// setting has it; "" for a setting it does not know.
std::string MissingMeans(const std::string& key);

// Why a setting has no meaning for this data and these other settings, and
// whether to lock it: a setting that is on although it has no meaning can still
// be turned off.
struct Meaning {
    std::string reason;  // empty: it has one
    bool locked = false;
};
Meaning MeaningOf(const std::string& key, const Settings& settings, const Facts& facts);

// What two settings that cannot both hold, or a value that is not one, need.
std::string Conflict(const Settings& settings);

// How a run ends: one choice over two settings.
enum class StopAfter { AllEpochs, Steps, Minutes };
StopAfter StopAfterOf(const Settings& settings);
void ChooseStopAfter(Settings& settings, StopAfter choice);
// "or after 30 minutes, whichever comes first": a graph that sets both.
std::string AlsoStopsAfter(const Settings& settings);

// Class balancing is one choice over two settings: a mode, "none" when it is
// off. On without a mode is oversampling, as a run takes it.
std::string BalanceMode(const Settings& settings);
void ChooseBalanceMode(Settings& settings, const std::string& mode);

// "about 9 batches per epoch"; empty when the rows are not known.
std::string BatchesAnEpochText(const Settings& settings, const Facts& facts);
// What Similar lengths together does to the filler, as far as it was measured
// (a share of the batches; below 0: not measured).
std::string SimilarLengthsText(double as_they_come, double similar);
// The settings in a line, for the node's description.
std::string DescriptionText(const Settings& settings);

// --- Pins -----------------------------------------------------------------

// The pins a Data Loader gives: the list it saved, else what one without a list
// has. `problem`: why a saved list cannot be used.
struct NodePins {
    std::vector<DataPin> pins;
    bool saved = false;
    // The four parts of batch_parts: shown, and not changed here.
    bool fixed = false;
    std::string problem;
};
NodePins PinsOf(const gui::MLNode& loader, const Facts& facts, const RecordingColumns& recordings = {});

// The list as a screen edits it: every change kept as one, from the node's list
// to the present one, so the links follow however many steps were made.
class PinsDraft {
public:
    PinsDraft() = default;
    explicit PinsDraft(std::vector<DataPin> pins);

    const std::vector<DataPin>& Pins() const { return pins_; }
    const std::vector<DataPin>& First() const { return first_; }  // the node's list
    // For each pin now its position in the node's list; -1 for a new one.
    const std::vector<int>& Before() const { return before_; }
    void Take(const PinsChange& change);  // one made from Pins()
    void Edit(size_t at, DataPin pin);
    bool Changed() const { return pins_ != first_; }
    PinsChange Change() const;

private:
    std::vector<DataPin> first_, pins_;
    std::vector<int> before_;
};

// A name for pin `at`: trimmed; `problem` when it is empty or another pin's.
std::string CheckedPinName(const std::vector<DataPin>& pins, size_t at, const std::string& typed, std::string& problem);
// Pin `at` as another type: it keeps its column when the type can read it, and
// takes the new type's own settings.
DataPin WithType(const DataPin& pin, const std::string& type);
// Pin `at` reading what `choice` says; its type follows a column of another type.
struct ColumnChoice {
    std::string words;
    DataPin::From from = DataPin::From::Columns;
    std::string column;       // of From::Columns
    bool chosen = false;
    std::string note;         // "Number list"; "turned off on the Data Input"
};
std::vector<ColumnChoice> ColumnChoices(const std::vector<DataPin>& pins, size_t at, const Facts& facts);
DataPin WithColumn(const DataPin& pin, const ColumnChoice& choice, const Facts& facts);
// The types to offer for a pin, those that can read its column first.
struct TypeChoiceRow {
    std::string id, word;
    size_t place = 0;       // in the list of types, for its colour
    std::string problem;    // why it cannot read the column; empty: it can, or not known
};
std::vector<TypeChoiceRow> TypeChoices(const DataPin& pin, const Facts& facts);
// A pin for a column no pin reads.
DataPin PinFor(const SetColumn& column);

struct PinRow {
    size_t at = 0;             // its position in the list
    std::string name;
    std::string type;          // its word; the id of a type that is not there
    size_t type_place = 0;     // in the list of types, for its colour; its size for one that is not there
    std::string reads;         // "column 'text'", "11 columns", "the label column 'time', with 'event'"
    std::string stored_as;
    std::string in_a_batch;    // "32 x tokens"
    std::string shorter_rows;  // "filled up to the longest"; "one value a row"
    bool can_cut = false;
    std::string cut_unit;
    bool wired = false;
    std::string wired_to;      // "the model", "the loss", "the model and the loss", "nothing yet"
    std::string nodes;         // the nodes it goes to, "Embed, CTC"; "nothing yet"
    std::string wires;         // "'Embed' Input, 'CTC' Targets", for the hover
    std::string problem;       // why a wired pin cannot be read
};
struct UnusedColumn {
    std::string name, type;    // the type's word; "" when none reads it
    size_t type_place = 0;
    size_t column = 0;         // its position in the set
    std::string note;          // why it is not used
};
struct PinsView {
    std::vector<PinRow> rows;
    std::vector<UnusedColumn> unused;
    std::string unused_line;   // "2 more columns in the file, not used"; empty: none
    std::string note;          // above the rows: what to do when the data is not there, or what is wrong
    bool note_warns = false;
};
// `outputs`: for each pin its output on `loader`, by position, -1 for a pin that
// is not on it yet.
PinsView BuildPins(const std::vector<DataPin>& pins, const std::vector<int>& outputs, const gui::MLNode& loader,
                   const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, const Facts& facts,
                   int batch_size);

// A line a pin: its name, and "Text, wired to the model".
std::vector<std::pair<std::string, std::string>> PinFacts(const PinsView& view);

// What "Match to the data again" would do, before it does it: a line a change,
// the pins that come and go among them. Empty: the pins fit the data.
std::vector<std::string> MatchLines(const std::vector<DataPin>& pins, const PinsChange& change);

inline constexpr const char* kPinsNote = "One pin for each column you use. The data says the type; the wire says what it is for.";
inline constexpr const char* kFixedPinsNote =
    "These four pins are the parts of the recordings, by the columns chosen on the Data Input.";

}  // namespace cyxwiz::loader_view
