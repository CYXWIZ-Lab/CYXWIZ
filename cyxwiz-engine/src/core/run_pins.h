#pragma once

// The pins of a run's Data Loader (TrainingConfiguration::loader_pins) over the
// table it reads (TOFIX222): the readers of the wired ones, for Compile, which
// asks what a row of each is, and for the run, which makes its batches of them.
// Both say what keeps a pin from being read in the same words.

#include "graph_compiler.h"
#include "part_reader.h"
#include "pins_batcher.h"

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;

// The table's columns as the run's pins are matched to them: `label`, what the
// losses read after it, the types chosen on the Data Input, and what is kept
// out of the inputs (the roles', the split's own column, the weight column).
SetColumns RunSetColumns(const TrainingConfiguration& config, const arrow::Schema& schema, const std::string& label);

// The names of the table's columns that no wired pin reads.
std::vector<std::string> ColumnsNoPinReads(const TrainingConfiguration& config, const arrow::Schema& schema,
                                           const std::string& label);

// Which pins of the list are wired, by position (their fields' roles).
std::vector<bool> WiredPins(const TrainingConfiguration& config);

// `config` as it reads its targets for `loss` alone, from a column.
TrainingConfiguration AsLossReads(const TrainingConfiguration& config, const CompiledLoss& loss);

// How the losses wired to the label's pin read it: as classes (a class number
// a row), or as numbers.
struct LabelReading {
    std::optional<TrainingConfiguration> as;  // the run as that loss reads it; empty: no loss reads the label's pin
    bool classes = false;
    std::string problem;  // two losses read it differently, or one reads what the pin cannot give
};
LabelReading ReadsLabel(const TrainingConfiguration& config);

// How a pin's reader is made, for a set that makes some itself (recordings).
using PartReaderMaker = std::function<std::unique_ptr<PartReader>(const PartSource&)>;

// What a PinsBatcher of `batch_size` reads: the wired pins' readers over
// `table`, whose rows are divided by `parts` (0 Train, 1 Validation, 2 Test).
// `labels` gets the label's classes, from the Train rows; `given_labels`: a
// trained run's, in their place. Throws, saying what to do, for a pin that
// cannot be read.
PinsSource MakePinsSource(const TrainingConfiguration& config, std::shared_ptr<arrow::Table> table,
                          const std::string& label, std::vector<int8_t> parts, int batch_size,
                          std::shared_ptr<const LabelPolicy>& labels,
                          const std::shared_ptr<const LabelPolicy>* given_labels = nullptr,
                          const PartReaderMaker& make = MakePartReader);

// The batches of `table` for a run, its readers not prepared yet. `whole`:
// every row is a Test row, and with no `given_labels` the label's classes are
// all of theirs.
std::shared_ptr<PinsBatcher> MakePinsBatcher(const TrainingConfiguration& config, std::shared_ptr<arrow::Table> table,
                                             const std::string& label, int batch_size,
                                             std::shared_ptr<const LabelPolicy>& labels, bool whole = false,
                                             const std::shared_ptr<const LabelPolicy>* given_labels = nullptr);

// Each row's part of the split: the marks the table has, else as the run's
// Data Split divides it. Throws with the reason when it cannot.
std::vector<int8_t> RunRowParts(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table,
                                const std::string& label);

// What a row of each wired pin is, by the pin's position; none for the label's
// pin, whose classes are the losses' business, and for the unwired ones. The
// last sets asked about are kept, so a graph compiled while it is drawn does
// not read its data again.
struct PinFormats {
    // The first row that has another number of steps in one pin than in another.
    struct Apart {
        size_t first = 0, second = 0;  // the pins, by position
        size_t row = 0;
        int32_t steps[2] = {};  // equal: the rows agree, and are filled up differently
    };
    std::vector<std::optional<PartFormat>> pins;
    std::vector<Apart> apart;      // two pins whose rows have steps, that do not agree
    // The things (pictures) a pin's rows hold, and how many of them are in more
    // than one part of the split.
    struct Shared {
        size_t pin = 0, things = 0, in_several_parts = 0;
    };
    std::vector<Shared> shared;
    std::vector<PartReader::TimeOfRows> times;  // how long the rows of each pin last, also of one that only another pin reads
    // The first row whose sound has fewer steps than its text, of two pins.
    struct TooFew {
        size_t text = 0, sound = 0;
        size_t row = 0;
        int32_t characters = 0, frames = 0;
        std::string file;
    };
    std::vector<TooFew> too_few;
    std::array<size_t, 3> rows{};  // in Train, Validation and Test
    std::string left_out;          // why the first row that leaves its part cannot be read; empty: none does
    std::string problem;           // why the rows cannot be read
};
std::shared_ptr<const PinFormats> PinFormatsOf(const TrainingConfiguration& config,
                                               const std::shared_ptr<arrow::Table>& table, const std::string& label);

// One row of `format` as a layer's input shape: its steps, the longest there
// are, then its other axes.
std::vector<size_t> RowShape(const PartFormat& format);
// Every batch has as many steps as the longest row of the set, so a layer may
// be as wide as they are.
bool StepsOfTheSet(const DataPin& pin);

// What keeps the compiled model from reading rows like `format` from pin
// `pin`: a row of another size than it was compiled for, more ids than an
// Embedding has rows, more classes than the model gives. Asked at Compile when
// the data is known, and again before the first batch.
struct PinRefusal {
    std::string words;
    int node_id = -1;  // where the fix is
    std::string node_name;
};
std::vector<PinRefusal> PinFormatRefusals(const TrainingConfiguration& config, size_t pin, const PartFormat& format);
// The same for pins the model reads step by step beside each other (a loss
// between the text's steps and its answers, an Add of two sequences): rows whose
// steps do not agree cannot be joined.
std::vector<PinRefusal> ApartRefusals(const TrainingConfiguration& config, const std::vector<PinFormats::Apart>& apart);
// A Monotonic Alignment gives every character at least one frame (TOFIX251
// 251.16a): a row of the two pins it aligns with fewer frames than characters.
std::vector<PinRefusal> AlignmentRefusals(const TrainingConfiguration& config, const std::vector<PinFormats::TooFew>& too_few);

}  // namespace cyxwiz
