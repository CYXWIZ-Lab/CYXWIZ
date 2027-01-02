#pragma once

// The rows of a batch for one pin of the Data Loader (TOFIX222). A type of data
// (data_types.h) gives a reader; a reader says what its rows are (PartFormat)
// and writes the ones asked for into memory the caller keeps from batch to
// batch; ReadPart joins them: stacked, or filled up to the longest with their
// lengths beside. Which rows make a batch is the row order's business, what a
// pin is for is the wire's: a reader knows neither.
//
// How the other types fit:
// - Pictures (picture_reader.h): a row is {height, width, channels} of one size,
//   gathered from the prepared files, and changed and scaled, in WriteOnDevice.
//   Random changes are drawn, only when `training`, from the pin's own generator
//   of the epoch (BatchRows::draws), begun from the epoch's seed alone: two pins
//   of a row with the same steps are changed alike, and a run resumed inside an
//   epoch passes over what the skipped batches drew.
// - Sounds (sound_reader.h): rows have steps (frames) and {bands}. The features
//   are the reader's, made once in Prepare and kept; Lengths gives each row's
//   frames, Time what a frame is, Seconds how long a row lasts.
// - A value that depends on another pin (durations fitted to a sound's frames,
//   counted_list_reader.h): the reader names that pin in Reads(), is prepared
//   after it, and asks it for the Lengths of the rows it fits. Two pins of the
//   same lengths are given the same number of steps when their formats have the
//   same `longest`, `multiple` and `above`.
// - A part that no pin gives, made of a pin's rows (a recording's pitch): the
//   pin's reader makes its reader (MakePart).

#include "batch_uploads.h"
#include "data_parts.h"
#include "data_types.h"
#include "dataset_batcher.h"
#include "fitted_step.h"
#include "missing_columns.h"
#include "normalize_divisor.h"

#include <arrow/type_fwd.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;
struct RoleTransform;
struct TrainingConfiguration;

// What one batch asks of every reader.
struct BatchRows {
    std::span<const uint32_t> rows;  // positions in the set, in the batch's order; a row may come more than once
    bool training = false;           // random changes are made; never for Validation and Test
    uint64_t round = 0;              // the epoch
    uint64_t first = 0;              // the place of rows[0] in the epoch's order
    // The reader's generator of the epoch, where this batch's draws begin; null
    // when it draws none (PartReader::Draws) or the batch is not a Train one.
    std::mt19937* draws = nullptr;
};

// What a reader's rows are, known after Prepare.
struct PartFormat {
    DataType dtype = DataType::Float32;
    std::vector<size_t> row;  // a row's axes after its steps: {} one value, {784} columns, {40} bands
    // Rows have their own number of steps: a batch is [rows, steps, row...], and
    // PaddedBatchSteps rounds the steps with `multiple` and `above`.
    bool steps = false;
    size_t longest = 1;  // the most steps of any row the run reads (after Cut after)
    size_t shortest = 0;  // the fewest, where the reader counts them (number lists)
    size_t multiple = 1, above = 0;
    double filler = 0.0;  // what shorter rows are filled up with
    // The values are ids from 0 to below this, for an Embedding or a loss that
    // reads classes; 0: they are not ids, or how many there are is not known.
    size_t ids = 0;

    size_t RowBytes() const;  // of one step, or of a row without steps
    bool OneLength() const { return shortest == longest; }  // every row has as many steps
};

// A text as ids of a vocabulary: the ids of `text` appended to `ids`.
using TextEncoder = std::function<void(std::string_view text, std::vector<int32_t>& ids)>;

// What a type makes its reader from.
struct PartSource {
    DataPin pin;
    std::shared_ptr<arrow::Table> table;  // the set's rows; null when they are files alone
    std::vector<int> columns;             // the table's columns the pin reads, by position (ColumnsOfPin)
    std::string folder;                   // where the files its cells name are
    std::map<std::string, std::string> reading;  // how the cells of its first column are read (ColumnReadings)
    // Every pin of the Data Loader, for a reader whose values depend on another one's.
    struct PinBeside {
        DataPin pin;
        std::vector<int> columns;
        bool wired = false;
    };
    std::vector<PinBeside> beside;
    // The run's classes when the pin is the label (label_policy.h): the reader
    // uses them and fits none. Null: a Category's values are numbered from the
    // Train rows.
    std::shared_ptr<const LabelPolicy> classes;
    // A Text pin's vocabulary, and what fills its shorter rows. None: a text's
    // characters, the vocabulary fitted on the Train rows (kTextCharacters).
    TextEncoder encode;
    int32_t pad_id = 0;
    bool lowercase = true;  // the fitted characters are lowered first
    // The run (a picture's size, a sound's features and Normalize), while the
    // reader is made; null in tests.
    const TrainingConfiguration* run = nullptr;
};

class PartReader;

struct PartPreparation {
    // Each row's part of the split: 0 Train, 1 Validation, 2 Test, any other
    // number: a row the run does not read. Empty: every row is a Train row.
    std::span<const int8_t> parts;
    std::function<bool()> stopped;  // asked now and then; may be empty
    // What was fitted on the Train rows (fitted_step.h), by pin (FittedStep::node):
    // a step that is there is used, else the reader fits one and adds it, unless
    // `may_fit` is false (a trained model's run): then it throws. Null: fit.
    std::vector<FittedStep>* fitted = nullptr;
    bool may_fit = true;
    // All the steps the run was given, also those of no pin: a node that scales
    // a pin keeps what it learned under its own name. A reader that uses one
    // adds it to `fitted`. Null: none.
    const std::vector<FittedStep>* given = nullptr;
    // The readers that were prepared before, by pin name; null, with format_only:
    // what its rows are is not known yet (PartReader::Known).
    const std::map<std::string, const PartReader*>* prepared = nullptr;
    // Compile asks only what the rows are, and the screen waits for it: no file a
    // cell names is opened, and nobody who reads one is waited for. A reader that
    // has to read them for its answer says so (PartReader::Known).
    bool format_only = false;

    int PartOf(size_t row) const { return parts.empty() ? 0 : parts[row]; }
    bool Uses(size_t row) const { return PartOf(row) >= 0 && PartOf(row) <= 2; }
};

// Reused by every Write of one caller.
struct PartScratch {
    std::vector<int64_t> rows;
    std::vector<int32_t> ids;
};

// After Prepare a reader is only read: several callers may use one, each with
// its own memory.
class PartReader {
public:
    // Throws when the pin asks for what its type does not have.
    explicit PartReader(const PartSource& source);
    virtual ~PartReader() = default;
    PartReader(const PartReader&) = delete;
    PartReader& operator=(const PartReader&) = delete;

    // The pins whose readers must be prepared before this one.
    virtual std::vector<std::string> Reads() const { return {}; }
    // The columns with missing cells in the rows the run reads, for the one
    // refusal of the whole loader.
    virtual void CountMissing(const PartPreparation& /*preparation*/, std::vector<MissingColumn>& /*missing*/) const {}
    // Everything that is done once for the run. False: it was stopped. Throws,
    // naming the pin, the column and the row, for data that cannot be read.
    virtual bool Prepare(const PartPreparation& preparation) = 0;

    // After a Prepare with format_only: false when its rows take files that were
    // not read yet (FilesReadSoFar). Nothing else is asked of it then but Time.
    virtual bool Known() const { return true; }

    // Each row's steps (Format().steps), one per row of the batch.
    virtual void Lengths(const BatchRows& /*batch*/, int32_t* /*lengths*/) const {}
    // The rows one after another at `out`, each Format().RowBytes() x max(steps, 1)
    // bytes; with steps only a row's own `lengths` are written: the join fills
    // the rest. `lengths` is empty without steps.
    virtual void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out,
                       PartScratch& scratch) const = 0;
    // A reader whose values are made on the device gives the whole batch here,
    // filled up, and returns true; Write is then not called.
    virtual bool WriteOnDevice(const BatchRows& /*batch*/, std::span<const int32_t> /*lengths*/, size_t /*steps*/,
                               Tensor& /*values*/) const {
        return false;
    }

    // Random changes are made to its Train rows, drawn from BatchRows::draws (or,
    // beside a pin with other random steps, by the batch's round and first).
    // Known before Prepare.
    virtual bool Draws() const { return false; }
    // What a Train batch of `rows` rows draws, drawn and left: a resumed run
    // passes over the batches it has trained on.
    virtual void PassOver(size_t /*rows*/, std::mt19937& /*draws*/) const {}

    // Normalize's numbers, before the first batch, for a reader whose rows are
    // made on the device and scaled there; false: they are scaled where Write
    // put them.
    virtual bool SetNormalize(const RoleTransform& /*transform*/) { return false; }
    // After Prepare: the mean and deviation of each channel of these rows before
    // Normalize; nullopt: they are measured from the rows themselves.
    virtual std::optional<TrainChannelMoments> MeasureChannels(std::span<const size_t> /*rows*/) const { return std::nullopt; }

    // After Prepare, by row: a number for what the row holds, equal for the same
    // thing (a picture's file). Empty: rows of equal values hold the same.
    virtual std::span<const uint32_t> Items() const { return {}; }
    // After Prepare: the rows it cannot give, ascending, and in `why` what keeps
    // the first of them from being read. They leave their part of the split.
    virtual std::vector<uint32_t> RowsNotRead(std::string& /*why*/) const { return {}; }
    // Whether that can be. It is then prepared before those that read every
    // row, which learn of the rows that stay.
    virtual bool CanLoseRows() const { return false; }
    // After Prepare: what tells that a file its cells name has changed (SHA-256
    // over each one's path, size and time), for a run that is resumed. Empty:
    // it reads the table alone.
    virtual std::string FilesRead() const { return {}; }
    // The file `row`'s part is read from, once prepared. Empty: it lies in the table.
    virtual std::string FileOfRow(size_t /*row*/) const { return {}; }

    // After Prepare, of rows that last: `rate` samples a second, `step` of them
    // from one step to the next, and in samples the shortest and the longest
    // of the rows that `parts` has in a part (PartPreparation::parts). Zero: its
    // rows are no time, or how long they are is not known.
    struct TimeOfRows {
        int rate = 0, step = 0;
        int64_t shortest = 0, longest = 0;
    };
    virtual TimeOfRows Time(std::span<const int8_t> /*parts*/) const { return {}; }
    // After Prepare, by row: how many seconds it lasts, which is its length for
    // an order that reads the rows' lengths. Empty: its steps are.
    virtual std::vector<float> Seconds() const { return {}; }
    // Before Prepare: the reader of a part that is made of its rows and that no
    // pin gives (CompiledFieldPin::made_of). It names this pin in Reads(). Null:
    // it makes no such part.
    virtual std::unique_ptr<PartReader> MakePart(const std::string& /*name*/) { return nullptr; }

    const PartFormat& Format() const { return format_; }
    const DataPin& Pin() const { return pin_; }
    const ShorterRows* Shorter() const { return shorter_ ? &*shorter_ : nullptr; }

protected:
    // "Pin 'speaker', column 'who': "
    std::string Where(const std::string& column) const;

    const DataPin pin_;
    PartFormat format_;

private:
    std::optional<ShorterRows> shorter_;
};

// The reader of `source.pin`, from its type. Throws, saying what to do, when
// the type is not registered or has no reader.
std::unique_ptr<PartReader> MakePartReader(const PartSource& source);

// How many times the files that cells name were read, by any reader or check: a
// format that was not known may be known since it last changed.
uint64_t FilesReadSoFar();
void CountFilesRead();

// One pin's part of a batch. `memory` is the caller's, kept from batch to
// batch: its buffers grow to the largest batch and stay.
struct PartMemory {
    std::vector<std::byte> values;
    std::vector<int32_t> lengths;
    PartScratch scratch;
    TableNormalize normalize;  // of a pin whose rows Write gives
    std::optional<uint64_t> drawn_round;  // the epoch `draws` is in
    std::mt19937 draws;
};
BatchField ReadPart(const PartReader& reader, const BatchRows& batch, PartMemory& memory);

// The readers of the pins a run uses, over one set of `rows` rows.
class PartReaders {
public:
    // `asked`: readers of pins that are no part of a batch, which one of
    // `readers` reads (PartReader::Reads): prepared, and found by name.
    PartReaders(std::vector<std::unique_ptr<PartReader>> readers, size_t rows,
                std::vector<std::unique_ptr<PartReader>> asked = {});

    // Refuses missing values, all pins in one message (missing_values.h), then
    // prepares the readers, a pin that another one reads first. False: stopped.
    bool Prepare(PartPreparation preparation);
    // The pins whose rows are not known after a Prepare with format_only.
    const std::vector<std::string>& Unread() const { return unread_; }
    // Normalize's numbers for the rows of `pin`, whose columns are `columns`.
    void SetNormalize(const std::string& pin, const RoleTransform& transform, const std::vector<std::string>& columns);
    // A field a pin, in the pins' order. One caller at a time, its Train batches
    // in the epoch's order. No rows: no fields.
    std::vector<BatchField> Read(const BatchRows& batch);
    // Whether a batch that is not read has to be passed over (PartReader::PassOver).
    bool AnyDraws() const;
    void PassOver(const BatchRows& batch);

    const std::vector<std::unique_ptr<PartReader>>& All() const { return readers_; }
    const PartReader* Find(const std::string& pin) const;  // of both
    // f(reader) for each of both, the batch's first.
    template <typename Function>
    void ForEach(Function&& f) const {
        for (const auto& reader : readers_) f(*reader);
        for (const auto& reader : asked_) f(*reader);
    }

private:
    std::mt19937* DrawsOf(size_t reader, const BatchRows& batch);

    std::vector<std::unique_ptr<PartReader>> readers_, asked_;
    std::vector<PartMemory> memory_;  // one a reader of `readers_`
    std::vector<std::string> unread_;
    size_t rows_;
};

// The built-in types' readers, over a table's columns. Columns stored as
// numbers or as lists of numbers are read where they lie; texts are made into
// numbers once. Missing cells (empty, NaN, an empty text) are refused.
//
// Numbers: [rows, columns], every column of the pin; true / false as 1 / 0.
// The label with the run's classes (PartSource::classes): its class numbers,
// [rows, 1], as a binary loss reads two classes ("yes" and "no", 1 and 2).
std::unique_ptr<PartReader> MakeNumbersReader(const PartSource& source);
// Category: a class number a row. The values of the Train rows are numbered in
// the order of class names (SortClassNames; numbers in number order), and a
// value only Validation or Test rows hold is refused. With the run's classes
// (PartSource::classes): theirs. A binary loss's targets that are kept as
// probabilities are no classes: Numbers reads them.
std::unique_ptr<PartReader> MakeCategoryReader(const PartSource& source);
// Text: each row's token ids, made once: by PartSource::encode, or one a
// character of the vocabulary its Train rows give.
std::unique_ptr<PartReader> MakeTextReader(const PartSource& source);
// Number list: each row's numbers. Stored as whole numbers it refuses a
// fraction instead of rounding it. Lists that count something in the sound of
// their row are read by counted_list_reader.h.
std::unique_ptr<PartReader> MakeNumberListReader(const PartSource& source);

// The step a Category pin fits (fitted_step.h): its values by class number.
inline constexpr const char* kCategoryValues = "category_values";
// The values of such a step as they are shown, by class number.
std::vector<std::string> CategoryNames(const FittedStep& step);
// The step of a pin of every number column: their names, in the order the model
// learned them by. A table's Data keeps its own (table_feature_order.h).
inline constexpr const char* kNumberColumns = "number_columns";

}  // namespace cyxwiz
