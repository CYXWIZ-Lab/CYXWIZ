#pragma once

// The batches of a run whose Data Loader gives each part of a row by a pin of
// its own (TOFIX222): one reader a wired pin (part_reader.h) over one order of
// the rows (split_row_order.h), joined into Batch::fields in the pins' order.
// It knows no type of data and not what a part is for: a type a plugin adds is
// read as the Engine's own are, and an unwired pin has no reader here.
// Train, Validation and Test are the parts of one table, read by phase.

#include "dataset_batcher.h"
#include "part_reader.h"
#include "role_transform.h"
#include "split_row_order.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

// f(first, rows) for every row of a set, some thousands at a time, where each is
// read once.
template <typename Function>
void ForEveryRow(size_t rows, Function&& f) {
    std::vector<uint32_t> numbers;
    for (size_t first = 0; first < rows; first += numbers.size()) {
        numbers.resize(std::min<size_t>(4096, rows - first));
        std::iota(numbers.begin(), numbers.end(), static_cast<uint32_t>(first));
        f(first, BatchRows{numbers});
    }
}

// What a PinsBatcher reads (run_pins.h makes it from a run).
struct PinsSource {
    std::shared_ptr<arrow::Table> table;
    std::vector<int8_t> parts;  // each row's part of the split: 0 Train, 1 Validation, 2 Test
    // One a wired pin, in the pins' order, then the parts that are made of one
    // (PartReader::MakePart).
    std::vector<std::unique_ptr<PartReader>> readers;
    std::vector<std::unique_ptr<PartReader>> asked;  // of unwired pins, which a reader above reads
    std::string normalized;                 // the pin Normalize scales; empty: none
    std::vector<std::string> column_names;  // that pin's columns, in order
    std::vector<std::string> class_names;   // of the label
    // The run's classes, whose counts and weights follow the Train rows that
    // leave (LeaveOutTrainRows), and the pin that gives a row's. Null: none.
    std::shared_ptr<LabelPolicy> labels;
    std::string label_pin;
    RowOrderSettings order;
    // The classes the order reads when no wired pin gives them. Null: not
    // needed, or a wired pin has them.
    std::unique_ptr<PartReader> classes;
    std::string classes_pin;  // the wired pin the rows' classes are read from; empty: `classes`
    std::vector<float> weights;  // the Weight column's, by row; empty: none
    // A set that knows its rows' classes and lengths by itself (a recording's
    // seconds) says them here, by row, in place of its pins. May be empty.
    std::function<std::vector<int>()> row_classes;
    std::function<std::vector<float>()> row_lengths;
    // What takes long and is not fitted, for PrepareData. May be empty.
    std::function<void(const std::function<bool()>& stopped)> prepare;
    // Asked once, when the readers are prepared: throws for rows, of these
    // parts, that the model cannot read. May be empty.
    std::function<void(const PartReaders&, std::span<const int8_t> parts)> check;
};

inline constexpr int8_t kNotRead = -2;  // of a part, and one of its pins could not give it
// The rows a pin cannot give (PartReader::RowsNotRead) leave their part: how
// many they are, in `first` what keeps the first of them from being read, and in
// `train` those of the Train part.
size_t TakeOutRowsNotRead(const PartReaders& readers, std::vector<int8_t>& parts, std::string& first, std::vector<uint32_t>* train = nullptr);

class PinsBatcher : public IBatcher {
public:
    explicit PinsBatcher(PinsSource source);
    ~PinsBatcher() override;

    Batch GetNextBatch() override;
    void Reset() override;
    bool BeginEpoch(uint64_t seed) override {
        order_.SetEpochSeed(seed);
        Reset();
        return true;
    }
    void SkipBatches(size_t batches) override;  // past them, unread
    bool IsEpochComplete() const override { return order_.Complete(); }
    size_t GetNumBatches() const override { return order_.Batches(); }
    size_t GetNumSamples() const override { return order_.RowsRead(order_.Phase()); }
    void SetPhase(BatcherPhase phase) override { order_.SetPhase(phase); }
    bool HasPhase(BatcherPhase phase) const override { return !Part(phase).empty(); }
    void SetDropLast(bool drop_last) override { order_.SetDropLast(drop_last); }
    void SetFlatten(bool /*flatten*/) override {}  // a part keeps its shape

    // Normalize's part of it, on the pin it scales: the loss reads its targets
    // from their own pins.
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return transform_ ? &*transform_ : nullptr; }
    void PrepareData(const std::function<bool()>& stopped = {}) override {
        if (prepare_data_) prepare_data_(stopped);
    }
    // The readers' preparation, once: what they fit on the Train rows is given
    // or fitted here, then the order of the rows is known.
    std::vector<FittedStep> PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                               const std::function<bool()>& stopped = {}) override;

    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    std::optional<std::vector<size_t>> PhaseItems() const override { return Part(order_.Phase()); }
    std::optional<std::vector<size_t>> TrainSourceItems() const override { return Part(BatcherPhase::Train); }
    size_t SourceSampleCount() const override { return parts_.size(); }
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override;
    std::vector<std::string> ClassNames() const override { return class_names_; }
    std::vector<std::string> FeatureColumnNames() const override { return column_names_; }
    std::optional<TrainChannelMoments> MeasureTrainChannels() const override;
    bool ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows, std::vector<std::string>& values,
                          std::string& error) const override;
    bool ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows, std::vector<double>& values,
                             std::string& error) const override;
    bool VisitPartColumns(const std::vector<std::string>& columns, const PartColumnsVisitor& visit,
                          std::string& error) const override;
    // Rows with the same values of a pin are one item, unless its reader says
    // what they hold (PartReader::Items); each pin asked for is numbered once.
    bool ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows, std::vector<int32_t>& items,
                           std::string& error) const override;

    const std::vector<size_t>& Part(BatcherPhase phase) const { return order_.Part(phase); }
    const PartReader* Find(const std::string& pin) const { return readers_.Find(pin); }
    // What its pins read besides the table (PartReader::FilesRead), once they are
    // prepared. Empty: nothing.
    std::string FilesRead() const;

private:
    Batch Read(const BatchRows& rows);
    bool AsksThePins() const;  // the order of the rows reads what they say
    void PassOver(size_t batches);
    bool LeaveOutRowsNotRead();  // whether there were any
    void ReadRowFacts();
    void RefuseRowsWithoutSteps() const;
    // `column` when every one of `rows` lies in the table; null, with `error`.
    std::shared_ptr<arrow::ChunkedArray> ColumnFor(const std::string& column, const std::vector<int64_t>& rows,
                                                   std::string& error) const;

    std::shared_ptr<arrow::Table> table_;
    std::vector<int8_t> parts_;
    std::vector<std::string> pins_;
    PartReaders readers_;
    std::vector<std::string> column_names_, class_names_;
    std::shared_ptr<LabelPolicy> labels_;
    RowOrderSettings settings_;
    std::unique_ptr<PartReader> classes_;
    std::function<std::vector<int>()> row_classes_of_;
    std::function<std::vector<float>()> row_lengths_of_;
    std::function<void(const std::function<bool()>&)> prepare_data_;
    std::function<void(const PartReaders&, std::span<const int8_t>)> check_;
    std::string classes_pin_, label_pin_, normalized_;
    SplitRowOrder order_;
    uint64_t round_ = 0;  // the epoch's seed, or the number of the pass
    // How the pass at hand was begun, for the first preparation to begin it
    // again when the order reads what the pins say of the rows.
    std::optional<uint64_t> begun_with_;
    size_t passed_ = 0;
    std::optional<RoleTransform> transform_;
    bool prepared_ = false;
    std::vector<FittedStep> steps_;
    // What the order reads of the rows (RowFacts), by row.
    std::vector<int> row_classes_;
    std::vector<float> row_lengths_, row_weights_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> items_;  // ItemNumbersAtRows, by pin
};

}  // namespace cyxwiz
