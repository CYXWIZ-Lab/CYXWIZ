#pragma once

// Causal-LM token windows read a row group at a time (TOFIX154 step 6), for
// a training set kept on disk: memory holds a few row groups' windows, not
// the corpus. Each phase (Train / Validation / Test) is a list of units, a row
// group of a Parquet file or 128K rows of a table in memory. Train orders the
// units from the epoch's seed and reads them a window at a time (TOFIX242
// 2.1d: as many units as ShuffleWindowParts allows, at least 4), the windows
// of all its units mixed; the batches come from a SequenceBatcher over the
// loaded window, so padding, targets and masks are the in-memory path's.
// Without shuffle (and for Validation / Test) a window is one unit, in order.

#include "data_budget.h"
#include "parquet_backed_dataset.h"
#include "sequence_batcher.h"
#include "sequence_token_window_input.h"
#include "cyxwiz/portable_random.h"

#include <arrow/api.h>
#include <arrow/util/byte_size.h>
#include <iterator>

#include <algorithm>
#include <array>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// One phase's windows: a Parquet file, or a table in memory.
struct SequenceWindowSource {
    static constexpr int64_t kTableUnitRows = 128 * 1024;
    std::shared_ptr<ParquetBackedDataset> file;
    std::shared_ptr<arrow::Table> table;

    bool Empty() const { return !file && !table; }
    std::shared_ptr<arrow::Schema> Schema() const { return file ? file->GetSchema() : table ? table->schema() : nullptr; }
    int Units() const {
        if (file) return file->GetNumRowGroups();
        return table ? static_cast<int>((table->num_rows() + kTableUnitRows - 1) / kTableUnitRows) : 0;
    }
    int64_t UnitRows(int unit) const {
        if (file) return file->GetRowGroupSize(unit);
        return std::min(kTableUnitRows, table->num_rows() - static_cast<int64_t>(unit) * kTableUnitRows);
    }
    // The unit's first row in its file or table
    int64_t UnitFirstRow(int unit) const {
        if (!file) return static_cast<int64_t>(unit) * kTableUnitRows;
        return file->GetRowGroupFirstRow(unit);
    }
    std::shared_ptr<arrow::Table> ReadUnit(int unit) const {
        if (file) return file->ReadRowGroup(unit);
        return table->Slice(static_cast<int64_t>(unit) * kTableUnitRows, kTableUnitRows);
    }
};

class ParquetSequenceBatcher : public IBatcher {
public:
    // phases: Train, Validation, Test (Validation / Test may be empty).
    ParquetSequenceBatcher(std::array<SequenceWindowSource, 3> phases, std::string token_column, int context,
                           SequenceBatcherConfig config, size_t vocabulary_size, std::vector<SequenceSample> first_train)
        : phases_(std::move(phases)), token_column_(std::move(token_column)), context_(context),
          config_(std::move(config)), vocabulary_size_(vocabulary_size), rng_(config_.seed),
          first_train_(std::move(first_train)) {
        config_.batch_size = std::max<size_t>(1, config_.batch_size);
        Reset();
    }

    Batch GetNextBatch() override {
        if (IsEpochComplete()) return {};
        if (!inner_ || inner_->IsEpochComplete()) LoadWindow();
        Batch batch = inner_->GetNextBatch();
        batch.last = --batches_left_ == 0;
        return batch;
    }

    void Reset() override { PrepareOrder(true); }

    bool BeginEpoch(uint64_t seed) override {
        rng_.seed(static_cast<std::mt19937::result_type>(seed));
        Reset();
        return true;
    }

    bool IsEpochComplete() const override { return batches_left_ == 0; }
    size_t GetNumBatches() const override { return batches_; }

    size_t GetNumSamples() const override {
        const auto& source = Source();
        if (source.file) return static_cast<size_t>(source.file->GetNumRows());
        return source.table ? static_cast<size_t>(source.table->num_rows()) : 0;
    }

    void SetPhase(BatcherPhase phase) override {
        if (phase_ == phase) return;
        phase_ = phase;
        // Do not reuse a partial batch from another role or advance the epoch RNG.
        PrepareOrder(false);
    }

    bool HasPhase(BatcherPhase phase) const override {
        return phase == BatcherPhase::Train || !phases_[Index(phase)].Empty();
    }

    void SetRoleTransform(const RoleTransform& /*transform*/) override {}
    void SetFlatten(bool /*flatten*/) override {}

private:
    bool DropLast() const { return phase_ == BatcherPhase::Train && config_.drop_last; }

    void PrepareOrder(bool restart) {
        const auto& source = Source();
        order_.resize(static_cast<size_t>(source.Units()));
        for (size_t i = 0; i < order_.size(); ++i) order_[i] = static_cast<int>(i);
        const bool shuffled = phase_ == BatcherPhase::Train && config_.shuffle;
        if (shuffled && restart) cyxwiz::portable::Shuffle(order_.begin(), order_.end(), rng_);
        window_units_ = shuffled ? ShuffleWindowParts(DataBudgetBytes(), UnitBytes(), order_.size()) : 1;
        next_unit_ = 0;
        inner_.reset();
        carry_.clear();
        batches_ = CountBatches();
        batches_left_ = batches_;
        if (!batches_ && phase_ == BatcherPhase::Train) std::vector<SequenceSample>().swap(first_train_);
    }

    size_t CountBatches() const {
        if (DropLast()) return GetNumSamples() / config_.batch_size;
        const auto& source = Source();
        size_t batches = 0;
        for (size_t first = 0; first < order_.size(); first += window_units_) {
            size_t rows = 0;
            for (size_t i = first; i < std::min(order_.size(), first + window_units_); ++i)
                rows += static_cast<size_t>(source.UnitRows(order_[i]));
            if (rows) batches += 1 + (rows - 1) / config_.batch_size;
        }
        return batches;
    }

    static size_t Index(BatcherPhase phase) {
        return phase == BatcherPhase::Val ? 1 : phase == BatcherPhase::Test ? 2 : 0;
    }
    const SequenceWindowSource& Source() const { return phases_[Index(phase_)]; }

    // One unit's size in memory (0: unknown)
    uint64_t UnitBytes() const {
        const auto& source = Source();
        const int units = source.Units();
        if (units <= 0) return 0;
        const uint64_t bytes = source.file    ? source.file->GetInMemoryBytesEstimate()
                               : source.table ? static_cast<uint64_t>(arrow::util::TotalBufferSize(*source.table))
                                              : 0;
        return bytes / static_cast<uint64_t>(units);
    }

    // The next window of the unit order, its windows in one batcher
    void LoadWindow() {
        // Release the completed window before decoding another. Drop Last
        // applies to the training epoch, never to individual file groups.
        inner_.reset();
        if (!first_train_.empty()) {
            // Shuffle can move group zero outside the first window. Avoid holding
            // that extra group in memory while decoding the selected window.
            const auto end = order_.begin() + std::min(order_.size(), window_units_);
            if (phase_ != BatcherPhase::Train || std::find(order_.begin(), end, 0) == end)
                std::vector<SequenceSample>().swap(first_train_);
        }
        auto samples = std::move(carry_);
        carry_.clear();
        do {
            const size_t end = std::min(order_.size(), next_unit_ + window_units_);
            for (; next_unit_ < end; ++next_unit_) {
                const int unit = order_[next_unit_];
                if (phase_ == BatcherPhase::Train && unit == 0 && !first_train_.empty()) {
                    if (samples.empty()) samples.swap(first_train_);
                    else {
                        samples.insert(samples.end(), std::make_move_iterator(first_train_.begin()),
                                       std::make_move_iterator(first_train_.end()));
                        std::vector<SequenceSample>().swap(first_train_);
                    }
                    continue;
                }
                const auto table = Source().ReadUnit(unit);
                if (!table) throw std::runtime_error("Token windows: could not read row group " + std::to_string(unit));
                const int column = table->schema()->GetFieldIndex(token_column_);
                std::string error;
                if (column < 0 ||
                    !AppendTokenWindowRows(table, column, context_, vocabulary_size_, config_.word_pad_id,
                                           samples, error, Source().UnitFirstRow(unit)))
                    throw std::runtime_error(error.empty() ? "Token windows: no token column '" + token_column_ + "'"
                                                           : error);
            }
        } while (DropLast() && samples.size() < config_.batch_size && next_unit_ < order_.size());

        SequenceBatcherConfig unit_config = config_;
        unit_config.train_indices.clear();
        unit_config.val_indices.clear();
        unit_config.test_indices.clear();
        unit_config.drop_last = false;
        unit_config.shuffle = phase_ == BatcherPhase::Train && config_.shuffle;
        unit_config.seed = static_cast<uint32_t>(rng_());
        if (DropLast() && samples.size() % config_.batch_size != 0) {
            // Choose the tail after mixing so the same last rows are not always discarded.
            if (unit_config.shuffle) {
                std::mt19937 mix(unit_config.seed);
                cyxwiz::portable::Shuffle(samples.begin(), samples.end(), mix);
                unit_config.shuffle = false;
            }
            const size_t full = samples.size() - samples.size() % config_.batch_size;
            if (next_unit_ < order_.size() && batches_left_ > full / config_.batch_size)
                carry_.assign(std::make_move_iterator(samples.begin() + full), std::make_move_iterator(samples.end()));
            samples.resize(full);
        }
        inner_ = std::make_unique<SequenceBatcher>(std::move(samples), unit_config);
    }

    std::array<SequenceWindowSource, 3> phases_;
    std::string token_column_;
    int context_ = 0;
    SequenceBatcherConfig config_;
    size_t vocabulary_size_;
    std::mt19937 rng_;
    std::vector<SequenceSample> first_train_;
    std::vector<SequenceSample> carry_;
    size_t batches_ = 0;
    size_t batches_left_ = 0;
    BatcherPhase phase_ = BatcherPhase::Train;
    std::vector<int> order_;
    size_t next_unit_ = 0;
    size_t window_units_ = 1;
    std::unique_ptr<SequenceBatcher> inner_;
};

}  // namespace cyxwiz
