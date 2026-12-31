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
// What the Data Loader's settings do here: SetLoader.

#include "data_budget.h"
#include "parquet_backed_dataset.h"
#include "sequence_batcher.h"
#include "sequence_token_window_input.h"
#include "table_row_facts.h"
#include "cyxwiz/portable_random.h"

#include <arrow/api.h>
#include <arrow/util/byte_size.h>
#include <iterator>

#include <algorithm>
#include <array>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

    // Everything the Data Loader says, as SequenceBatcher::SetLoader takes it.
    // Rows to use keeps the rows of the same windows in memory, Similar lengths
    // sorts within the units held, Views and Batches an epoch are as there.
    // What needs every window before an epoch begins is refused.
    void SetLoader(const RowOrderSettings& settings) {
        const LoaderSettings& loader = settings.loader;
        const auto refuse = [](const std::string& setting, const std::string& instead) {
            throw std::invalid_argument(setting + ", and these token windows are read from disk a part at a time: raise the "
                                        "data budget so that they are kept in memory, or " + instead);
        };
        if (loader.rows_per_class > 0)
            throw std::invalid_argument("Rows per class needs the class of every row, and a token window has none: set Rows "
                                        "per class to 0.");
        if (!loader.weight_column.empty())
            refuse("the Weight column reads the weight of every row before an epoch begins", "clear the Weight column.");
        if (loader.batch_by == LoaderSettings::CountBy::Length)
            refuse("Count by Length reads the length of every row before an epoch begins", "set Count by to Rows.");
        if (settings.Balances())
            spdlog::warn("ParquetSequenceBatcher: Balance training classes changes nothing: a token window has no class.");
        loader_ = loader;
        config_.batch_size = static_cast<size_t>(std::max(1, settings.batch_size));
        config_.shuffle = settings.shuffle;
        config_.drop_last = settings.drop_last && loader.rows != LoaderSettings::Rows::OneBatch;
        rng_.seed(settings.seed);
        ChooseRows(settings);
        Reset();
    }

    Batch GetNextBatch() override {
        if (IsEpochComplete()) return {};
        while (!inner_ || inner_->IsEpochComplete()) LoadWindow();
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
        if (Chosen()) return used_count_;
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
    bool Chosen() const { return phase_ == BatcherPhase::Train && !used_.empty(); }
    size_t BatchSize() const {
        return phase_ == BatcherPhase::Train
            ? config_.batch_size
            : static_cast<size_t>(loader_.ValidationBatchSize(static_cast<int>(config_.batch_size)));
    }

    // Rows to use: one bit a row of the Train windows.
    void ChooseRows(const RowOrderSettings& settings) {
        used_ = {};
        used_in_unit_.clear();
        kept_.clear();
        const auto& train = phases_[0];
        int64_t rows = 0;
        for (int unit = 0; unit < train.Units(); ++unit) rows += train.UnitRows(unit);
        if (settings.loader.rows == LoaderSettings::Rows::All || rows == 0) return;
        const auto count = static_cast<size_t>(rows);
        CheckChoiceMemory(count, count * (sizeof(size_t) + sizeof(uint32_t)));
        std::vector<size_t> every(count);
        std::iota(every.begin(), every.end(), size_t{0});
        const std::vector<uint32_t> used = ChooseUsedRows(settings, every, {});
        used_.assign(count, false);
        for (const uint32_t row : used) used_[row] = true;
        used_count_ = used.size();
        std::vector<SequenceSample>().swap(first_train_);
        for (int unit = 0; unit < train.Units(); ++unit) {
            const auto first = static_cast<size_t>(train.UnitFirstRow(unit)), end = first + static_cast<size_t>(train.UnitRows(unit));
            used_in_unit_.push_back(static_cast<size_t>(std::lower_bound(used.begin(), used.end(), end) -
                                                        std::lower_bound(used.begin(), used.end(), first)));
        }
        // The windows used are read once when all of them fit where a window of
        // units does.
        const double part = static_cast<double>(used_count_) / static_cast<double>(count);
        keeps_ = part * static_cast<double>(UnitBytes(train)) * train.Units() <= static_cast<double>(DataBudgetBytes() / 4);
    }

    void PrepareOrder(bool restart) {
        inner_.reset();
        carry_.clear();
        OrderUnits(restart);
        const size_t round = CountBatches();
        batches_ = round && loader_.batches_per_epoch > 0 && phase_ == BatcherPhase::Train
            ? static_cast<size_t>(loader_.batches_per_epoch)
            : round;
        batches_left_ = batches_;
        if (!batches_ && phase_ == BatcherPhase::Train) std::vector<SequenceSample>().swap(first_train_);
    }

    void OrderUnits(bool restart) {
        const auto& source = Source();
        order_.clear();
        for (int unit = 0; unit < source.Units(); ++unit)
            if (UnitRows(unit) > 0) order_.push_back(unit);
        const bool shuffled = phase_ == BatcherPhase::Train && config_.shuffle;
        if (shuffled && restart) cyxwiz::portable::Shuffle(order_.begin(), order_.end(), rng_);
        window_units_ = shuffled ? ShuffleWindowParts(DataBudgetBytes(), UnitBytes(source), order_.size()) : 1;
        next_unit_ = 0;
    }

    size_t UnitRows(int unit) const {
        return Chosen() ? used_in_unit_[static_cast<size_t>(unit)] : static_cast<size_t>(Source().UnitRows(unit));
    }

    size_t CountBatches() const {
        if (DropLast()) return GetNumSamples() / BatchSize();
        size_t batches = 0;
        for (size_t first = 0; first < order_.size(); first += window_units_) {
            size_t rows = 0;
            for (size_t i = first; i < std::min(order_.size(), first + window_units_); ++i)
                rows += UnitRows(order_[i]);
            if (rows) batches += 1 + (rows - 1) / BatchSize();
        }
        return batches;
    }

    static size_t Index(BatcherPhase phase) {
        return phase == BatcherPhase::Val ? 1 : phase == BatcherPhase::Test ? 2 : 0;
    }
    const SequenceWindowSource& Source() const { return phases_[Index(phase_)]; }

    // One unit's size in memory (0: unknown)
    static uint64_t UnitBytes(const SequenceWindowSource& source) {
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
        if (next_unit_ >= order_.size()) OrderUnits(true);  // the epoch goes round the windows again
        do {
            const size_t end = std::min(order_.size(), next_unit_ + window_units_);
            for (; next_unit_ < end; ++next_unit_) {
                const int unit = order_[next_unit_];
                if (Chosen()) {
                    AppendUsed(unit, samples);
                    continue;
                }
                if (phase_ == BatcherPhase::Train && unit == 0 && !first_train_.empty()) {
                    if (samples.empty()) samples.swap(first_train_);
                    else {
                        samples.insert(samples.end(), std::make_move_iterator(first_train_.begin()),
                                       std::make_move_iterator(first_train_.end()));
                        std::vector<SequenceSample>().swap(first_train_);
                    }
                    continue;
                }
                ReadUnit(unit, samples);
            }
        } while (DropLast() && samples.size() < config_.batch_size && next_unit_ < order_.size());

        SequenceBatcherConfig unit_config = config_;
        unit_config.train_indices.clear();
        unit_config.val_indices.clear();
        unit_config.test_indices.clear();
        unit_config.drop_last = false;
        unit_config.shuffle = phase_ == BatcherPhase::Train && config_.shuffle;
        unit_config.seed = static_cast<uint32_t>(rng_());
        RowOrderSettings order;
        order.batch_size = static_cast<int>(BatchSize());
        order.seed = unit_config.seed;
        if (phase_ == BatcherPhase::Train) {
            order.loader.similar_lengths = loader_.similar_lengths;
            order.loader.views_per_row = loader_.views_per_row;
        }
        if (DropLast() && samples.size() % config_.batch_size != 0) {
            // Choose the tail after mixing so the same last rows are not always discarded.
            if (unit_config.shuffle) {
                std::mt19937 mix(unit_config.seed);
                cyxwiz::portable::Shuffle(samples.begin(), samples.end(), mix);
                // Rows of one length together: the batches are shuffled after.
                unit_config.shuffle = order.loader.similar_lengths;
            }
            const size_t full = samples.size() - samples.size() % config_.batch_size;
            if (next_unit_ < order_.size() && batches_left_ > full / config_.batch_size)
                carry_.assign(std::make_move_iterator(samples.begin() + full), std::make_move_iterator(samples.end()));
            samples.resize(full);
        }
        order.shuffle = unit_config.shuffle;
        inner_ = std::make_unique<SequenceBatcher>(std::move(samples), unit_config);
        if (order.loader != LoaderSettings{} || order.batch_size != static_cast<int>(config_.batch_size)) inner_->SetLoader(order);
    }

    void ReadUnit(int unit, std::vector<SequenceSample>& samples) const {
        const auto table = Source().ReadUnit(unit);
        if (!table) throw std::runtime_error("Token windows: could not read row group " + std::to_string(unit));
        const int column = table->schema()->GetFieldIndex(token_column_);
        std::string error;
        if (column < 0 || !AppendTokenWindowRows(table, column, context_, vocabulary_size_, config_.word_pad_id, samples,
                                                 error, Source().UnitFirstRow(unit)))
            throw std::runtime_error(error.empty() ? "Token windows: no token column '" + token_column_ + "'" : error);
    }

    // The windows of `unit` that Rows to use keeps, read once when keeps_.
    void AppendUsed(int unit, std::vector<SequenceSample>& samples) {
        auto kept = kept_.find(unit);
        if (kept == kept_.end()) {
            std::vector<SequenceSample> read;
            ReadUnit(unit, read);
            std::erase_if(read, [&](const SequenceSample& sample) { return !used_[static_cast<size_t>(sample.row)]; });
            if (!keeps_) {
                samples.insert(samples.end(), std::make_move_iterator(read.begin()), std::make_move_iterator(read.end()));
                return;
            }
            read.shrink_to_fit();
            kept = kept_.emplace(unit, std::move(read)).first;
        }
        samples.insert(samples.end(), kept->second.begin(), kept->second.end());
    }

    std::array<SequenceWindowSource, 3> phases_;
    std::string token_column_;
    int context_ = 0;
    SequenceBatcherConfig config_;
    size_t vocabulary_size_;
    std::mt19937 rng_;
    std::vector<SequenceSample> first_train_;
    std::vector<SequenceSample> carry_;
    LoaderSettings loader_;
    // Rows to use: by the row's number, how many, and how many of each unit; empty: all.
    std::vector<bool> used_;
    size_t used_count_ = 0;
    std::vector<size_t> used_in_unit_;
    bool keeps_ = false;
    std::unordered_map<int, std::vector<SequenceSample>> kept_;
    size_t batches_ = 0;
    size_t batches_left_ = 0;
    BatcherPhase phase_ = BatcherPhase::Train;
    std::vector<int> order_;
    size_t next_unit_ = 0;
    size_t window_units_ = 1;
    std::unique_ptr<SequenceBatcher> inner_;
};

}  // namespace cyxwiz
