#pragma once

#include "dataset_batcher.h"
#include "sample_transform_history.h"
#include "batch_uploads.h"
#include "split_row_order.h"
#include "token_lengths.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

struct SequenceSample {
    std::vector<int64_t> word_ids;
    std::vector<int64_t> pos_ids;
    std::vector<int64_t> tag_ids;
    // Causal LM only, optional: one entry per target (word_ids.size() - 1);
    // 0 excludes that target from the loss (prompt tokens in supervised windows).
    std::vector<uint8_t> target_mask{};
    // Preference pairs only: the rejected half of this row (the same prompt,
    // the other answer) with its own mask; empty for every other sample.
    std::vector<int64_t> rejected_word_ids{};
    std::vector<uint8_t> rejected_target_mask{};
    // The row of the table this sequence was read from (Batch::row_ids);
    // -1: none given, the batch names the sample's place in the batcher's list.
    int64_t row = -1;
};

struct SequenceBatcherConfig {
    size_t batch_size = 32;
    size_t max_sequence_length = 0;  // 0 = infer from samples
    bool shuffle = false;
    bool drop_last = false;
    bool create_causal_lm_targets = false;
    // The model's first layer fuses word and POS embeddings (sequence feature
    // fusion): Batch::data holds both ids side by side, [batch, seq, 2].
    bool pack_pos_ids = false;
    // Each batch as long as its longest row (at most the length above), not
    // every batch at the full length: off where a layer reads the padding
    // (SequenceBatchesPadToLongest in training_batcher_setup.h decides).
    bool pad_to_longest_row = false;
    // With pad_to_longest_row, a batch's length rounded up to a multiple of
    // this (at most the full length): few distinct shapes, so the device's
    // buffer cache holds a few sizes, not one per length (on an Iris Pro,
    // hundreds of sizes filled its memory and stalled the driver).
    size_t pad_step_multiple = 1;
    // ...only when the full length is past this (a short one has few lengths).
    size_t pad_step_above = 0;
    int64_t word_pad_id = 0;
    int64_t pos_pad_id = 0;
    int64_t tag_ignore_index = -100;
    int64_t target_ignore_index = -100;
    uint32_t seed = 42;
    std::vector<size_t> train_indices;
    std::vector<size_t> val_indices;
    std::vector<size_t> test_indices;
};

// Word ids [rows, length] and POS ids of the same shape, both row-major,
// side by side: [rows, length, 2] row-major (word, POS per position), the
// input of a graph whose first layer fuses their embeddings.
inline std::vector<int64_t> PackWordPosIds(const std::vector<int64_t>& words, const std::vector<int64_t>& pos) {
    std::vector<int64_t> packed(words.size() * 2);
    for (size_t i = 0; i < words.size(); ++i) {
        packed[i * 2] = words[i];
        packed[i * 2 + 1] = pos[i];
    }
    return packed;
}

// Token sequences as batches (Batch::data the ids, Batch::labels the tags
// or the next tokens, Batch::lengths each row's real tokens), padded at the
// end to one length: the batcher's, or with pad_to_longest_row the batch's
// longest row (RowSteps).
class SequenceBatcher : public IBatcher {
public:
    SequenceBatcher(std::vector<SequenceSample> samples,
                    SequenceBatcherConfig config)
        : samples_(std::move(samples)),
          config_(config),
          split_mode_(!config_.train_indices.empty() ||
                      !config_.val_indices.empty() ||
                      !config_.test_indices.empty()),
          order_("SequenceBatcher", OrderBatchSize(std::max<size_t>(1, config_.batch_size)), config_.shuffle,
                 config_.seed) {
        if (config_.create_causal_lm_targets) {
            // A response mask covers shifted targets, one fewer than the input ids.
            // Validate both sides before any batch can index a shortened mask.
            const auto check_mask = [](const auto& ids, const auto& mask) {
                if (!mask.empty() && mask.size() + 1 != ids.size())
                    throw std::invalid_argument("causal sequence target mask must have one entry per shifted token");
            };
            for (const auto& sample : samples_) {
                check_mask(sample.word_ids, sample.target_mask);
                check_mask(sample.rejected_word_ids, sample.rejected_target_mask);
            }
        }
        sequence_length_ = ResolveSequenceLength();
        if (config_.pad_to_longest_row) {
            row_steps_.reserve(samples_.size());
            for (const auto& sample : samples_) row_steps_.push_back(RowSteps(sample));
        }
        const size_t empty = static_cast<size_t>(std::count_if(
            samples_.begin(), samples_.end(), [&](const SequenceSample& sample) { return RealTokens(sample.word_ids) == 0; }));
        if (empty > 0 && sequence_length_ > 0)
            spdlog::warn("SequenceBatcher: {} of {} sequences hold no tokens: each reads as one token (its first pad)",
                         empty, samples_.size());

        SampleSplitParts parts;
        if (split_mode_) {
            // In the order of the set: the parts of a split by group come group by group.
            parts = {std::move(config_.train_indices), std::move(config_.val_indices), std::move(config_.test_indices)};
            for (auto* part : {&parts.train, &parts.val, &parts.test}) std::sort(part->begin(), part->end());
        } else {
            parts.train.resize(samples_.size());
            std::iota(parts.train.begin(), parts.train.end(), size_t{0});
            parts.val = parts.train;
        }
        order_.SetParts(std::move(parts));
        order_.SetDropLast(config_.drop_last);
        order_.Reset();
    }
    // The order reads the parts in place.
    SequenceBatcher(const SequenceBatcher&) = delete;
    SequenceBatcher& operator=(const SequenceBatcher&) = delete;

    // Everything the Data Loader says, in place of the batch size, shuffle,
    // seed and drop last of the constructor. A sequence's length is the tokens
    // it takes in a padded batch; it has no one class. `weights`: the Weight
    // column's value of each sequence, or none.
    void SetLoader(const RowOrderSettings& settings, std::vector<float> weights = {}) {
        weights_ = std::move(weights);
        lengths_.clear();
        if (settings.ReadsLengths()) {
            lengths_.resize(samples_.size(), static_cast<float>(sequence_length_));
            for (size_t i = 0; i < row_steps_.size(); ++i) lengths_[i] = static_cast<float>(Padded(row_steps_[i]));
        }
        last_rows_ = {};
        order_.SetLoader(settings, {{}, lengths_, weights_});
        begun_ = true;
    }

    Batch GetNextBatch() override {
        if (IsEpochComplete() || sequence_length_ == 0) {
            return {};
        }

        const std::span<const uint32_t> rows = order_.BatchRows();
        const size_t actual_size = rows.size();
        const size_t steps = BatchSteps(rows);
        std::vector<int64_t> word_data(
            actual_size * steps, config_.word_pad_id);
        std::vector<int64_t> pos_data(
            config_.pack_pos_ids ? actual_size * steps : 0, config_.pos_pad_id);
        std::vector<int64_t> tag_data(
            actual_size * steps, config_.tag_ignore_index);
        std::vector<int64_t> target_data(
            config_.create_causal_lm_targets ? actual_size * steps : 0, config_.target_ignore_index);

        bool has_pos = false;
        bool has_tags = false;
        size_t paired_rows = 0;
        std::vector<int64_t> rejected_word_data, rejected_target_data;
        std::vector<int32_t> rejected_lengths;
        std::vector<int64_t> row_ids(actual_size);
        std::vector<int32_t> lengths(actual_size);
        for (size_t row = 0; row < actual_size; ++row) {
            const size_t index = rows[row];
            const auto& sample = samples_[index];
            row_ids[row] = sample.row >= 0 ? sample.row : static_cast<int64_t>(index);
            lengths[row] = ClampedTokenLength(RealTokens(sample.word_ids), sequence_length_);
            if (config_.create_causal_lm_targets) {
                CopyCausalLmSequence(sample.word_ids, sample.target_mask, word_data, target_data, row, steps);
                if (!sample.rejected_word_ids.empty()) {
                    if (paired_rows == 0) {
                        rejected_word_data.assign(actual_size * steps, config_.word_pad_id);
                        rejected_target_data.assign(actual_size * steps, config_.target_ignore_index);
                        rejected_lengths.assign(actual_size, 1);
                    }
                    ++paired_rows;
                    CopyCausalLmSequence(sample.rejected_word_ids, sample.rejected_target_mask,
                                         rejected_word_data, rejected_target_data, row, steps);
                    rejected_lengths[row] = ClampedTokenLength(RealTokens(sample.rejected_word_ids), sequence_length_);
                }
            } else {
                CopySequence(sample.word_ids, word_data, row, steps);
            }
            if (config_.pack_pos_ids && !sample.pos_ids.empty()) {
                has_pos = true;
                CopyRealTokenPos(sample, word_data, pos_data, row, steps);
            }
            if (!sample.tag_ids.empty()) {
                has_tags = true;
                CopySequence(sample.tag_ids, tag_data, row, steps);
            }
        }
        if (config_.pack_pos_ids && !has_pos) {
            throw std::runtime_error("sequence feature fusion requires POS ids: the batch's sentences have no POS tags");
        }

        Batch batch;
        const std::vector<size_t> shape = {actual_size, steps};
        if (config_.pack_pos_ids) {
            const std::vector<int64_t> packed = PackWordPosIds(word_data, pos_data);
            batch.data = StepsTensor("word and POS ids", {actual_size, steps, 2}, packed.data(), DataType::Int64);
        } else {
            batch.data = StepsTensor("word ids", shape, word_data.data(), DataType::Int64);
        }
        if (config_.create_causal_lm_targets) {
            batch.labels = StepsTensor("target ids", shape, target_data.data(), DataType::Int64);
        } else if (has_tags) {
            batch.labels = StepsTensor("tag ids", shape, tag_data.data(), DataType::Int64);
        }
        batch.lengths = HostBatchTensor("SequenceBatcher", "lengths", {actual_size}, lengths.data(), DataType::Int32);
        if (paired_rows > 0) {
            if (paired_rows != actual_size)
                throw std::runtime_error("SequenceBatcher: a batch mixes preference pairs with unpaired windows");
            batch.paired_data = StepsTensor("rejected word ids", shape, rejected_word_data.data(), DataType::Int64);
            batch.paired_labels = StepsTensor("rejected target ids", shape, rejected_target_data.data(), DataType::Int64);
            batch.paired_lengths = HostBatchTensor("SequenceBatcher", "rejected lengths", {actual_size},
                                                   rejected_lengths.data(), DataType::Int32);
        }
        batch.size = actual_size;
        batch.row_ids = std::move(row_ids);
        if (TakeTrace(actual_size)) try {
            auto trace=std::make_shared<backward_history::BatchReceipt>();
            trace->rows=batch.row_ids;
            trace->origin={backward_history::ReaderKind::Sequence,order_.Place()};
            trace->Add("Sequence assembly","Prepared sequence",std::to_string(steps)+" steps",[&](size_t i) {
                const auto real=RealTokens(samples_.at(rows[i]).word_ids);
                return std::to_string(real)+" prepared tokens   Runtime length "+std::to_string(lengths.at(i));
            });
            batch.trace=std::move(trace);
        } catch (...) {}
        last_rows_ = rows;
        order_.Advance();
        batch.last = order_.Complete();
        return batch;
    }

    void SkipBatches(size_t batches) override { order_.Skip(batches); }

    bool BeginEpoch(uint64_t seed) override {
        order_.SetEpochSeed(seed);
        Reset();
        return true;
    }

    void Reset() override {
        last_rows_ = {};
        order_.Reset();
        begun_ = true;
    }

    bool IsEpochComplete() const override { return !sequence_length_ || !begun_ || order_.Complete(); }
    size_t GetNumBatches() const override { return sequence_length_ ? order_.Batches(order_.Phase()) : 0; }
    size_t GetNumSamples() const override { return order_.RowsRead(order_.Phase()); }

    // The samples of the last Train batch, when every epoch reads the same
    // ones in the same order (a caller may keep what it worked out for them).
    // Row IDs are user data and may repeat. Holds until the next batch or reset.
    std::span<const uint32_t> FixedTrainingPositions(size_t rows) const {
        const RowOrderSettings& loader = order_.Loader();
        if (loader.shuffle || loader.Balances() || !loader.loader.weight_column.empty() || loader.loader.rows_per_class > 0 ||
            !config_.create_causal_lm_targets || order_.Phase() != BatcherPhase::Train || last_rows_.size() != rows)
            return {};
        return last_rows_;
    }

    // The length every batch is padded to: the batcher's (the context).
    size_t SequenceLength() const { return sequence_length_; }
    bool PadsToLongestRow() const { return config_.pad_to_longest_row; }

    // The mean of the Train batches' lengths over the first epoch (the full
    // length without pad_to_longest_row).
    double MeanBatchSteps() const {
        const auto& train = order_.Part(BatcherPhase::Train);
        RowOrder epoch(order_.Loader());
        epoch.SetRows(train, {{}, lengths_, weights_});
        epoch.BeginEpoch();
        const size_t batches = sequence_length_ ? epoch.Batches() : 0;
        size_t total = 0;
        for (size_t b = 0; b < batches; ++b) total += BatchSteps(epoch.Batch(b));
        return batches == 0 ? 0.0 : static_cast<double>(total) / static_cast<double>(batches);
    }

    // The builder formed the targets from the run's label policy
    // (SequenceLabelPolicy: the padded targets hold its ignore_index), and
    // token ids are never flattened or normalised.
    void SetRoleTransform(const RoleTransform& /*transform*/) override {}
    void SetFlatten(bool /*flatten*/) override {}

    // The rows and the batches counted are another phase's at once; its pass
    // begins with Reset or BeginEpoch, and until then there is nothing to read.
    void SetPhase(BatcherPhase phase) override {
        if (phase == order_.Phase()) return;
        last_rows_ = {};
        order_.SetPhase(phase);
        if (phase != BatcherPhase::Train) order_.Reset();  // counts them; Train's would draw a shuffle
        begun_ = false;
    }

    bool HasPhase(BatcherPhase phase) const override {
        if (!split_mode_) {
            return phase != BatcherPhase::Test;
        }
        return !order_.Part(phase).empty();
    }

private:
    size_t ResolveSequenceLength() const {
        if (config_.max_sequence_length > 0) {
            return config_.max_sequence_length;
        }
        size_t max_length = 0;
        for (const auto& sample : samples_) {
            max_length = std::max({max_length, sample.word_ids.size(), sample.rejected_word_ids.size()});
        }
        return max_length;
    }

    // A [rows, steps, ...] batch tensor, its upload recorded; with
    // pad_to_longest_row by its bytes only (its steps change per batch), so
    // the run's upload groups stay one per part.
    Tensor StepsTensor(const char* part, const std::vector<size_t>& shape, const void* data,
                       DataType dtype) const {
        if (!config_.pad_to_longest_row) return HostBatchTensor("SequenceBatcher", part, shape, data, dtype);
        size_t elements = 1;
        for (size_t d : shape) elements *= d;
        RecordVariableBatchUpload("SequenceBatcher", part, BatchUploadReason::Batch, elements, dtype);
        return Tensor(shape, data, dtype);
    }

    // The steps a sample's row needs: every position the full-length row
    // would hold a real id, tag or target at. A causal LM window's real
    // tokens (the last one's target is a pad or the id just past the row,
    // read from the source), the longer of a pair's two windows; a tagged
    // sentence's words and tags. At least 1, at most the full length.
    size_t RowSteps(const SequenceSample& sample) const {
        size_t steps = RealTokens(sample.word_ids);
        if (config_.create_causal_lm_targets) {
            steps = std::max(steps, RealTokens(sample.rejected_word_ids));
        } else {
            steps = std::max(steps, std::min(sequence_length_, sample.tag_ids.size()));
        }
        return std::max<size_t>(1, std::min(steps, sequence_length_));
    }

    size_t Padded(size_t steps) const {
        return PaddedBatchSteps(steps, sequence_length_, config_.pad_step_multiple, config_.pad_step_above);
    }
    // The length of the batch of `rows`.
    size_t BatchSteps(std::span<const uint32_t> rows) const {
        if (!config_.pad_to_longest_row) return sequence_length_;
        size_t steps = 1;
        for (const uint32_t row : rows) steps = std::max(steps, row_steps_[row]);
        return Padded(steps);
    }

    // A sample's real tokens in its row (TOFIX242 2.5d): a tagged sentence's
    // words, a causal LM window's tokens up to its last that is not the pad
    // id; at most the row's length.
    size_t RealTokens(const std::vector<int64_t>& word_ids) const {
        size_t tokens = std::min(sequence_length_, word_ids.size());
        if (config_.create_causal_lm_targets)
            while (tokens > 0 && word_ids[tokens - 1] == config_.word_pad_id) --tokens;
        return tokens;
    }

    // Each copy writes row `row` of rows `steps` long.
    void CopySequence(const std::vector<int64_t>& source,
                      std::vector<int64_t>& dest,
                      size_t row, size_t steps) const {
        const size_t count = std::min(steps, source.size());
        for (size_t col = 0; col < count; ++col) {
            dest[row * steps + col] = source[col];
        }
    }

    // A sentence's POS ids at its real tokens; the rest keep the POS pad id:
    // the first min(length, words) positions of a tagged sentence, the
    // positions whose word is not the pad id in a causal LM window.
    void CopyRealTokenPos(const SequenceSample& sample, const std::vector<int64_t>& word_dest,
                          std::vector<int64_t>& pos_dest, size_t row, size_t steps) const {
        const size_t count = std::min({steps, sample.word_ids.size(), sample.pos_ids.size()});
        for (size_t col = 0; col < count; ++col) {
            const size_t offset = row * steps + col;
            if (!config_.create_causal_lm_targets || word_dest[offset] != config_.word_pad_id)
                pos_dest[offset] = sample.pos_ids[col];
        }
    }

    void CopyCausalLmSequence(const std::vector<int64_t>& source,
                              const std::vector<uint8_t>& target_mask,
                              std::vector<int64_t>& word_dest,
                              std::vector<int64_t>& target_dest,
                              size_t row, size_t steps) const {
        const size_t count = std::min(steps, source.size());
        for (size_t col = 0; col < count; ++col) {
            const size_t offset = row * steps + col;
            const int64_t input_id = source[col];
            word_dest[offset] = input_id;

            const size_t target_col = col + 1;
            if (input_id != config_.word_pad_id &&
                target_col < source.size() &&
                source[target_col] != config_.word_pad_id &&
                (target_mask.empty() || target_mask[col] != 0)) {
                target_dest[offset] = source[target_col];
            }
        }
    }

    std::vector<SequenceSample> samples_;
    SequenceBatcherConfig config_;
    size_t sequence_length_ = 0;
    std::vector<size_t> row_steps_;  // RowSteps per sample, with pad_to_longest_row
    bool split_mode_ = false;
    std::vector<float> lengths_, weights_;  // by sample, when the order reads them
    SplitRowOrder order_;
    bool begun_ = true;  // a pass over the phase
    std::span<const uint32_t> last_rows_;  // of the last batch, in the order's own storage
};

} // namespace cyxwiz
