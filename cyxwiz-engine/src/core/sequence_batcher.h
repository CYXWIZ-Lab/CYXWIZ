#pragma once

#include "dataset_batcher.h"
#include "batch_cursor.h"
#include "sample_transform_history.h"
#include "batch_uploads.h"
#include "token_lengths.h"
#include "cyxwiz/portable_random.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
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
          train_indices_(std::move(config_.train_indices)),
          val_indices_(std::move(config_.val_indices)),
          test_indices_(std::move(config_.test_indices)),
          rng_(config_.seed) {
        config_.batch_size = std::max<size_t>(1, config_.batch_size);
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

        indices_.resize(samples_.size());
        std::iota(indices_.begin(), indices_.end(), 0);

        ApplyPhaseIndices(BatcherPhase::Train);
        Reset();
    }

    Batch GetNextBatch() override {
        if (IsEpochComplete() || sequence_length_ == 0) {
            return {};
        }

        auto& active_indices = ActiveIndices();
        const size_t remaining = active_indices.size() - current_index_;
        if (config_.drop_last && current_phase_ == BatcherPhase::Train && remaining < config_.batch_size) {
            current_index_ = active_indices.size();
            return {};
        }

        const size_t actual_size = std::min(config_.batch_size, remaining);
        const size_t steps = BatchSteps(active_indices, current_index_, actual_size);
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
            const size_t index = active_indices[current_index_ + row];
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

        current_index_ += actual_size;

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
            trace->origin={backward_history::ReaderKind::Sequence,current_index_-actual_size};
            trace->Add("Sequence assembly","Prepared sequence",std::to_string(steps)+" steps",[&](size_t i) {
                const auto real=RealTokens(samples_.at(active_indices.at(current_index_-actual_size+i)).word_ids);
                return std::to_string(real)+" prepared tokens   Runtime length "+std::to_string(lengths.at(i));
            });
            batch.trace=std::move(trace);
        } catch (...) {}
        // Last when nothing is left, or only a remainder drop_last leaves out
        const size_t left = active_indices.size() - current_index_;
        batch.last = left == 0 ||
                     (config_.drop_last && current_phase_ == BatcherPhase::Train && left < config_.batch_size);
        return batch;
    }

    void SkipBatches(size_t batches) override {
        current_index_ = AdvanceBatchCursor(current_index_, ActiveIndices().size(), config_.batch_size, batches);
    }

    bool BeginEpoch(uint64_t seed) override {
        pending_epoch_seed_ = seed;
        Reset();
        return true;
    }

    void Reset() override {
        current_index_ = 0;
        auto& active_indices = ActiveIndices();
        if (pending_epoch_seed_) {
            // Shuffles permute in place, so start from the canonical order.
            std::sort(active_indices.begin(), active_indices.end());
            rng_.seed(static_cast<std::mt19937::result_type>(*pending_epoch_seed_));
            pending_epoch_seed_.reset();
        }
        if (split_mode_) {
            if (current_phase_ == BatcherPhase::Train && config_.shuffle) {
                cyxwiz::portable::Shuffle(active_indices.begin(), active_indices.end(), rng_);
            }
            return;
        }

        if (config_.shuffle) {
            cyxwiz::portable::Shuffle(active_indices.begin(), active_indices.end(), rng_);
        }
    }

    bool IsEpochComplete() const override {
        const size_t rows = ActiveIndices().size();
        return !sequence_length_ || current_index_ >= rows ||
               (config_.drop_last && current_phase_ == BatcherPhase::Train && rows - current_index_ < config_.batch_size);
    }

    size_t GetNumBatches() const override {
        const auto& active_indices = ActiveIndices();
        if (active_indices.empty() || sequence_length_ == 0) {
            return 0;
        }
        return CountBatches(active_indices.size(), config_.batch_size,
                            config_.drop_last && current_phase_ == BatcherPhase::Train);
    }

    size_t GetNumSamples() const override { return ActiveIndices().size(); }

    // The immutable sample positions consumed by the synchronous training pass.
    // Row IDs are user data and may repeat. This view expires at the next reset.
    std::span<const size_t> FixedTrainingPositions(size_t rows) const {
        if (config_.shuffle || !config_.create_causal_lm_targets || current_phase_ != BatcherPhase::Train ||
            rows == 0 || current_index_ < rows || current_index_ > ActiveIndices().size()) return {};
        return std::span<const size_t>(ActiveIndices()).subspan(current_index_ - rows, rows);
    }

    // The length every batch is padded to: the batcher's (the context).
    size_t SequenceLength() const { return sequence_length_; }
    bool PadsToLongestRow() const { return config_.pad_to_longest_row; }

    // The mean of the batches' lengths over one pass of the active phase in
    // its current order (the full length without pad_to_longest_row).
    double MeanBatchSteps() const {
        const auto& active_indices = ActiveIndices();
        if (sequence_length_ == 0 || active_indices.empty()) return 0.0;
        size_t total = 0, batches = 0;
        for (size_t first = 0; first < active_indices.size(); first += config_.batch_size) {
            const size_t rows = std::min(config_.batch_size, active_indices.size() - first);
            if (config_.drop_last && current_phase_ == BatcherPhase::Train && rows < config_.batch_size) break;
            total += BatchSteps(active_indices, first, rows);
            ++batches;
        }
        return batches == 0 ? 0.0 : static_cast<double>(total) / static_cast<double>(batches);
    }

    // The builder formed the targets from the run's label policy
    // (SequenceLabelPolicy: the padded targets hold its ignore_index), and
    // token ids are never flattened or normalised.
    void SetRoleTransform(const RoleTransform& /*transform*/) override {}
    void SetFlatten(bool /*flatten*/) override {}

    void SetPhase(BatcherPhase phase) override {
        if (!split_mode_) {
            current_phase_ = phase;
            return;
        }
        ApplyPhaseIndices(phase);
        // Phase selection and epoch restart are separate IBatcher contracts.
        // Callers reset after selecting the phase, avoiding duplicate Train
        // shuffles when validation returns to the shared sequence batcher.
    }

    bool HasPhase(BatcherPhase phase) const override {
        if (!split_mode_) {
            return phase != BatcherPhase::Test;
        }
        switch (phase) {
            case BatcherPhase::Train:
                return !train_indices_.empty();
            case BatcherPhase::Val:
                return !val_indices_.empty();
            case BatcherPhase::Test:
                return !test_indices_.empty();
            default:
                return false;
        }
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

    // The length of the batch of `rows` rows from `first` in `order`.
    size_t BatchSteps(const std::vector<size_t>& order, size_t first, size_t rows) const {
        if (!config_.pad_to_longest_row) return sequence_length_;
        size_t steps = 1;
        for (size_t row = 0; row < rows; ++row) steps = std::max(steps, row_steps_[order[first + row]]);
        return PaddedBatchSteps(steps, sequence_length_, config_.pad_step_multiple, config_.pad_step_above);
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

    std::vector<size_t>& ActiveIndices() {
        if (!split_mode_) {
            return indices_;
        }
        switch (current_phase_) {
            case BatcherPhase::Train:
                return train_indices_;
            case BatcherPhase::Val:
                return val_indices_;
            case BatcherPhase::Test:
                return test_indices_;
            default:
                return indices_;
        }
    }

    const std::vector<size_t>& ActiveIndices() const {
        if (!split_mode_) {
            return indices_;
        }
        switch (current_phase_) {
            case BatcherPhase::Train:
                return train_indices_;
            case BatcherPhase::Val:
                return val_indices_;
            case BatcherPhase::Test:
                return test_indices_;
            default:
                return indices_;
        }
    }

    void ApplyPhaseIndices(BatcherPhase phase) {
        if (!split_mode_) {
            return;
        }
        current_phase_ = phase;
        if (current_phase_ != BatcherPhase::Train) {
            auto& active_indices = ActiveIndices();
            if (!active_indices.empty()) {
                std::sort(active_indices.begin(), active_indices.end());
            }
        }
    }

    std::vector<SequenceSample> samples_;
    SequenceBatcherConfig config_;
    size_t sequence_length_ = 0;
    std::vector<size_t> row_steps_;  // RowSteps per sample, with pad_to_longest_row
    bool split_mode_ = false;
    std::vector<size_t> indices_;
    std::vector<size_t> train_indices_;
    std::vector<size_t> val_indices_;
    std::vector<size_t> test_indices_;
    BatcherPhase current_phase_ = BatcherPhase::Train;
    size_t current_index_ = 0;
    std::mt19937 rng_;
    std::optional<uint64_t> pending_epoch_seed_;  // BeginEpoch's seed, for its Reset
};

} // namespace cyxwiz
