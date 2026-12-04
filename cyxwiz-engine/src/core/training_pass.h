#pragma once

// One batch's step and one pass's sums, shared by everything that runs the
// model over a batcher (TOFIX242 2.2c; 2.3e): the training loop, its
// validation and held-out test, Run Test, the Smoke Run and the debug step.
// The forward, the loss with its weight, the backward and the optimizer step
// are written once here, so a number means the same wherever it is shown:
//   - a pass's loss is the batches' losses weighted by what each one's mean
//     divided by (a row batch's rows, a sequence batch's counted tokens), or
//     their sum under a Sum reduction;
//   - its accuracy, MAE and RMSE are summed on the device (MetricAccumulator)
//     and read on the caller's cadence, not per batch.

#include "dataset_batcher.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "metric_accumulator.h"
#include "optimizer_step.h"
#include "sequence_tag_metrics.h"

#include <cyxwiz/loss.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

// One batch as the loops see it: a row batch (tabular, image, audio, sparse)
// or a sequence batch (token tagging, next token), with what the loss and the
// metrics need from either.
struct TrainingStepInput {
    const Batch* rows = nullptr;
    const SequenceBatch* sequence = nullptr;
    const Tensor* targets = nullptr;
    size_t size = 0;
    bool last = false;
    bool language_model = false;  // a sequence batch with next-token targets
    int64_t ignore_index = -100;  // a sequence batch's padded targets (the run's label policy)
};

// One pass's batches from a row batcher or a sequence batcher.
class TrainingPassBatches {
public:
    explicit TrainingPassBatches(IBatcher& batcher) : rows_(&batcher) {}
    // `ignore_index`: the run's label policy's (LabelPolicy::ignore_index),
    // the id its padded targets hold; the loss weight and the metrics skip it.
    TrainingPassBatches(ISequenceBatcher& batcher, int64_t ignore_index)
        : sequences_(&batcher), ignore_index_(ignore_index) {}

    bool Sequences() const { return sequences_ != nullptr; }
    size_t NumBatches() const { return rows_ ? rows_->GetNumBatches() : sequences_->GetNumBatches(); }
    bool Complete() const { return rows_ ? rows_->IsEpochComplete() : sequences_->IsEpochComplete(); }
    void Reset() {
        if (rows_) rows_->Reset();
        else sequences_->Reset();
    }
    // A mid-epoch resume, and a checkpoint on stop, skip the batches the
    // checkpoint trained: a sequence batcher can (a row batcher's skip comes
    // with the run's resume work).
    bool CanSkip() const { return sequences_ != nullptr; }
    void Skip(size_t batches);
    // The next batch into step; false at the pass's end.
    bool Next(TrainingStepInput& step);

private:
    IBatcher* rows_ = nullptr;
    ISequenceBatcher* sequences_ = nullptr;
    int64_t ignore_index_ = -100;
    Batch row_batch_;
    SequenceBatch sequence_batch_;
};

// What one batch's loss weighs in its pass: the loss's mean denominator on the
// device (`device`), else `host` (a Mean loss's observations; 1 under Sum).
struct LossAggregationWeightValue {
    float host = 1.0f;
    const Tensor* device = nullptr;
};
LossAggregationWeightValue ResolveLossAggregationWeight(const Loss& loss, size_t observation_count);
// The batch's weight in the pass's mean loss: the loss's mean denominator on
// the device; without one, a row batch's rows or a sequence batch's valid
// target tokens.
LossAggregationWeightValue StepLossWeight(const Loss& loss, const TrainingStepInput& step);
// Target tokens that count toward the loss (not ignore_index).
size_t CountValidTargetTokens(const Tensor& targets, int64_t ignore_index);
// The class index a classification loss skips, when the loss has one
// (Cross Entropy, NLL: RunIgnoreIndex).
std::optional<int> ClassificationMetricIgnoreIndex(const TrainingConfiguration& config);

// The model's output for a row batch: sparse CSR rows through the model's
// first projection, image rows in the model's spatial layout, else the rows
// as they are. Throws when the batch carries sparse rows the model cannot read.
Tensor ForwardRows(IExecutableModel& model, const TrainingConfiguration& config, const Batch& batch);
// The model's output for any step (a sequence batch as the model reads it).
Tensor ForwardStep(IExecutableModel& model, const TrainingConfiguration& config, const TrainingStepInput& step);
// The loss's gradient through the model (sparse rows through the first
// projection's own backward).
void BackwardStep(IExecutableModel& model, Loss& loss, const Tensor& predictions, const TrainingStepInput& step);
// The penalty and the clip a run's optimizer step applies.
OptimizerStepSettings OptimizerStepSettingsFor(const TrainingConfiguration& config);

// One pass's loss and metrics: summed on the device for every kind (TOFIX242
// 2.2a); a token-tagging pass's entity metrics counted on the host each batch
// (they need the predicted spans: the copy budget's named exception).
class PassMetrics {
public:
    PassMetrics(const TrainingConfiguration& config, const std::vector<std::string>& tag_labels, bool sequences);

    bool Regression() const { return regression_; }
    bool Sequences() const { return sequences_; }
    // Token tagging: its accuracy is known on the host after every batch.
    bool Tagging() const { return sequences_ && !language_model_; }

    void AddLoss(const Tensor& loss, const LossAggregationWeightValue& weight) {
        sums.AddLoss(loss, weight.device, weight.host);
    }
    // counts: whether a language model's next-token counts are taken (a
    // training pass takes them on report batches: the argmax over the
    // vocabulary is ~10% of a step, owner decision 2026-09-26).
    void Add(const TrainingStepInput& step, const Tensor& predictions, bool counts);
    void Restore(const MetricAccumulator::Totals& saved, const SequenceTagMetrics& saved_tags);
    void Read(std::string_view sums_operation, std::string_view counts_operation);

    float Loss(Reduction reduction) const { return static_cast<float>(totals.Loss(reduction)); }
    float Accuracy();
    float EntityF1();
    float Mae() const { return static_cast<float>(totals.Mae()); }
    float Rmse() const { return static_cast<float>(totals.Rmse()); }
    uint64_t Correct() const { return sequences_ ? tags.correct_tokens : totals.correct; }
    uint64_t Total() const { return sequences_ ? tags.total_tokens : totals.total; }

    MetricAccumulator sums;
    MetricAccumulator::Totals totals;
    SequenceTagMetrics tags;

private:
    const TrainingConfiguration& config_;
    const std::vector<std::string>& tag_labels_;
    bool sequences_ = false;
    bool regression_ = false;
    bool language_model_ = false;
    std::optional<int> ignore_index_;
};

// A step's loss on the device, added to the pass's sums with its weight, and
// the batch's metrics (counts: as PassMetrics::Add). Nothing is read to the
// host. Returns the loss tensor.
Tensor AddStepLoss(Loss& loss, const Tensor& predictions, const TrainingStepInput& step, PassMetrics& metrics,
                   bool counts);

// One evaluation batch, forward only: the model's output, with its loss and
// metrics added to the pass's sums. Returns the output (a caller that keeps
// per-row results reads it).
Tensor EvaluateStep(IExecutableModel& model, Loss& loss, const TrainingConfiguration& config,
                    const TrainingStepInput& step, PassMetrics& metrics);

}  // namespace cyxwiz
