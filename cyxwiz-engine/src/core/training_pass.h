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
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct LabelPolicy;

// What a step does with its batch: rows (tabular, image, audio, sparse: a
// target per row), token tagging (a tag per token) or next tokens (causal
// LM). The run's label policy says which (StepKindOf).
enum class StepKind { Rows, Tags, NextToken };

// The step kind of a token run's label policy (SequenceTags, CausalLM);
// throws for any other mode.
StepKind StepKindOf(const LabelPolicy& policy);

// One batch as the loops see it, with what the loss and the metrics need.
struct TrainingStepInput {
    const Batch* batch = nullptr;
    StepKind kind = StepKind::Rows;
    const Tensor* targets = nullptr;
    // A batch with named parts (TOFIX251 251.13): the target part's lengths
    // when it is padded, else null. One object per batch: a loss that reads
    // them (251.14) gets it for its forward and backward, and the mask is made
    // on the device once, when the loss first asks.
    std::shared_ptr<const SequenceLengths> target_lengths;
    size_t size = 0;
    bool last = false;
    int64_t ignore_index = -100;  // a token step's padded targets (the run's label policy)

    bool Rows() const { return kind == StepKind::Rows; }
};

// One pass's batches.
class TrainingPassBatches {
public:
    explicit TrainingPassBatches(IBatcher& batcher) : batcher_(&batcher) {}
    // A row pass of the run `config`: a source with named parts (TOFIX251
    // 251.13) takes its targets from the part bound to the loss's targets
    // (CompiledLoss::target_part, RunLosses), an integer part cast to Float32 on
    // the device for a regression loss, then log(1 + target) when the loss's
    // `targets` is log1p (251.14); every other run from Batch::labels.
    TrainingPassBatches(IBatcher& batcher, const TrainingConfiguration& config);
    // A token tagging or causal LM pass: the run's label policy gives the
    // step kind and its ignore_index, the id its padded targets hold; the
    // loss weight and the metrics skip it.
    TrainingPassBatches(IBatcher& batcher, const LabelPolicy& tokens);

    bool Sequences() const { return kind_ != StepKind::Rows; }
    size_t NumBatches() const { return batcher_->GetNumBatches(); }
    bool Complete() const { return batcher_->IsEpochComplete(); }
    void Reset() { batcher_->Reset(); }
    // A run resumed inside an epoch skips the batches its checkpoint trained
    // (every kind of data, TOFIX242 2.6e).
    void Skip(size_t batches) { batcher_->SkipBatches(batches); }
    // The next batch into step; false at the pass's end.
    bool Next(TrainingStepInput& step);

private:
    IBatcher* batcher_ = nullptr;
    StepKind kind_ = StepKind::Rows;
    int64_t ignore_index_ = -100;
    Batch batch_;
    // A source with named parts: the target part's name (empty: none is
    // bound), whether the loss is a regression, and the cast targets.
    std::optional<std::string> target_part_;
    bool float_targets_ = false;
    bool log1p_targets_ = false;
    Tensor cast_targets_;
};

// A step's error, named once with its batch (TOFIX251 251.13, design section
// 7): "Batch 3 of epoch 1 (text Int64 [4, 37], speaker Int64 [4], audio
// Float32 [4, 412, 40]): <the error>".
class BatchStepError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
// In a catch block: the exception in flight thrown again as a BatchStepError
// that names `where` ("Batch 3 of epoch 1") and the batch's shapes
// (BatchShapesText). One that already names its batch, or that is not a
// std::exception, goes on as it is.
[[noreturn]] void RethrowNamingBatch(const std::string& where, const Batch& batch);

// What one batch's loss weighs in its pass: the loss's mean denominator on the
// device (`device`), else `host` (a Mean loss's observations; 1 under Sum).
struct LossAggregationWeightValue {
    float host = 1.0f;
    const Tensor* device = nullptr;
};
LossAggregationWeightValue ResolveLossAggregationWeight(const Loss& loss, size_t observation_count);
// The batch's weight in the pass's mean loss: the loss's mean denominator on
// the device; without one, a row batch's rows or a token batch's valid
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
// The model's output for any step (a token batch's ids as they are).
Tensor ForwardStep(IExecutableModel& model, const TrainingConfiguration& config, const TrainingStepInput& step);
// The step's target lengths to the loss (TOFIX251 251.14), on every step: a
// loss that reads them (SequenceLengthReader: the regression losses) gets the
// step's, or null for a step without them, so no step inherits another's
// (lead's ruling on Q2). A padded target into a loss that cannot read them is
// refused (Compile refuses it first).
void GiveLossTargetLengths(Loss& loss, const TrainingStepInput& step);
// The step's loss on the device: the target lengths given, then the loss's
// forward on the step's targets, a padded [B, T] target seen as [B, T, 1]
// against a [B, T, 1] prediction (exactly one trailing axis of size 1, ruling
// Q5; the export's target.view_as(output)). Training, validation, Run Test
// and the Smoke Run take their loss through it.
Tensor StepLossForward(Loss& loss, const Tensor& predictions, const TrainingStepInput& step);
// The loss's gradient through the model (sparse rows through the first
// projection's own backward), with the target lengths and view of
// StepLossForward.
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
