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

#include "concordance_collector.h"
#include "dataset_batcher.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "input_as_answer.h"
#include "metric_accumulator.h"
#include "optimizer_step.h"
#include "pair_recall_collector.h"
#include "run_measure.h"
#include "sequence_tag_metrics.h"
#include "sound_gain.h"

#include <cyxwiz/loss.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <functional>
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
    // The batch's pictures as the model runs on them, when its answer is
    // compared with them too (TOFIX222): laid out once, for the forward and the
    // loss. Null: the forward lays them out.
    const Tensor* pictures = nullptr;
    // A graph with several losses (TOFIX251 251.15): the targets of the
    // losses after the first, in the losses' order, each with its lengths when
    // padded. The first loss's are `targets` and `target_lengths` above.
    struct LossTarget {
        const Tensor* targets = nullptr;
        std::shared_ptr<const SequenceLengths> lengths;
    };
    std::vector<LossTarget> more_targets;

    bool Rows() const { return kind == StepKind::Rows; }
    // The step as loss `loss` reads it: its targets and lengths in `targets`
    // and `target_lengths` (loss 0: the step as it is).
    TrainingStepInput ForLoss(size_t loss) const;
};

// One pass's batches.
class TrainingPassBatches {
public:
    explicit TrainingPassBatches(IBatcher& batcher) : batcher_(&batcher) {}
    // A row pass of the run `config`: a source with named parts (TOFIX251
    // 251.13) takes its targets from the part bound to the loss's targets
    // (CompiledLoss::target_part, RunLosses), an integer part cast to Float32 on
    // the device for a regression loss, then log(1 + target) when the loss's
    // `targets` is log1p (251.14); every other run from Batch::labels. Each
    // loss of a graph with several (251.15) gets its own, in the losses' order.
    // A target made inside the model (CompiledLoss::target_made_by, 251.16a)
    // is read after the forward: ReadMadeTargets. A loss on the rows the model
    // reads (kDataPart, TOFIX222) gets the batch's own data, as the model gives
    // it back (AnswerShape).
    TrainingPassBatches(IBatcher& batcher, const TrainingConfiguration& config);
    // A token tagging or causal LM pass: the run's label policy gives the
    // step kind and its ignore_index, the id its padded targets hold; the
    // loss weight and the metrics skip it.
    TrainingPassBatches(IBatcher& batcher, const LabelPolicy& tokens);

    bool Sequences() const { return kind_ != StepKind::Rows; }
    size_t NumBatches() const { return batcher_->GetNumBatches(); }
    const IBatcher* Batcher() const { return batcher_; }
    void TracePrefix(size_t rows);
    bool Complete() const { return batcher_->IsEpochComplete(); }
    void Reset() { batcher_->Reset(); }
    // A run resumed inside an epoch skips the batches its checkpoint trained
    // (every kind of data, TOFIX242 2.6e).
    bool Skip(size_t batches, const std::function<bool()>& stopped = {}) {
        if (!stopped) {
            batcher_->SkipBatches(batches);
            return true;
        }
        // Some sources must actually read every skipped batch to replay
        // their random draws. Let Stop interrupt that work between reads.
        for (size_t i = 0; i < batches; ++i) {
            if (stopped()) return false;
            if (batcher_->IsEpochComplete())
                throw std::runtime_error("Training data ended before the saved batch position");
            batcher_->SkipBatches(1);
        }
        return !stopped();
    }
    // The next batch into step; false at the pass's end. A loss whose target
    // the model makes has its lengths (the text's: one per character) and
    // no targets until ReadMadeTargets.
    bool Next(TrainingStepInput& step);
    // After the step's forward (TOFIX251 251.16a, design tofix251_s16 section
    // 16): each target made inside the model, a Monotonic Alignment's
    // Durations (IExecutableModel::OutputOf), into `step` as its loss reads
    // it: cast to Float32 on the device, then log(1 + target) when the loss
    // asks, as a batch part's. Nothing for a pass without one. Training,
    // validation and Run Test call it between the forward and the losses.
    void ReadMadeTargets(const IExecutableModel& model, TrainingStepInput& step);

    // Debug and snapshot evaluation of the primary loss. The returned step
    // borrows the selected source batch and any converted targets in storage.
    static TrainingStepInput SampleStep(const Batch& batch, const TrainingConfiguration& config, Tensor& storage);
    // Resolve a primary target produced by the forward pass, using the same
    // device conversion as training. Source targets are already bound.
    static void ResolveSampleTarget(const IExecutableModel& model, const TrainingConfiguration& config,
                                    TrainingStepInput& step, Tensor& storage);

private:
    // How one loss reads its targets. A source with named parts: the target
    // part's name (empty: none is bound), whether the loss is a regression,
    // and the cast targets; else the batch's labels.
    struct TargetRead {
        std::optional<std::string> part;
        bool float_targets = false;
        bool log1p_targets = false;
        bool items = false;  // only which rows hold the same thing (a Matching Pairs Loss)
        AnswerShape data = AnswerShape::None;  // the rows the model reads
        bool whole = false;                    // rows of one size: their lengths say nothing
        Tensor cast;
        // A target made inside the model (251.16a): the node and pin it
        // leaves, and its value from the step's forward.
        CompiledLoss::MadeTarget made;
        Tensor made_value;
    };
    // `read`'s targets of the current batch, and their lengths when padded;
    // null for a made target (ReadMadeTargets reads it after the forward).
    const Tensor* ReadTargets(const Batch& batch, TargetRead& read,
                              std::shared_ptr<const SequenceLengths>& lengths) const;
    // Lays out the batch's pictures when a loss compares them with the model's.
    void LayOutPictures(const Batch& batch, TrainingStepInput& step);
    // `values` as `read`'s loss reads them: as they are, or cast into
    // `read.cast` (Float32 for a regression loss, then log(1 + target)).
    static const Tensor* AsLossReads(const Tensor& values, TargetRead& read);
    explicit TrainingPassBatches(const TrainingConfiguration& config);

    IBatcher* batcher_ = nullptr;
    StepKind kind_ = StepKind::Rows;
    int64_t ignore_index_ = -100;
    Batch batch_;
    std::vector<TargetRead> reads_ = std::vector<TargetRead>(1);  // one per loss, in the losses' order
    std::vector<size_t> picture_shape_;  // [H, W, C] when a loss compares pictures with the model's; else empty
    Tensor pictures_;                    // the current batch's, [H, W, C, N]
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
    // The metric already counted this exact denominator on the host.
    bool known_on_host = false;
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
// The numbers a row batch's rows are compared by (TOFIX251 251.21e): the output
// of the layer the graph's side nodes read (TrainingConfiguration::
// embedding_node_id), the model run no further than it; -1: the model's output.
// A padded batch's lengths reach the layers that read them, as in a step.
Tensor ForwardEmbeddings(IExecutableModel& model, const TrainingConfiguration& config, const Batch& batch);
// How far each row is from its answer, [rows], for a loss whose answer is a row
// of numbers or a picture (AnswersWithRows): the root of the row's mean squared
// difference. `given`: the prediction in the targets' units (InTargetUnits).
Tensor RowErrors(const TrainingStepInput& step, const Tensor& given);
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
// StepLossForward, times `weight` (the loss's weight in the total; no
// multiply at 1).
void BackwardStep(IExecutableModel& model, Loss& loss, const Tensor& predictions, const TrainingStepInput& step,
                  float weight = 1.0f);
// The loss's gradient for its prediction, times `weight` (no multiply at
// 1), in the prediction's shape.
Tensor StepLossGradient(Loss& loss, const Tensor& predictions, const TrainingStepInput& step, float weight);
// The penalty and the clip a run's optimizer step applies.
OptimizerStepSettings OptimizerStepSettingsFor(const TrainingConfiguration& config);

// One pass's loss and metrics: summed on the device for every kind (TOFIX242
// 2.2a); a token-tagging pass's entity metrics counted on the host each batch
// (they need the predicted spans: the copy budget's named exception).
class PassMetrics {
public:
    PassMetrics(const TrainingConfiguration& config, const std::vector<std::string>& tag_labels, bool sequences);

    bool Regression() const { return regression_; }
    // A time-to-event pass (TOFIX269 269.1): no counts or MAE; its rows are
    // kept for the C-index (`concordance`), scored after the pass.
    bool TimeToEvent() const { return time_to_event_; }
    // The targets are clean clips (TOFIX251 251.21d): the loss's sums alone;
    // the pass's SI-SDR gain is ObjectivePass's.
    bool Sound() const { return sound_; }
    // Two rows per sample from a Paired Embeddings (TOFIX222): the loss's sums
    // alone, as [N, 2, K] holds no class scores and no values; the pass's mean
    // recall is ObjectivePass's.
    bool Pairs() const { return pairs_; }
    bool Sequences() const { return sequences_; }
    bool UsesIgnoreIndex(int index) const { return ignore_index_ == index; }
    // Token tagging: its accuracy is known on the host after every batch.
    bool Tagging() const { return sequences_ && !language_model_; }

    void AddLoss(const Tensor& loss, const LossAggregationWeightValue& weight) {
        sums.AddLoss(loss, weight.device, weight.host);
    }
    // counts: whether a language model's next-token counts are taken (a
    // training pass takes them on report batches: the argmax over the
    // vocabulary is ~10% of a step, owner decision 2026-09-26).
    std::optional<size_t> Add(const TrainingStepInput& step, const Tensor& predictions, bool counts);
    void Restore(const MetricAccumulator::Totals& saved, const SequenceTagMetrics& saved_tags);
    void Read(std::string_view sums_operation, std::string_view counts_operation);

    float Loss(Reduction reduction) const { return static_cast<float>(totals.Loss(reduction)); }
    // kNoAccuracy (run_measure.h) for a pass scored by another measure.
    float Accuracy();
    float EntityF1();
    float Mae() const { return static_cast<float>(totals.Mae()); }
    float Rmse() const { return static_cast<float>(totals.Rmse()); }
    uint64_t Correct() const { return sequences_ ? tags.correct_tokens : totals.correct; }
    uint64_t Total() const { return sequences_ ? tags.total_tokens : totals.total; }

    MetricAccumulator sums;
    MetricAccumulator::Totals totals;
    SequenceTagMetrics tags;
    ConcordanceCollector concordance;

private:
    const TrainingConfiguration& config_;
    const std::vector<std::string>& tag_labels_;
    bool sequences_ = false;
    bool regression_ = false;
    bool time_to_event_ = false;
    bool sound_ = false;
    bool pairs_ = false;
    bool language_model_ = false;
    std::optional<int> ignore_index_;
};

// A time-to-event pass's C-index (TOFIX269 269.1): its rows read once and
// checked (TimeToEventRowsProblem, `where` naming them), their times read
// again in float64 and the strata column of the run's Cox Loss read by row
// from `batcher`. Throws std::runtime_error naming the bad values. Whether
// the Train part holds an event is checked once, before the first batch
// (TimeToEventPartProblem).
PassConcordance ReadPassConcordance(const PassMetrics& metrics, const TrainingConfiguration& config,
                                    const IBatcher* batcher, std::string_view operation, const std::string& where);
// The C-index as the run's measure (CIndexMeasure): its text with each
// stratum, and the pass's counts as figures.
RunMeasureValue MeasureValueOf(const PassConcordance& concordance);

// The run's objective (TOFIX251 251.15, design section 16): every loss of
// the graph with its weight, built once from RunLosses(config). The graph
// trains on the sum of each loss times its weight: each loss's gradient
// times its weight (the multiply skipped at 1), one backward, one optimizer
// step. Each loss keeps its own reduction. One loss of weight 1 is the step
// as it was, bit for bit. Training, its evaluation and Run Test go through
// it.
class RunObjective {
public:
    // `first`: the run's built loss (the caller's), the first loss's. The
    // others are built here from the run as each sees it (ViewOf).
    RunObjective(const TrainingConfiguration& config, Loss& first, const LabelPolicy* labels);
    RunObjective(const RunObjective&) = delete;
    RunObjective& operator=(const RunObjective&) = delete;

    size_t Count() const { return compiled_.size(); }
    Loss& LossAt(size_t i) const { return *losses_[i]; }
    const CompiledLoss& At(size_t i) const { return compiled_[i]; }
    // The run as loss `i` sees it: its type, parameters, width and kind of
    // target (the run's own for the first), for its loss and its metrics.
    const TrainingConfiguration& ViewOf(size_t i) const { return i == 0 ? config_ : *views_[i]; }
    // The step's predictions: the forward's output for the first loss, the
    // model's other heads after it (IExecutableModel::Prediction).
    std::vector<Tensor> Predictions(IExecutableModel& model, Tensor first) const;
    // Each loss's gradient times its weight through the model, one backward
    // (BackwardStep for one loss).
    void Backward(IExecutableModel& model, const std::vector<Tensor>& predictions, const TrainingStepInput& step) const;

private:
    const TrainingConfiguration& config_;
    std::vector<CompiledLoss> compiled_;
    std::vector<std::unique_ptr<TrainingConfiguration>> views_;  // [0] empty: the run's own
    std::vector<std::unique_ptr<Loss>> owned_;
    std::vector<Loss*> losses_;
};

// The run as one of its losses sees it (TOFIX251 251.15): the loss's type,
// parameters, node, width and kind of target in the single-loss fields, and
// `losses` that one loss.
TrainingConfiguration LossView(const TrainingConfiguration& config, const CompiledLoss& loss);

// One pass's sums of every loss of the objective (design section 17): a
// PassMetrics per loss. The total is computed on the host after Read.
class ObjectivePass {
public:
    ObjectivePass(const RunObjective& objective, const std::vector<std::string>& tag_labels, bool sequences);

    size_t Count() const { return parts_.size(); }
    // The first loss's sums: the run's accuracy, MAE and RMSE in their
    // single places, and its counts.
    PassMetrics& First() { return *parts_.front(); }
    PassMetrics& Part(size_t i) { return *parts_[i]; }
    const PassMetrics& Part(size_t i) const { return *parts_[i]; }
    // The SI-SDR gain of a run whose targets are clean clips (TOFIX251
    // 251.21d), from the first loss's predictions; null for any other run.
    SoundGain* Gain() const { return gain_.get(); }
    // The two sides of a run that learns matching pairs (TOFIX222); null for any
    // other run. EvaluateStep fills it: a training pass keeps none, as its rows
    // come from other weights at each step.
    PairRecallCollector* Pairs() const { return pairs_.get(); }
    // The step's losses on the device (StepLossForward), in the losses' order.
    std::vector<Tensor> Forward(const std::vector<Tensor>& predictions, const TrainingStepInput& step) const;
    // Forward's losses added to their sums, each with its weight in its
    // pass (StepLossWeight), and the metrics (counts: as PassMetrics::Add).
    // Nothing is read to the host. Returns the first loss's weight.
    LossAggregationWeightValue Add(const std::vector<Tensor>& batch_losses, const std::vector<Tensor>& predictions,
                                   const TrainingStepInput& step, bool counts);
    // Forward, then Add. Returns each loss tensor.
    std::vector<Tensor> AddStep(const std::vector<Tensor>& predictions, const TrainingStepInput& step, bool counts);
    void Read(std::string_view sums_operation, std::string_view counts_operation);
    // Loss `i` of the pass (its own reduction), and the total: the sum of
    // each loss times its weight (one loss of weight 1: its loss as it is).
    float Loss(size_t i) const;
    float Total() const;
    // After Read: "<the loss> became NaN" (or "infinite") for the first
    // loss whose sums are not finite, `one_loss` naming it when the run has
    // one ("the training loss"), its label when several ("the 'L1 Loss' loss");
    // empty when every sum is finite.
    std::string NonFiniteWords(std::string_view one_loss) const;
    // A batch's total on the device from AddStep's tensors, made only when
    // something reads a batch's loss (the range test, a plugin hook).
    Tensor BatchTotal(const std::vector<Tensor>& batch_losses) const;

private:
    const RunObjective& objective_;
    std::vector<std::unique_ptr<PassMetrics>> parts_;
    std::unique_ptr<SoundGain> gain_;
    std::unique_ptr<PairRecallCollector> pairs_;
};

// The pass's value of the run's own measure (RunMeasureOf), read once at its
// end; nullopt when the run has none, or the pass has no value of it (a
// training pass, RunMeasure::has_train_value). `batcher` and `where` (its rows,
// in words) as ReadPassConcordance takes them; the mean recall asks `batcher`
// which rows are the same item. Training, validation and the held-out test read
// theirs here.
std::optional<RunMeasureValue> ReadPassMeasure(const ObjectivePass& pass, const TrainingConfiguration& config,
                                               const IBatcher* batcher, std::string_view operation,
                                               const std::string& where);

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
// The same for every loss of the objective: each loss's sums in `pass`, the
// targets the model makes read into `step` after the forward
// (batches.ReadMadeTargets), and what an evaluation alone keeps
// (ObjectivePass::Pairs). Returns every head's output, or the first one's.
std::vector<Tensor> EvaluateHeads(IExecutableModel& model, const TrainingConfiguration& config,
                                  TrainingPassBatches& batches, TrainingStepInput& step, ObjectivePass& pass);
Tensor EvaluateStep(IExecutableModel& model, const TrainingConfiguration& config, TrainingPassBatches& batches,
                    TrainingStepInput& step, ObjectivePass& pass);

}  // namespace cyxwiz
