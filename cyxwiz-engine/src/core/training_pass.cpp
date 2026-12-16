#include "training_pass.h"

#include "classification_decision.h"
#include "label_policy.h"
#include "loss_node_types.h"
#include "model_builder.h"
#include "sequence_length_readers.h"
#include "spatial_batch_layout.h"
#include "spatial_sequential_head.h"
#include "training_trace_collector.h"

#include <arrayfire.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cyxwiz {

StepKind StepKindOf(const LabelPolicy& policy) {
    if (policy.mode == LabelMode::SequenceTags) return StepKind::Tags;
    if (policy.mode == LabelMode::CausalLM) return StepKind::NextToken;
    throw std::runtime_error("TrainingExecutor: token batches need a token tagging or causal LM label policy");
}

TrainingPassBatches::TrainingPassBatches(IBatcher& batcher, const LabelPolicy& tokens)
    : batcher_(&batcher), kind_(StepKindOf(tokens)), ignore_index_(tokens.ignore_index) {}

TrainingPassBatches::TrainingPassBatches(IBatcher& batcher, const TrainingConfiguration& config)
    : batcher_(&batcher) {
    if (!config.HasFields()) return;
    const CompiledFieldPin* target = config.TargetField();
    target_part_ = target ? target->name : std::string();
    float_targets_ = UsesContinuousTargetMetrics(config);
    log1p_targets_ = float_targets_ && LossTargetsLog1p(config.loss_params);
}

bool TrainingPassBatches::Next(TrainingStepInput& step) {
    step = TrainingStepInput{};
    batch_ = batcher_->GetNextBatch();
    if (!batch_.IsValid()) return false;
    if (kind_ != StepKind::Rows && batch_.labels.NumElements() == 0) {
        throw std::runtime_error("TrainingExecutor: the token batch has no targets (tags or next tokens)");
    }
    step.batch = &batch_;
    step.kind = kind_;
    if (target_part_) {
        // The part bound to the loss's targets, found by its compiled name.
        const BatchField* part = batch_.FindField(*target_part_);
        if (!part) {
            throw std::runtime_error(
                target_part_->empty()
                    ? "the batch has named parts (" + BatchShapesText(batch_) + "), and none is the loss's targets"
                    : "the batch has no '" + *target_part_ + "' part, which the loss's targets read (the batch has " +
                          BatchShapesText(batch_) + ")");
        }
        // A regression loss reads Float32: an integer part is cast on the
        // device, once per batch, and log(1 + target) taken in the same pass
        // when the loss asks for it. A classification loss takes the integer
        // ids as they are, as it takes a class label's.
        const DataType type = part->values.GetDataType();
        if (log1p_targets_ || (float_targets_ && type != DataType::Float32 && type != DataType::Float64)) {
            af::array values = af::flat(part->values.GetRowMajorFlatArray()).as(f32);
            if (log1p_targets_) values = af::log1p(values);
            cast_targets_ = Tensor::FromRowMajorFlatArray(values, part->values.Shape());
            step.targets = &cast_targets_;
        } else {
            step.targets = &part->values;
        }
        // A padded part's lengths, one object for the step's loss forward and
        // backward and its metrics (the mask made once, on the device).
        step.target_lengths = part->HasLengths() ? std::make_shared<const SequenceLengths>(
                                                       part->lengths, part->values.Shape().at(1))
                                                 : nullptr;
    } else {
        step.targets = &batch_.labels;
    }
    step.ignore_index = ignore_index_;
    step.size = batch_.size;
    step.last = batch_.last;
    return true;
}

LossAggregationWeightValue ResolveLossAggregationWeight(const Loss& loss, size_t observation_count) {
    switch (loss.GetReduction()) {
        case Reduction::Mean:
            return {static_cast<float>(observation_count), loss.GetLastMeanReductionDenominator()};
        case Reduction::Sum:
            return {1.0f, nullptr};
        case Reduction::None:
            throw std::runtime_error("TrainingExecutor requires a scalar loss reduction");
    }
    throw std::runtime_error("TrainingExecutor received an unknown loss reduction");
}

LossAggregationWeightValue StepLossWeight(const Loss& loss, const TrainingStepInput& step) {
    if (step.Rows()) return ResolveLossAggregationWeight(loss, step.size);
    LossAggregationWeightValue weight = ResolveLossAggregationWeight(loss, 0);
    if (weight.device == nullptr && loss.GetReduction() == Reduction::Mean)
        weight.host = static_cast<float>(CountValidTargetTokens(*step.targets, step.ignore_index));
    return weight;
}

// The batcher builds sequence targets on the host, so this needs no device
// round trip.
size_t CountValidTargetTokens(const Tensor& targets, int64_t ignore_index) {
    size_t valid = 0;
    const size_t count = targets.NumElements();
    if (targets.GetDataType() == DataType::Int64) {
        const int64_t* ids = targets.ReadData<int64_t>();
        for (size_t i = 0; i < count; ++i) valid += ids[i] != ignore_index ? 1 : 0;
    } else if (targets.GetDataType() == DataType::Int32) {
        const int32_t* ids = targets.ReadData<int32_t>();
        for (size_t i = 0; i < count; ++i) valid += static_cast<int64_t>(ids[i]) != ignore_index ? 1 : 0;
    } else {
        const float* ids = targets.ReadData<float>();
        for (size_t i = 0; i < count; ++i) valid += static_cast<int64_t>(ids[i]) != ignore_index ? 1 : 0;
    }
    return valid;
}

std::optional<int> ClassificationMetricIgnoreIndex(const TrainingConfiguration& config) {
    // The run's one value, read alone: resolving the whole loss here worked
    // out its class weights too, without the run's label policy.
    if (config.loss_type != gui::NodeType::CrossEntropyLoss && config.loss_type != gui::NodeType::NLLLoss)
        return std::nullopt;
    return RunIgnoreIndex(config);
}

Tensor ForwardRows(IExecutableModel& model, const TrainingConfiguration& config, const Batch& batch) {
    // A source with named parts: each part on its own pin (TOFIX251 251.13).
    if (batch.HasFields()) return model.ForwardFields(batch);
    if (!batch.HasSparseFeatures()) {
        // Batchers hand out batch-first rows, prefetch included; the layout
        // change happens here, on the thread that runs the model.
        return UsesSpatialSequentialInput(config) ? model.Forward(SpatialBatchFromRows(batch.data, config.input_shape))
                                                  : model.Forward(batch.data);
    }
    if (!model.SupportsSparseCsrInput()) {
        throw std::runtime_error("TrainingExecutor received sparse features for a model without a Linear first projection");
    }
    const auto sparse_view = batch.sparse_features->View();
    Tensor predictions = model.ForwardSparseCsr(sparse_view);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Forward", "rows=" + std::to_string(sparse_view.rows) + " features=" +
                                             std::to_string(sparse_view.columns) +
                                             " nnz=" + std::to_string(sparse_view.nnz));
    return predictions;
}

Tensor ForwardStep(IExecutableModel& model, const TrainingConfiguration& config, const TrainingStepInput& step) {
    // A padded batch's lengths to the layers that read them, for this forward
    // only (TOFIX242 2.5f): one device tensor; the masks are made on the device.
    // A batch without lengths gives none (not counted from its ids, 2.5i).
    // A batch with named parts (TOFIX251 251.13): each padded input part's own
    // lengths to the modules routed to it, the part found by its compiled
    // name; a part the batch gives no lengths gives none.
    if (model.ReadsSequenceLengths()) {
        if (step.batch->HasFields()) {
            for (size_t f = 0; f < config.fields.size(); ++f) {
                if (!IsPaddedInputField(config.fields[f])) continue;
                const BatchField* field = step.batch->FindField(config.fields[f].name);
                model.SetSequenceLengths(f, field && field->HasLengths()
                                                ? std::make_shared<const SequenceLengths>(
                                                      field->lengths, field->values.Shape().at(1))
                                                : nullptr);
            }
        } else {
            model.SetSequenceLengths(step.batch->HasLengths()
                                         ? std::make_shared<const SequenceLengths>(step.batch->lengths,
                                                                                   step.batch->data.Shape().at(1))
                                         : nullptr);
        }
    }
    if (step.Rows()) return ForwardRows(model, config, *step.batch);
    return model.Forward(step.batch->data);
}

void GiveLossTargetLengths(Loss& loss, const TrainingStepInput& step) {
    if (auto* reader = dynamic_cast<SequenceLengthReader*>(&loss)) {
        reader->SetSequenceLengths(step.target_lengths);
    } else if (step.target_lengths) {
        throw std::runtime_error("'" + loss.GetName() +
                                 "' reads every position of its targets, and the targets are padded after each "
                                 "row's steps. Losses that read each row's length: MSE, L1, Smooth L1 and Huber Loss");
    }
}

namespace {

// The step's targets as the loss reads them: a padded [B, T] target against a
// [B, T, 1] prediction seen as [B, T, 1] (`viewed` holds it); else the
// targets as they are.
const Tensor& LossTargets(const Tensor& predictions, const TrainingStepInput& step, Tensor& viewed) {
    const Tensor& targets = *step.targets;
    if (!step.target_lengths) return targets;
    const auto& shape = predictions.Shape();
    const auto& target_shape = targets.Shape();
    if (shape.size() != target_shape.size() + 1 || shape.back() != 1 ||
        !std::equal(target_shape.begin(), target_shape.end(), shape.begin()))
        return targets;
    viewed = targets.Reshape(shape);
    return viewed;
}

}  // namespace

Tensor StepLossForward(Loss& loss, const Tensor& predictions, const TrainingStepInput& step) {
    GiveLossTargetLengths(loss, step);
    Tensor viewed;
    return loss.Forward(predictions, LossTargets(predictions, step, viewed));
}

void BackwardStep(IExecutableModel& model, Loss& loss, const Tensor& predictions, const TrainingStepInput& step) {
    GiveLossTargetLengths(loss, step);
    Tensor viewed;
    Tensor grad = loss.Backward(predictions, LossTargets(predictions, step, viewed));
    // ArrayFire can flatten trailing-1 dimensions (e.g. [16,1] -> [16]):
    // the model's shape back, without a host copy.
    if (grad.Shape() != predictions.Shape() && grad.NumElements() == predictions.NumElements()) {
        grad = grad.Reshape(predictions.Shape());
    }
    if (!step.batch->HasSparseFeatures()) {
        model.Backward(grad);
        return;
    }
    if (!model.SupportsSparseCsrInput()) {
        throw std::runtime_error(
            "TrainingExecutor cannot backpropagate sparse features through a model without a Linear first projection");
    }
    const auto sparse_view = step.batch->sparse_features->View();
    model.BackwardSparseCsr(sparse_view, grad);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Backward", "rows=" + std::to_string(sparse_view.rows) + " features=" +
                                              std::to_string(sparse_view.columns) +
                                              " nnz=" + std::to_string(sparse_view.nnz) +
                                              " input_gradient=not_materialized");
}

void RethrowNamingBatch(const std::string& where, const Batch& batch) {
    try {
        throw;
    } catch (const BatchStepError&) {
        throw;
    } catch (const std::exception& error) {
        throw BatchStepError(where + " (" + BatchShapesText(batch) + "): " + error.what());
    }
}

OptimizerStepSettings OptimizerStepSettingsFor(const TrainingConfiguration& config) {
    OptimizerStepSettings settings;
    settings.regularization_l1 = config.regularization_l1;
    settings.regularization_l2 = config.regularization_l2;
    settings.grad_clip_norm = config.grad_clip_norm;
    return settings;
}

PassMetrics::PassMetrics(const TrainingConfiguration& config, const std::vector<std::string>& tag_labels,
                         bool sequences)
    : config_(config),
      tag_labels_(tag_labels),
      sequences_(sequences),
      regression_(!sequences && UsesContinuousTargetMetrics(config)),
      language_model_(sequences && config.sequence_batch.create_causal_lm_targets),
      ignore_index_(ClassificationMetricIgnoreIndex(config)) {}

void PassMetrics::Add(const TrainingStepInput& step, const Tensor& predictions, bool counts) {
    if (step.Rows()) {
        if (regression_ && step.target_lengths) {
            // A padded target: only each row's real steps count (251.14).
            sums.AddMaskedRegression(predictions, *step.targets, *step.target_lengths);
        } else if (regression_) {
            sums.AddRegression(predictions, *step.targets, step.size, config_.output_size,
                               config_.regression_target_transform);
        } else {
            sums.AddCounts(BuildClassificationDecisionScalar(
                               predictions, *step.targets, step.size, config_.output_size,
                               ClassificationDecisionModeForLoss(config_.loss_type, config_.metric_mining),
                               ignore_index_, config_.pair_decision_threshold)
                               .counts.GetSemanticArray());
        }
    } else if (step.kind == StepKind::NextToken) {
        language_model_ = true;
        if (counts) sums.AddCounts(NextTokenAccuracyCountsOnDevice(predictions, *step.targets, step.ignore_index));
    } else {
        AccumulateSequenceTagMetrics(
            tags, ComputeSequenceTagMetricsFromLogits(predictions, *step.targets, tag_labels_, step.ignore_index));
    }
}

void PassMetrics::Restore(const MetricAccumulator::Totals& saved, const SequenceTagMetrics& saved_tags) {
    sums.Restore(saved);
    tags = saved_tags;
}

void PassMetrics::Read(std::string_view sums_operation, std::string_view counts_operation) {
    totals = sums.Read(sums_operation, counts_operation);
    if (language_model_) {
        tags.correct_tokens = totals.correct;
        tags.total_tokens = totals.total;
    }
}

float PassMetrics::Accuracy() {
    if (!sequences_) return static_cast<float>(totals.Accuracy());
    FinalizeSequenceTagMetricRates(tags);
    return static_cast<float>(tags.token_accuracy);
}

float PassMetrics::EntityF1() {
    FinalizeSequenceTagMetricRates(tags);
    return static_cast<float>(tags.entity_f1);
}

Tensor AddStepLoss(Loss& loss, const Tensor& predictions, const TrainingStepInput& step, PassMetrics& metrics,
                   bool counts) {
    Tensor batch_loss = StepLossForward(loss, predictions, step);
    // The weight after the loss: a Mean loss's denominator is its last forward's.
    metrics.AddLoss(batch_loss, StepLossWeight(loss, step));
    metrics.Add(step, predictions, counts);
    return batch_loss;
}

Tensor EvaluateStep(IExecutableModel& model, Loss& loss, const TrainingConfiguration& config,
                    const TrainingStepInput& step, PassMetrics& metrics) {
    Tensor predictions = ForwardStep(model, config, step);
    AddStepLoss(loss, predictions, step, metrics, true);
    return predictions;
}

}  // namespace cyxwiz
