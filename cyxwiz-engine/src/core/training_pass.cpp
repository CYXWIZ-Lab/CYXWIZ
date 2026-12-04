#include "training_pass.h"

#include "classification_decision.h"
#include "model_builder.h"
#include "sequence_model_input.h"
#include "spatial_batch_layout.h"
#include "spatial_sequential_head.h"
#include "training_trace_collector.h"

#include <stdexcept>
#include <string>

namespace cyxwiz {

void TrainingPassBatches::Skip(size_t batches) {
    if (!sequences_) throw std::runtime_error("TrainingExecutor: this data cannot continue inside an epoch");
    sequences_->SkipBatches(batches);
}

bool TrainingPassBatches::Next(TrainingStepInput& step) {
    step = TrainingStepInput{};
    if (rows_) {
        row_batch_ = rows_->GetNextBatch();
        if (!row_batch_.IsValid()) return false;
        step.rows = &row_batch_;
        step.targets = &row_batch_.labels;
        step.size = row_batch_.size;
        step.last = row_batch_.last;
        return true;
    }
    sequence_batch_ = sequences_->GetNextSequenceBatch();
    if (!sequence_batch_.IsValid()) return false;
    if (!sequence_batch_.IsSupervised()) {
        throw std::runtime_error("TrainingExecutor: sequence batch is missing tag_ids or target_ids");
    }
    step.sequence = &sequence_batch_;
    step.language_model = sequence_batch_.HasTargetIds();
    step.targets = step.language_model ? &sequence_batch_.target_ids : &sequence_batch_.tag_ids;
    step.ignore_index = ignore_index_;
    step.size = sequence_batch_.size;
    step.last = sequence_batch_.last;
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
    if (step.rows) return ResolveLossAggregationWeight(loss, step.size);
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
    if (step.rows) return ForwardRows(model, config, *step.rows);
    return model.Forward(BuildSequenceModelInput(*step.sequence, config));
}

void BackwardStep(IExecutableModel& model, Loss& loss, const Tensor& predictions, const TrainingStepInput& step) {
    Tensor grad = loss.Backward(predictions, *step.targets);
    // ArrayFire can flatten trailing-1 dimensions (e.g. [16,1] -> [16]):
    // the model's shape back, without a host copy.
    if (grad.Shape() != predictions.Shape() && grad.NumElements() == predictions.NumElements()) {
        grad = grad.Reshape(predictions.Shape());
    }
    if (!step.rows || !step.rows->HasSparseFeatures()) {
        model.Backward(grad);
        return;
    }
    if (!model.SupportsSparseCsrInput()) {
        throw std::runtime_error(
            "TrainingExecutor cannot backpropagate sparse features through a model without a Linear first projection");
    }
    const auto sparse_view = step.rows->sparse_features->View();
    model.BackwardSparseCsr(sparse_view, grad);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Backward", "rows=" + std::to_string(sparse_view.rows) + " features=" +
                                              std::to_string(sparse_view.columns) +
                                              " nnz=" + std::to_string(sparse_view.nnz) +
                                              " input_gradient=not_materialized");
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
    if (step.rows) {
        if (regression_) {
            sums.AddRegression(predictions, *step.targets, step.size, config_.output_size,
                               config_.regression_target_transform);
        } else {
            sums.AddCounts(BuildClassificationDecisionScalar(
                               predictions, *step.targets, step.size, config_.output_size,
                               ClassificationDecisionModeForLoss(config_.loss_type, config_.metric_mining),
                               ignore_index_, config_.pair_decision_threshold)
                               .counts.GetSemanticArray());
        }
    } else if (step.language_model) {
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
    Tensor batch_loss = loss.Forward(predictions, *step.targets);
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
