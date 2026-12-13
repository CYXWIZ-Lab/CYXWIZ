#include "training_executor.h"
#include "user_folders.h"
#include "training_report_window.h"
#include <set>
#include <cyxwiz/optimizers/adam.h>
#include "optimizer_step.h"
#include "training_generation_preview.h"
#include "spatial_batch_layout.h"
#include "spatial_sequential_head.h"
#include "classification_decision.h"
#include "metric_learning_evaluation.h"
#include "metric_learning_sampling.h"
#include "checkpoint_manager.h"
#include "weight_start.h"
#include "layer_capture_store.h"
#include "dense_chain_runner.h"
#include "sequence_arrow_batcher.h"
#include "crash_run_recorder.h"
#include "error_codes.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "algorithms/arrayfire_eval.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "training_profile_fence.h"
#include <cyxwiz/debug_hooks.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/utilities.h>
#include "execution_device_context.h"
#include "execution_device_preferences.h"
#include "compute_path_record.h"
#include "execution_placement_plan.h"
#include "training_trace_collector.h"
#include "backend_placement_capabilities.h"
#include "model_builder.h"
#include "run_execution_device.h"
#include "sequence_model_input.h"
#include "sequence_training_step.h"
#include "training_batcher_setup.h"
#include "training_parameter_contract.h"
#include "../plugin/registries/plugin_training_hook_manager.h"
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <algorithm>
#include <filesystem>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <cstdio>
#include <utility>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

void LogTrainingBackendPlacementPlan(const TrainingConfiguration& config) {
    if (config.backend_placements.empty()) {
        return;
    }

    const auto summary = config.SummarizeBackendPlacements();
    spdlog::info(
        "TrainingExecutor: Backend placement plan: total={}, gpu={}, cpu={}, mixed={}, risk={}, unsupported={}, unknown={}",
        summary.total,
        summary.gpu,
        summary.cpu,
        summary.mixed,
        summary.risk,
        summary.unsupported,
        summary.unknown);
    for (const auto& placement : config.backend_placements) {
        const std::string layer =
            placement.node_type +
            (placement.node_name.empty()
                 ? std::string()
                 : " '" + placement.node_name + "'");
        const std::string detail =
            layer + " -> expected=" + placement.expected_backend +
            (placement.fallback_backend.empty()
                 ? std::string()
                 : ", fallback=" + placement.fallback_backend) +
            (placement.reason_code.empty()
                 ? std::string()
                 : ", reason=" + placement.reason_code);

        if (placement.NeedsUserAttention()) {
            spdlog::warn("TrainingExecutor: {}", detail);
            if (!placement.explanation.empty()) {
                spdlog::warn("TrainingExecutor: {}", placement.explanation);
            }
        } else {
            spdlog::info("TrainingExecutor: {}", detail);
        }
    }
}

std::string DescribePinMemoryTransferStatus(
    const PinMemoryTransferStatus& status) {
    return fmt::format(
        "pin_memory requested={}, effective_mode={}, reason={}, backend={}, "
        "batch_size={}, node_id={}, node_name='{}': {}",
        status.requested ? "true" : "false",
        status.effective_mode,
        status.reason_code,
        status.backend,
        status.batch_size,
        status.node_id,
        status.node_name,
        status.message);
}

void ReportPinMemoryTransferStatus(const TrainingConfiguration& config) {
    const auto& status = config.pin_memory_transfer;
    if (!status.requested) {
        return;
    }

    const std::string detail = DescribePinMemoryTransferStatus(status);
    const std::string severity = status.NeedsUserWarning() ? "warning" : "ok";
    if (status.NeedsUserWarning()) {
        spdlog::warn("TrainingExecutor: {}", detail);
    } else {
        spdlog::info("TrainingExecutor: {}", detail);
    }
    TrainingTraceCollector::Instance().RecordPinMemoryTransferStatus(
        status,
        detail,
        severity);
}

void RecordArrayFireHostSyncForActiveTrace(
    const ArrayFireHostSyncEvent& sync) {
    TrainingTraceCollector::Instance().RecordArrayFireHostSync(sync);
}

bool ShouldLogTrainingBatch(const TrainingConfiguration& config, int batch_num) {
    if (batch_num <= 1) {
        return true;
    }
    return config.log_interval > 0 && batch_num % config.log_interval == 0;
}

// Target tokens that count toward the loss (not ignore_index). The batcher
// builds targets on the host, so this needs no device round trip.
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

bool ShouldReportTrainingBatch(const TrainingConfiguration& config,
                               int batch_num,
                               int total_batches,
                               bool epoch_complete) {
    if (batch_num <= 1 || epoch_complete ||
        (total_batches > 0 && batch_num >= total_batches)) {
        return true;
    }
    return config.log_interval > 0 &&
           batch_num % config.log_interval == 0;
}

void AccumulateDeviceValue(Tensor& accumulator,
                           bool& initialized,
                           const Tensor& value,
                           size_t expected_elements,
                           const char* value_name) {
    if (value.GetDataType() != DataType::Float32 ||
        value.NumElements() != expected_elements) {
        throw std::runtime_error(
            std::string("Training ") + value_name + " accumulator requires " +
            std::to_string(expected_elements) + " Float32 value(s)");
    }

    Tensor next = initialized ? accumulator + value : value;
    af::array materialized = next.GetSemanticArray();
    materialized.eval();
    next.SetFromSemanticArray(materialized, {expected_elements});
    accumulator = std::move(next);
    initialized = true;
}

void AccumulateDeviceScalar(Tensor& accumulator,
                            bool& initialized,
                            const Tensor& value) {
    AccumulateDeviceValue(
        accumulator, initialized, value, 1, "scalar");
}

void AccumulateDeviceClassificationCounts(Tensor& accumulator,
                                          bool& initialized,
                                          const Tensor& value) {
    AccumulateDeviceValue(
        accumulator, initialized, value, 2, "classification count");
}

std::optional<int> ClassificationMetricIgnoreIndex(
    const TrainingConfiguration& config) {
    const auto loss_config = ResolveLossConfiguration(config);
    if (!loss_config.ignore_index_applicable) {
        return std::nullopt;
    }
    return loss_config.ignore_index;
}

Tensor ApplyDeviceScalar(const Tensor& value,
                         const Tensor& scalar,
                         bool divide) {
    if (value.GetDataType() != DataType::Float32 ||
        scalar.GetDataType() != DataType::Float32 ||
        scalar.NumElements() != 1) {
        throw std::runtime_error(
            "Training device-scalar operations require Float32 tensors and one scalar value");
    }
    af::array result = divide
        ? value.GetSemanticArray() / scalar.GetSemanticArray()
        : value.GetSemanticArray() * scalar.GetSemanticArray();
    result.eval();
    return Tensor::FromSemanticArray(result, value.Shape());
}

struct LossAggregationWeightValue {
    float host = 1.0f;
    const Tensor* device = nullptr;
};

LossAggregationWeightValue ResolveLossAggregationWeight(
    const Loss& loss,
    size_t observation_count) {
    switch (loss.GetReduction()) {
        case Reduction::Mean:
            return {
                static_cast<float>(observation_count),
                loss.GetLastMeanReductionDenominator(),
            };
        case Reduction::Sum:
            return {1.0f, nullptr};
        case Reduction::None:
            throw std::runtime_error(
                "TrainingExecutor requires a scalar loss reduction");
    }
    throw std::runtime_error("TrainingExecutor received an unknown loss reduction");
}

// Adds one batch's loss to the epoch's device sums: loss x weight to
// `loss_sum` and, for a device weight (a mean's denominator), the weight to
// `weight_sum`; a host weight is summed by the caller. Both sums are one
// launch: weighting the loss and adding it are a single expression, not a
// pass of their own.
void AccumulateWeightedDeviceLoss(Tensor& loss_sum,
                                  bool& loss_sum_initialized,
                                  Tensor& weight_sum,
                                  bool& weight_sum_initialized,
                                  const Tensor& loss,
                                  const LossAggregationWeightValue& weight) {
    if (loss.GetDataType() != DataType::Float32 || loss.NumElements() != 1 ||
        (weight.device != nullptr &&
         (weight.device->GetDataType() != DataType::Float32 ||
          weight.device->NumElements() != 1))) {
        throw std::runtime_error(
            "Training loss accumulator requires one Float32 loss and weight value");
    }
    const af::array weighted = weight.device != nullptr
        ? loss.GetSemanticArray() * weight.device->GetSemanticArray()
        : loss.GetSemanticArray() * weight.host;
    af::array next_loss = loss_sum_initialized
        ? loss_sum.GetSemanticArray() + weighted
        : weighted;
    if (weight.device == nullptr) {
        next_loss.eval();
    } else {
        af::array next_weight = weight_sum_initialized
            ? weight_sum.GetSemanticArray() + weight.device->GetSemanticArray()
            : weight.device->GetSemanticArray();
        EvalArrays(next_loss, next_weight);
        weight_sum = Tensor::FromSemanticArray(next_weight, {1});
        weight_sum_initialized = true;
    }
    loss_sum = Tensor::FromSemanticArray(next_loss, {1});
    loss_sum_initialized = true;
}

float LossAggregationWeight(const Loss& loss, size_t observation_count) {
    return ResolveLossAggregationWeight(loss, observation_count).host;
}

float FinalizeAggregatedLoss(const Loss& loss,
                             float weighted_loss_sum,
                             float weight_sum) {
    if (loss.GetReduction() == Reduction::Sum) {
        return weighted_loss_sum;
    }
    return weight_sum > 0.0f ? weighted_loss_sum / weight_sum : 0.0f;
}

float ReadAccumulatedLoss(const Tensor& loss_sum,
                          const Loss& loss,
                          float weight_sum,
                          const Tensor* device_weight_sum = nullptr,
                          std::string_view operation =
                              "TrainingExecutor::ReadAccumulatedLoss") {
    if (loss.GetReduction() == Reduction::Mean &&
        device_weight_sum != nullptr) {
        Tensor safe_weight = device_weight_sum->Clip(
            std::numeric_limits<float>::min(),
            std::numeric_limits<float>::max());
        Tensor mean_loss = ApplyDeviceScalar(
            loss_sum, safe_weight, true);
        const ScopedArrayFireHostSyncAttribution loss_sync_attribution(
            ArrayFireHostSyncCategory::LossScalarReadback,
            std::string(operation));
        return mean_loss.ReadData<float>()[0];
    }
    if (weight_sum <= 0.0f) {
        return 0.0f;
    }
    const ScopedArrayFireHostSyncAttribution loss_sync_attribution(
        ArrayFireHostSyncCategory::LossScalarReadback,
        std::string(operation));
    return FinalizeAggregatedLoss(
        loss, loss_sum.ReadData<float>()[0], weight_sum);
}

bool ShouldRunValidationEpoch(const TrainingConfiguration& config,
                              int epoch,
                              int total_epochs) {
    const int validation_freq = std::max(1, config.validation_freq);
    return epoch == total_epochs || validation_freq <= 1 ||
           epoch % validation_freq == 0;
}

// Why the model cannot train on a route ("" when it can), before the run
// activates it. ArrayFire 3.10's CUDA backend cannot compile its own
// convolution kernel for real image sizes, so Conv2D on CUDA needs the NVIDIA
// provider (cyxwiz.nvidia-cublas-cell); without it the first batch would stop
// with an NVRTC compile error (TOFIX178 1.0(d)).
std::string ModelUnsupportedOnRoute(const TrainingConfiguration& config, DeviceType type, int device_id) {
    if (type != DeviceType::CUDA) return {};
    const bool has_conv2d = std::any_of(config.layers.begin(), config.layers.end(), [](const CompiledLayer& layer) {
        return layer.type == gui::NodeType::Conv2D;
    });
    if (!has_conv2d) return {};
    // The registry of record's reference request for Conv2D on CUDA: the
    // shape the provider's path is promised for
    const DeclaredComputePath* conv2d = FindDeclaredComputePath(GpuOperationFamily::Convolution2d, DeviceType::CUDA);
    const std::vector<NeuralOpRequest> reference =
        conv2d ? ReferenceProviderRequests(*conv2d, {DeviceType::CUDA, device_id}) : std::vector<NeuralOpRequest>{};
    if (!reference.empty() && NeuralProviderRegistry::Instance().FindSupporting(reference.front())) return {};
    return "Conv2D cannot run on ArrayFire CUDA here: ArrayFire cannot compile its CUDA convolution "
           "kernel and the NVIDIA provider (cyxwiz.nvidia-cublas-cell) is not installed. Install the CUDA GPU "
           "pack, or choose ArrayFire OpenCL on this GPU in Preferences > Devices (faster than the CPU)";
}

bool ShouldMaterializeFirstBatchDebugSamples(
    const TrainingConfiguration& config) {
    return !config.strict_execution;
}

void RecordSkippedFirstBatchDebugSampleDump() {
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "TrainingExecutor.DebugSampleDump",
        "Skipped first-batch debug host tensor dump because strict ArrayFire "
        "residency forbids nonessential host materialization.");
}

void RecordDeclaredScalarLossOutputBoundary() {
    const std::string message =
        "Declared bounded host output boundary: loss_scalar_readback reads one "
        "scalar loss value for reporting and callbacks.";
    CrashRunRecorder::Instance().MarkBackendEvent(
        "TrainingExecutor.OutputBoundary",
        message);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "TrainingExecutor.OutputBoundary",
        message);
}

void AddRegressionMetricsArrayFire(
    RegressionMetricAccumulator& regression,
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    const RegressionTargetTransform& transform) {
    // [batch, width] rows on the device from any layout with that element count.
    const auto rows = [batch_size, output_width](const Tensor& values, const char* what) {
        if (values.NumElements() != batch_size * output_width) {
            throw std::invalid_argument(std::string("RegressionMetricAccumulator: ") + what + " hold " +
                                        std::to_string(values.NumElements()) + " values, expected " +
                                        std::to_string(batch_size) + " x " + std::to_string(output_width));
        }
        return values.Reshape({batch_size, output_width}).GetArrayRowMajor2D().as(f32);
    };
    af::array error = rows(predictions, "predictions") - rows(targets, "targets");

    const bool restore_original_units =
        transform.enabled && transform.resolved &&
        transform.scales.size() == output_width;
    if (restore_original_units) {
        std::vector<float> scales;
        scales.reserve(output_width);
        for (double scale : transform.scales) {
            scales.push_back(static_cast<float>(scale));
        }

        const af::array scale_row(
            1,
            static_cast<dim_t>(output_width),
            scales.data());
        error = error * af::tile(scale_row,
                                 static_cast<unsigned>(batch_size),
                                 1U);
    }

    af::array absolute_error =
        af::sum(af::flat(af::abs(error.as(f32))));
    af::array squared_error =
        af::sum(af::flat((error * error).as(f32)));
    absolute_error.eval();
    squared_error.eval();

    float absolute_error_sum = 0.0f;
    float squared_error_sum = 0.0f;
    MaterializeArrayFireToHost(
        absolute_error,
        &absolute_error_sum,
        ArrayFireHostSyncCategory::MetricScalarReadback,
        "TrainingExecutor::RegressionAbsoluteError",
        "arrayfire_native",
        "bounded_scalar_readback",
        "scalar=absolute_error_sum");
    MaterializeArrayFireToHost(
        squared_error,
        &squared_error_sum,
        ArrayFireHostSyncCategory::MetricScalarReadback,
        "TrainingExecutor::RegressionSquaredError",
        "arrayfire_native",
        "bounded_scalar_readback",
        "scalar=squared_error_sum");

    regression.absolute_error_sum +=
        static_cast<double>(absolute_error_sum);
    regression.squared_error_sum +=
        static_cast<double>(squared_error_sum);
    regression.value_count += batch_size * output_width;
}

void AddRegressionMetricScalars(
    RegressionMetricAccumulator& regression,
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    const TrainingConfiguration& config) {
    if (batch_size == 0 || output_width == 0) {
        return;
    }

    try {
        AddRegressionMetricsArrayFire(
            regression,
            predictions,
            targets,
            batch_size,
            output_width,
            config.regression_target_transform);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("RegressionMetricAccumulator failed on the ArrayFire device: ") +
                                 e.what());
    }
}

} // namespace

// ============================================================================
// TrainingExecutor Implementation
// ============================================================================

TrainingExecutor::TrainingExecutor(TrainingConfiguration config,
                                   ExternalBatcherFactory batcher_factory)
    : config_(std::move(config))
    , mode_(DatasetMode::External)
    , external_batcher_factory_(std::move(batcher_factory))
{
    spdlog::info("TrainingExecutor: Created with host-built batchers, {} layers, "
                 "input_size={}, output_size={}",
                 config_.layers.size(), config_.input_size, config_.output_size);
}

TrainingExecutor::TrainingExecutor(TrainingConfiguration config,
                                   std::shared_ptr<ArrowDataset> arrow_dataset,
                                   const std::string& label_column)
    : config_(std::move(config))
    , arrow_dataset_(arrow_dataset)
    , label_column_(label_column)
    , mode_(DatasetMode::Arrow)
{
    spdlog::info("TrainingExecutor: Created with Arrow dataset ({} rows, {} cols), label='{}'",
                 arrow_dataset_ ? arrow_dataset_->GetNumRows() : 0,
                 arrow_dataset_ ? arrow_dataset_->GetNumColumns() : 0,
                 label_column_);
    spdlog::info("TrainingExecutor: Model has {} layers, input_size={}, output_size={}",
                 config_.layers.size(), config_.input_size, config_.output_size);
}

TrainingExecutor::TrainingExecutor(TrainingConfiguration config,
                                   std::shared_ptr<ParquetBackedDataset> parquet_dataset,
                                   const std::string& label_column)
    : config_(std::move(config))
    , parquet_dataset_(parquet_dataset)
    , label_column_(label_column)
    , mode_(DatasetMode::Parquet)
{
    spdlog::info("TrainingExecutor: Created with Parquet-backed dataset "
                 "({} rows, {} cols, {} row groups, {:.1f} MB on disk), label='{}'",
                 parquet_dataset_ ? parquet_dataset_->GetNumRows() : 0,
                 parquet_dataset_ ? parquet_dataset_->GetNumColumns() : 0,
                 parquet_dataset_ ? parquet_dataset_->GetNumRowGroups() : 0,
                 parquet_dataset_ ? parquet_dataset_->GetFileSizeBytes() / (1024.0 * 1024.0) : 0.0,
                 label_column_);
    spdlog::info("TrainingExecutor: Model has {} layers, input_size={}, output_size={}",
                 config_.layers.size(), config_.input_size, config_.output_size);
}

TrainingExecutor::TrainingExecutor(TrainingConfiguration config,
                                   std::unique_ptr<IBatcher> external_batcher)
    : config_(std::move(config))
    , mode_(DatasetMode::External)
{
    external_batchers_.train = std::shared_ptr<IBatcher>(std::move(external_batcher));
    external_batchers_.dev = external_batchers_.train;
    spdlog::info("TrainingExecutor: Created with external IBatcher, "
                 "{} layers, input_size={}, output_size={}",
                 config_.layers.size(), config_.input_size, config_.output_size);
}

TrainingExecutor::TrainingExecutor(TrainingConfiguration config,
                                   ResolvedExternalBatchers external_batchers)
    : config_(std::move(config))
    , mode_(DatasetMode::External)
    , external_batchers_(std::move(external_batchers))
{
    spdlog::info("TrainingExecutor: Created with resolved external role batchers, "
                 "{} layers, input_size={}, output_size={}",
                 config_.layers.size(), config_.input_size, config_.output_size);
}

TrainingExecutor::TrainingExecutor(
    TrainingConfiguration config,
    std::unique_ptr<ISequenceBatcher> sequence_batcher,
    std::vector<std::string> id_to_label)
    : config_(std::move(config))
    , mode_(DatasetMode::SequenceExternal)
    , sequence_batcher_(std::move(sequence_batcher))
    , sequence_id_to_label_(std::move(id_to_label))
{
    if (config_.sequence_batch.create_causal_lm_targets)
        config_.sequence_batch.expected_token_vocabulary = sequence_id_to_label_;
    spdlog::info("TrainingExecutor: Created with external ISequenceBatcher, "
                 "{} layers, input_size={}, output_size={}, labels={}",
                 config_.layers.size(), config_.input_size,
                 config_.output_size, sequence_id_to_label_.size());
}

TrainingExecutor::~TrainingExecutor() {
    Stop();
}

bool TrainingExecutor::ConfigureScheduler(
    TrainingSchedulerSpec specification,
    std::string& error) {
    error.clear();
    if (is_training_.load()) {
        error = "cannot configure a scheduler while training is active";
        return false;
    }
    if (!ValidateTrainingSchedulerSpec(specification, error)) {
        return false;
    }

    scheduler_specification_ = std::move(specification);
    scheduler_resume_state_.reset();
    scheduler_controller_.reset();
    return true;
}

bool TrainingExecutor::ConfigureScheduler(
    TrainingSchedulerSpec specification,
    TrainingSchedulerResumeState resume_state,
    std::string& error) {
    error.clear();
    if (is_training_.load()) {
        error = "cannot configure a scheduler while training is active";
        return false;
    }
    if (!ValidateTrainingSchedulerSpec(specification, error)) {
        return false;
    }
    if (resume_state.completed_epochs < 0 ||
        resume_state.completed_optimizer_steps < 0) {
        error = "scheduler resume cursors cannot be negative";
        return false;
    }
    if (resume_state.scheduler_state.scheduler_type.empty()) {
        error = "scheduler resume requires a populated backend scheduler state";
        return false;
    }

    scheduler_specification_ = std::move(specification);
    scheduler_resume_state_ = std::move(resume_state);
    scheduler_controller_.reset();
    return true;
}

std::optional<TrainingSchedulerResumeState>
TrainingExecutor::ExportSchedulerResumeState(std::string& error) const {
    error.clear();
    if (!scheduler_controller_) {
        error = "training executor has no initialized scheduler";
        return std::nullopt;
    }
    TrainingSchedulerResumeState state;
    if (!scheduler_controller_->ExportResumeState(state, error)) {
        return std::nullopt;
    }
    return state;
}

bool TrainingExecutor::Initialize(int /*batch_size*/) {
    std::string target_transform_error;
    if (!ResolveRegressionTargetTransform(
            config_.regression_target_transform,
            target_transform_error) ||
        !config_.regression_target_transform.IsResolvedForWidth(
            config_.output_size)) {
        if (target_transform_error.empty()) {
            target_transform_error =
                "resolved target transform width does not match model output";
        }
        spdlog::error(
            "TrainingExecutor: regression target transform is invalid: {}",
            target_transform_error);
        return false;
    }
    if (config_.regression_target_transform.enabled) {
        spdlog::info(
            "TrainingExecutor: resolved StandardScaler regression target "
            "state '{}' for {} outputs; loss is transformed-space and "
            "MAE/RMSE are original-unit metrics",
            config_.regression_target_transform.state_path,
            config_.regression_target_transform.scales.size());
    }

    if (config_.sequence_batch.enabled &&
        mode_ != DatasetMode::SequenceExternal) {
        spdlog::error("TrainingExecutor: {}",
                      errors::FormatError(
                          errors::Runtime::UnsupportedNode,
                          SequenceBatchRuntimeUnsupportedMessage()));
        return false;
    }
    if (mode_ == DatasetMode::SequenceExternal) {
        if (!config_.sequence_batch.enabled) {
            spdlog::error("TrainingExecutor: {}",
                          errors::FormatError(
                              errors::Training::InvalidTrainingSetup,
                              "sequence batch config is not enabled"));
            return false;
        }
        if (!sequence_batcher_) {
            spdlog::error("TrainingExecutor: {}",
                          errors::FormatError(
                              errors::Training::InvalidTrainingSetup,
                              "sequence batcher is null"));
            return false;
        }
        if (sequence_id_to_label_.empty()) {
            spdlog::error("TrainingExecutor: {}",
                          errors::FormatError(
                              errors::Data::RequiredLabelColumnMissing,
                              "sequence label vocabulary is empty"));
            return false;
        }
    }

    auto built = BuildExecutableFromConfig(config_);
    if (!built.ok()) {
        spdlog::error("TrainingExecutor: {}",
                      built.error_message.empty()
                          ? errors::FormatError(
                                errors::Training::ModelBuildFailed,
                                "Failed to build model from config")
                          : built.error_message);
        return false;
    }
    model_ = std::move(built.model);
    module_provenance_ = std::move(built.module_provenance);
    loss_ = std::move(built.loss);
    optimizer_ = std::move(built.optimizer);
    scheduler_controller_.reset();
    ConfigureWeightDecayExclusions();
    graph_schedule_pending_ = false;
    range_test_.reset();
    health_.reset();
    if (config_.learning_rate_range.enabled) {
        // The range test sets the rate of every step: no schedule.
        range_test_ = std::make_unique<LearningRateRangeTest>(config_.learning_rate_range);
        const double rate = range_test_->CurrentLearningRate();
        optimizer_->SetLearningRate(rate);
        UpdateMetrics([rate](TrainingMetrics& m) {
            m.learning_rate = rate;
            m.range_points.clear();
            m.range_stop_reason.clear();
        });
        return true;
    }
    health_ = std::make_unique<TrainingHealthRecorder>();
    UpdateMetrics([](TrainingMetrics& m) { m.health = TrainingHealth{}; });
    // A scheduler configured on the executor wins over the graph's scheduler
    // node (config_.scheduler, TOFIX140 A3).
    const std::optional<TrainingSchedulerSpec> scheduler_specification =
        scheduler_specification_.has_value() ? scheduler_specification_ : config_.scheduler;
    if (config_.lr_schedule != "none") {
        if (scheduler_specification.has_value()) {
            spdlog::warn("TrainingExecutor: an explicitly configured scheduler overrides the "
                         "optimizer node lr_schedule={}", config_.lr_schedule);
        } else {
            graph_schedule_pending_ = true;
            UpdateMetrics([this](TrainingMetrics& m) { m.learning_rate = config_.learning_rate; });
        }
    }
    if (scheduler_specification.has_value()) {
        scheduler_controller_ =
            std::make_unique<TrainingSchedulerController>(
                *scheduler_specification);
        std::string scheduler_error;
        if (!scheduler_controller_->Attach(
                *optimizer_, scheduler_resume_state_, scheduler_error)) {
            spdlog::error(
                "TrainingExecutor: scheduler initialization failed: {}",
                scheduler_error);
            scheduler_controller_.reset();
            return false;
        }
        spdlog::info(
            "TrainingExecutor: initialized {} scheduler with {} cadence at "
            "epoch_cursor={} optimizer_step_cursor={} lr={:.9g}",
            scheduler_controller_->GetScheduler()->GetName(),
            TrainingSchedulerCadenceName(
                scheduler_controller_->GetCadence()),
            scheduler_controller_->GetCompletedEpochs(),
            scheduler_controller_->GetCompletedOptimizerSteps(),
            scheduler_controller_->GetScheduler()->GetLR());
    }
    return true;
}

void TrainingExecutor::Train(
    int epochs,
    int batch_size,
    BatchCallback batch_cb,
    EpochCallback epoch_cb,
    TrainingCompleteCallback complete_cb)
{
    if (is_training_.load()) {
        spdlog::warn("TrainingExecutor: Already training");
        return;
    }

    is_training_.store(true);
    training_epochs_ = std::max(1, epochs);
    if (config_.learning_rate_range.enabled) {
        // A range test: no validation, early stop, best checkpoint or previews.
        config_.save_best_checkpoint = false;
        config_.early_stopping_patience = 0;
        config_.generation_preview.enabled = false;
    }
    stop_requested_.store(false);
    is_paused_.store(false);

    // The run's device follows the same flow for every kind of run (run_execution_device)
    const ExecutionPolicy execution_policy_value =
        ResolveRunExecutionPolicy(config_.strict_execution, "TrainingExecutor");
    config_.strict_execution = IsStrictExecutionPolicy(execution_policy_value);

    CrashRunRecorder::Instance().StartTrainingRun(
        config_,
        epochs,
        batch_size,
        0);
    const auto started_run = CrashRunRecorder::LoadLastRun();
    const std::string training_run_id =
        started_run ? started_run->run_id : "training-run";
    auto& training_trace = TrainingTraceCollector::Instance();
    if (!training_trace.ContinueRun(training_run_id)) {
        training_trace.StartRun(training_run_id);
    } else {
        training_trace.RecordRuntimeEvent(
            "TrainingSetup",
            "Training executor attached to existing preparation trace");
    }
    auto fail_run = [&](const std::string& reason) {
        UpdateMetrics([&](TrainingMetrics& m) {
            m.total_epochs = epochs;
            m.is_training = false;
            m.is_paused = false;
            m.is_complete = true;
            m.terminal_status = "failed";
            m.terminal_reason = reason;
            m.status_message = "Training failed: " + reason;
        });
        const TrainingMetrics failed_metrics = GetMetrics();
        CrashRunRecorder::Instance().MarkFailed(reason);
        TrainingTraceCollector::Instance().RecordTerminalEvent(
            "failed",
            reason,
            failed_metrics.current_epoch,
            failed_metrics.train_loss,
            failed_metrics.train_accuracy);
        TrainingTraceCollector::Instance().FinishRun("failed");
        BackendDebugHooks::SetDebugEventCallback({});
        is_paused_.store(false);
        is_training_.store(false);
    };
    // A missing-values refusal keeps its columns on the run for the fix.
    auto keep_missing_columns = [&](const MissingValuesError& e) {
        UpdateMetrics([&](TrainingMetrics& m) {
            m.missing_columns = e.Columns();
            m.missing_values_total_rows = e.TotalRows();
            m.missing_values_supplied_role = e.SuppliedRole();
        });
    };
    // A supplied Validation / Test read from its own Data Input (not joined
    // to the Training table): a refusal there names that role, since a step
    // after the training input does not reach it.
    const auto supplied_role_input = [](const ResolvedDatasetRole& role) {
        return role.IsSupplied() && !role.joined_to_training;
    };
    // Stopped before the first batch (while waiting for the GPU, while the
    // data was being prepared): cancelled, not failed
    auto cancel_run = [&](const std::string& message) {
        UpdateMetrics([&](TrainingMetrics& m) {
            m.total_epochs = epochs;
            m.is_training = false;
            m.is_paused = false;
            m.is_complete = true;
            m.terminal_status = "cancelled";
            m.terminal_reason = "user_cancelled";
            m.status_message = message;
        });
        CrashRunRecorder::Instance().MarkCancelled();
        TrainingTraceCollector::Instance().RecordTerminalEvent("cancelled", "user_cancelled", 0, 0.0f, 0.0f);
        TrainingTraceCollector::Instance().FinishRun("cancelled");
        BackendDebugHooks::SetDebugEventCallback({});
        is_paused_.store(false);
        is_training_.store(false);
    };

    // Pre-device failures must close the same run as later setup/epoch failures.
    // Do not publish an effective device until preflight actually succeeds.
    ExecutionDeviceContext execution_context;
    try {
        execution_context = PrepareRunExecutionDevice(
            execution_policy_value, "TrainingExecutor", [this](DeviceType type, int device_id) {
                return ModelUnsupportedOnRoute(config_, type, device_id);
            });
    } catch (const std::exception& e) {
        const std::string reason = std::string("device_preflight_failed: ") + e.what();
        spdlog::error("TrainingExecutor: {}", reason);
        fail_run(reason);
        throw;
    } catch (...) {
        fail_run("device_preflight_failed: unknown exception");
        throw;
    }
    const ScopedExecutionDeviceContext execution_context_scope(execution_context);
    // One training run per GPU on this machine (TOFIX206 3.2 E): wait for it,
    // Stop ends the wait; held for the whole run
    bool gpu_waited = false;
    auto gpu_lease = AcquireGpuRunLease(
        execution_context,
        [this]() {
            if (gpu_wait_hooks_.should_cancel && gpu_wait_hooks_.should_cancel()) stop_requested_.store(true);
            return stop_requested_.load();
        },
        [&](const std::string& message) {
            gpu_waited = true;
            UpdateMetrics([&](TrainingMetrics& m) {
                m.status_message = message;
                m.waiting_for_gpu = message;
            });
            if (gpu_wait_hooks_.on_change) gpu_wait_hooks_.on_change(message);
        });
    if (gpu_waited) {
        UpdateMetrics([](TrainingMetrics& m) { m.waiting_for_gpu.clear(); });
        if (gpu_wait_hooks_.on_change) gpu_wait_hooks_.on_change({});
    }
    if (gpu_lease.cancelled) {
        spdlog::info("TrainingExecutor: stopped while waiting for the GPU");
        cancel_run("Training cancelled while waiting for the GPU");
        return;
    }
    if (!gpu_lease.error.empty()) spdlog::warn("TrainingExecutor: {}; the run goes on without it", gpu_lease.error);
    const ScopedActiveExecutionDeviceContext active_execution_context_scope;
    CrashRunRecorder::Instance().MarkBackendEvent(
        "ExecutionDeviceContext.Bind", execution_context.Describe());
    RecordRunExecutionDeviceBind(execution_context, training_run_id, "TrainingExecutor");
    const auto execution_placement_plan =
        BuildExecutionPlacementPlan(config_, execution_context);
    training_trace.RecordPlacementPlan(
        execution_placement_plan.fingerprint,
        static_cast<uint64_t>(execution_placement_plan.entries.size()),
        execution_placement_plan.summary,
        fmt::format("placement_entries={} fingerprint={} summary={}",
                    execution_placement_plan.entries.size(),
                    execution_placement_plan.fingerprint,
                    execution_placement_plan.summary));
    const ScopedArrayFireHostSyncObserver host_sync_observer(
        &RecordArrayFireHostSyncForActiveTrace);
    // Every provider dispatch goes into the trace; under Strict a provider
    // failure stops the run instead of changing its route (TOFIX232).
    const ScopedNeuralDispatchObserver provider_observer(&RecordNeuralDispatchForActiveTrace);
    const ScopedNeuralProviderFailurePolicy provider_policy(
        config_.strict_execution ? NeuralProviderFailurePolicy::Fail : NeuralProviderFailurePolicy::FallBack);
    // What this run's provider calls did, per layer kind and op, for the
    // run's compute path record; the trace's observer above still sees every
    // call. The record joins the plan with these counts: what was expected,
    // what was planned and what ran, per operation family.
    const NeuralDispatchTally compute_tally;
    const DeviceType bound_platform = NeuralTargetOfExecutionContext(execution_context).platform;
    // The model's fused chains of Dense layers, once it is built
    std::shared_ptr<DenseChainRunner> dense_chains;
    const auto compute_record = [&](bool ended) {
        std::vector<ComputePathPart> parts = ComputePathPartsFromTally(compute_tally.Entries(), bound_platform);
        // The chains' fused calls are the Dense layers' (DenseMatmul), with
        // what ran on ArrayFire and why
        if (dense_chains) {
            const std::string fused_mlp = GpuOperationFamilyName(GpuOperationFamily::FusedMlp);
            parts.erase(std::remove_if(parts.begin(), parts.end(),
                                       [&fused_mlp](const ComputePathPart& p) { return p.family == fused_mlp; }),
                        parts.end());
            parts.push_back(dense_chains->Part(compute_tally, bound_platform));
        }
        // The joint Adam step as the run's route tells it: a refusal before
        // any provider call is not in the tally, and a step that went per
        // tensor after provider calls is not a provider step
        if (config_.optimizer_type == gui::NodeType::Adam) {
            const std::string joint_adam = GpuOperationFamilyName(GpuOperationFamily::JointAdam);
            parts.erase(std::remove_if(parts.begin(), parts.end(),
                                       [&joint_adam](const ComputePathPart& p) { return p.family == joint_adam; }),
                        parts.end());
            if (auto adam = GraphAdamPart(compute_tally, bound_platform, joint_adam_)) parts.push_back(std::move(*adam));
        }
        return JoinComputePathRecord(execution_placement_plan, parts, execution_context, ended);
    };
    training_trace.RecordRuntimeEvent(
        "TrainingDevicePolicy",
        std::string("Execution policy: ") +
            ExecutionPolicyDisplayName(execution_policy_value));
    RecordDeclaredScalarLossOutputBoundary();

    if (!execution_placement_plan.IsExecutable()) {
        const std::string reason =
            "execution_preflight_failed: " +
            execution_placement_plan.FatalBlockerSummary();
        TrainingTraceCollector::Instance().RecordRuntimeWarning(
            "TrainingExecutor.ExecutionPreflight", reason);
        spdlog::error("TrainingExecutor: {}", reason);
        fail_run(reason);
        return;
    }

    if (config_.strict_execution &&
        !execution_placement_plan.IsStrictlyExecutable()) {
        const std::string blockers = execution_placement_plan.StrictBlockerSummary();
        // The trace keeps the code; the run's failure, what a person reads
        // first, is plain words, as a reinforcement learning run's refusal is
        TrainingTraceCollector::Instance().RecordRuntimeWarning(
            "TrainingExecutor.PlacementPreflight", "placement_preflight_failed: " + blockers);
        spdlog::error("TrainingExecutor: placement_preflight_failed: {}", blockers);
        // The ids and reason codes behind a Strict + path refusal's plain words
        if (!execution_placement_plan.strict_blocker_codes.empty())
            spdlog::error("TrainingExecutor: placement_preflight_failed: {}",
                          execution_placement_plan.StrictBlockerCodeSummary());
        fail_run(std::string("The run was refused before it started (policy ") +
                 ExecutionPolicyWord(execution_policy_value) + "): " + blockers);
        return;
    }

    try {
        // Bind/reset only here on the execution worker, before randomized construction.
        TrainingRandomness randomness;
        randomness.model_seed = ParseModelRandomSeed(std::to_string(config_.model_seed));
        randomness.dataloader_seed = config_.dataloader_seed;
        randomness.execution_device = execution_context.Describe();
        if (randomness.model_seed >= 0) {
            randomness.generator = SeedCurrentArrayFireRandomEngine(
                static_cast<uint64_t>(randomness.model_seed));
        }
        UpdateMetrics([&](TrainingMetrics& metrics) { metrics.randomness = randomness; });
        const auto seed_provenance = nlohmann::json(randomness).dump();
        training_trace.RecordTrainingRandomness(randomness);
        training_trace.RecordRuntimeEvent("ModelRandomSeed", seed_provenance);
        spdlog::info("TrainingExecutor: Model RNG provenance {}", seed_provenance);

        // Initialize
        if (!Initialize(batch_size)) {
            spdlog::error("TrainingExecutor: {}",
                          errors::FormatError(
                              errors::Training::InvalidTrainingSetup,
                              "Failed to initialize"));
            fail_run("initialization_failed");
            return;
        }
        LogTrainingBackendPlacementPlan(config_);
        // A sequential model's chains of Dense layers, fused as the placement
        // plan placed them (the same plan, from the same configuration)
        if (auto* sequential = dynamic_cast<SequentialExecutableModel*>(model_.get())) {
            const DenseChainPlan chain_plan = PlanDenseChains(config_, NeuralTargetOfExecutionContext(execution_context));
            if (chain_plan.FusedChains() > 0) {
                dense_chains = std::make_shared<DenseChainRunner>(*sequential->AsSequentialModel(), config_,
                                                                  chain_plan, module_provenance_);
                sequential->SetDenseChains(dense_chains);
            }
        }

    // Setup metrics
    const double initial_learning_rate = optimizer_
        ? optimizer_->GetLearningRate()
        : static_cast<double>(config_.learning_rate);
    UpdateMetrics([epochs, initial_learning_rate](TrainingMetrics& m) {
        m.total_epochs = epochs;
        m.current_epoch = 0;
        m.last_executed_epoch = 0;
        m.restored_checkpoint_epoch = 0;
        m.restored_checkpoint_step = 0;
        m.checkpoint_used.clear();
        m.active_model_provenance = "run_final_state";
        m.is_training = true;
        m.is_complete = false;
        m.status_message = "Starting training...";
        m.terminal_status.clear();
        m.terminal_reason.clear();
        m.loss_history.clear();
        m.accuracy_history.clear();
        m.val_loss_history.clear();
        m.val_accuracy_history.clear();
        m.has_validation_metrics = false;
        m.optimizer_step_count = 0;
        m.scheduler_step_count = 0;
        m.learning_rate = initial_learning_rate;
        m.learning_rate_history.clear();
        m.has_test_metrics = false;
        m.train_token_accuracy = 0.0f;
        m.val_token_accuracy = 0.0f;
        m.train_entity_f1 = 0.0f;
        m.val_entity_f1 = 0.0f;
        m.test_token_accuracy = 0.0f;
        m.test_entity_f1 = 0.0f;
        m.train_token_count = 0;
        m.val_token_count = 0;
        m.test_token_count = 0;
    });
    CrashRunRecorder::Instance().MarkActiveModelCheckpoint(
        "", 0, 0, "run_final_state");

    // Create batchers - Arrow in-memory, Parquet disk-backed, host-built
    // (external) or sequence. All flow through IBatcher / ISequenceBatcher.
    TrainingBatcherSet modern_batchers;

    // Non-owning IBatcher pointers point at whichever concrete batcher the
    // selected mode owns. Arrow, Parquet, image, audio, and text all share the
    // IBatcher-aware loop; legacy DatasetHandle keeps its older loop.
    IBatcher* active_train_ibatcher = nullptr;
    IBatcher* active_val_ibatcher = nullptr;
    IBatcher* active_test_ibatcher = nullptr;
    BatcherPhase train_batcher_phase = BatcherPhase::Train;
    BatcherPhase val_batcher_phase = BatcherPhase::Val;
    BatcherPhase test_batcher_phase = BatcherPhase::Test;
    ISequenceBatcher* active_sequence_batcher = nullptr;
    // Pair / Triplet Dataset Builder (TOFIX140 A5): one sampler per distinct batcher.
    std::vector<std::unique_ptr<MetricBatchSampler>> metric_samplers;
    // Pair / Retrieval Metrics and Embedding Output read the plain rows.
    IBatcher* metric_eval_train = nullptr;
    IBatcher* metric_eval_val = nullptr;
    IBatcher* metric_eval_test = nullptr;

    size_t num_train_samples = 0;
    size_t num_val_samples = 0;
    size_t num_test_samples = 0;

    if (mode_ == DatasetMode::Arrow) {
        modern_batchers = BuildArrowTrainingBatchers(
            config_, arrow_dataset_, label_column_, batch_size);
        num_train_samples = modern_batchers.num_train_samples;
        active_train_ibatcher = modern_batchers.train;
        active_val_ibatcher = modern_batchers.val;
        active_test_ibatcher = modern_batchers.test;
    } else if (mode_ == DatasetMode::Parquet) {
        modern_batchers = BuildParquetTrainingBatchers(
            config_, parquet_dataset_, label_column_, batch_size);
        num_train_samples = modern_batchers.num_train_samples;
        active_train_ibatcher = modern_batchers.train;
        active_val_ibatcher = modern_batchers.val;
        active_test_ibatcher = modern_batchers.test;
    } else if (mode_ == DatasetMode::External) {
        // External batchers come from the host: built by TrainingManager for
        // image/audio/text datasets, or by the host's factory here on the
        // training thread (DataRegistry datasets, whose setup may compute
        // statistics). The executor only owns the common training loop.
        if (external_batcher_factory_ && !external_batchers_.train) {
            try {
                external_batchers_ = external_batcher_factory_(config_, batch_size);
            } catch (const std::exception& e) {
                if (stop_requested_.load()) {
                    // Stopped while the data was being prepared: cancelled, not failed.
                    spdlog::info("TrainingExecutor: stopped while preparing the data");
                    cancel_run("Training cancelled while preparing the data");
                    return;
                }
                spdlog::error("TrainingExecutor: preparing the dataset batchers failed: {}", e.what());
                fail_run(std::string("dataset_batcher_setup_failed: ") + e.what());
                return;
            }
        }
        spdlog::info("TrainingExecutor: Using external batcher for training "
                     "(batch_size={}, num_workers={}, {} samples)",
                     batch_size, config_.num_workers,
                     external_batchers_.train ? external_batchers_.train->GetNumSamples() : 0);

        if (!external_batchers_.train) {
            spdlog::error("TrainingExecutor: external batcher mode but no Train batcher");
            fail_run("missing_external_train_batcher");
            return;
        }

        active_train_ibatcher = external_batchers_.train.get();
        active_val_ibatcher = external_batchers_.dev
            ? external_batchers_.dev.get() : active_train_ibatcher;
        active_test_ibatcher = external_batchers_.test.get();
        train_batcher_phase = external_batchers_.train_phase;
        val_batcher_phase = external_batchers_.dev
            ? external_batchers_.dev_phase : BatcherPhase::Val;
        test_batcher_phase = external_batchers_.test_phase;
    } else if (mode_ == DatasetMode::SequenceExternal) {
        spdlog::info("TrainingExecutor: Using external sequence batcher for "
                     "token tagging ({} samples, {} batches)",
                     sequence_batcher_ ? sequence_batcher_->GetNumSamples() : 0,
                     sequence_batcher_ ? sequence_batcher_->GetNumBatches() : 0);

        if (!sequence_batcher_) {
            spdlog::error("TrainingExecutor: sequence mode but no sequence batcher");
            fail_run("missing_sequence_batcher");
            return;
        }

        num_train_samples = sequence_batcher_->GetNumSamples();
        active_sequence_batcher = sequence_batcher_.get();
    } else {
        spdlog::error("TrainingExecutor: no batcher for this dataset mode");
        fail_run("unsupported_dataset_mode");
        return;
    }

    // class_weight=balanced, for every kind of data: from the Train part's
    // class counts, now that the batchers exist; the loss is rebuilt with the
    // weights. When the counts cannot be had, the run stops with the reason
    // instead of training unweighted (TOFIX223 0.16).
    if (IsBalancedClassWeightRequest(config_)) {
        try {
            ResolveBalancedClassWeights(config_, active_train_ibatcher);
            loss_ = BuildLossFromConfig(config_);
        } catch (const MissingValuesError& e) {
            // Counting the classes met the missing values first: the run
            // stops with that refusal and its columns, as at the first batch.
            keep_missing_columns(e);
            fail_run(errors::FormatError(errors::Training::TrainingExecutionFailed, "Training failed", e.what()));
            spdlog::error("TrainingExecutor: {}", e.what());
            return;
        } catch (const std::exception& e) {
            spdlog::error("TrainingExecutor: {}", e.what());
            fail_run(std::string("class_weight_failed: ") + e.what());
            return;
        }
    }

    // Layer snapshots on items by number (6.1c): from the batchers built
    // here, before any metric sampler wraps them.
    if (layer_snapshot_schedule_) snapshot_run_record_ = {};
    if (layer_snapshot_schedule_ && layer_snapshot_schedule_->source_count > 0) {
        auto& schedule = *layer_snapshot_schedule_;
        std::optional<Batch> items;
        std::string off;
        for (IBatcher* source : {active_val_ibatcher, active_train_ibatcher, active_test_ibatcher}) {
            if (!source || items || !off.empty()) continue;
            try {
                items = GetSourceSampleRange(*source, schedule.source_index, schedule.source_count);
            } catch (const std::exception& e) {
                off = "item " + std::to_string(schedule.source_index) + " is not in the data (" + e.what() + ")";
            }
        }
        if (off.empty() && !items) off = "this data's batchers cannot reach an item by number";
        if (off.empty() && items->data.NumElements() == 0) off = "this data's batches carry sparse (CSR) features";
        if (off.empty()) {
            schedule.features = items->data;
            schedule.labels = items->labels;
            // The items' names and classes, saved with the run's epochs.
            for (IBatcher* source : {active_val_ibatcher, active_train_ibatcher, active_test_ibatcher}) {
                if (!source || !snapshot_run_record_.class_names.empty() || !snapshot_run_record_.item_names.empty())
                    continue;
                for (size_t i = 0; i < schedule.source_count; ++i)
                    snapshot_run_record_.item_names.push_back(source->SourceSampleName(schedule.source_index + i));
                if (std::all_of(snapshot_run_record_.item_names.begin(), snapshot_run_record_.item_names.end(),
                                [](const std::string& n) { return n.empty(); }))
                    snapshot_run_record_.item_names.clear();
                snapshot_run_record_.class_names = source->ClassNames();
            }
        } else {
            spdlog::warn("TrainingExecutor: layer snapshots are off: {}", off);
            layer_snapshot_schedule_.reset();
        }
    }
    // The snapshot items' labels (a few values: one small read) and how the
    // output reads, saved with the run's epochs too.
    if (layer_snapshot_schedule_) {
        const Tensor& labels = layer_snapshot_schedule_->labels;
        if (labels.NumElements() > 0 && labels.NumElements() <= 4096) {
            const af::array flat = labels.GetRowMajorFlatArray();
            snapshot_run_record_.label_values.resize(static_cast<size_t>(flat.elements()));
            MaterializeArrayFireToHost(flat.as(f32), snapshot_run_record_.label_values.data(),
                                       ArrayFireHostSyncCategory::DebugSampleDump, "TrainingExecutor::SnapshotLabels",
                                       "arrayfire_column_major", "bounded_debug_readback",
                                       "the snapshot items' labels (at most 4096 values)");
            snapshot_run_record_.label_shape = labels.Shape();
        }
        snapshot_run_record_.output_rule = layer_snapshot_schedule_->output_rule;
    }

    if (config_.metric_sampling != MetricSampling::None) {
        // Table batchers hand out class-index labels; the image, audio and
        // text batchers only one-hot to the model width (the embedding size).
        if (mode_ != DatasetMode::Arrow && mode_ != DatasetMode::Parquet) {
            fail_run("The Pair / Triplet Dataset Builder trains on table datasets (Arrow or Parquet) in this version");
            return;
        }
        // The epoch shuffle seed keys the training picks; a batcher never
        // given one (validation, test) keeps this seed, so it scores the same
        // triplets every epoch.
        const auto seed = static_cast<std::uint64_t>(std::max(config_.dataloader_seed, 0));
        const auto wrap = [&](IBatcher* source) -> IBatcher* {
            if (!source) return nullptr;
            metric_samplers.push_back(std::make_unique<MetricBatchSampler>(
                *source, config_.metric_sampling, config_.metric_mining, seed));
            return metric_samplers.back().get();
        };
        IBatcher* const train_source = active_train_ibatcher;
        IBatcher* const val_source = active_val_ibatcher;
        metric_eval_train = train_source;
        if (val_source != train_source) metric_eval_val = val_source;
        if (active_test_ibatcher != train_source && active_test_ibatcher != val_source) {
            metric_eval_test = active_test_ibatcher;
        }
        active_train_ibatcher = wrap(train_source);
        // Keep the executor's aliasing: a validation or test batcher that is
        // the training batcher stays the same object.
        active_val_ibatcher = val_source == train_source ? active_train_ibatcher : wrap(val_source);
        active_test_ibatcher = active_test_ibatcher == train_source ? active_train_ibatcher
                               : active_test_ibatcher == val_source ? active_val_ibatcher
                                                                    : wrap(active_test_ibatcher);
    }

    if (active_train_ibatcher) {
        const bool sparse_projection =
            model_ && model_->SupportsSparseCsrInput();
        active_train_ibatcher->SetSparseFeatureOutput(sparse_projection);
        if (active_val_ibatcher) {
            active_val_ibatcher->SetSparseFeatureOutput(sparse_projection);
        }
        if (active_test_ibatcher) {
            active_test_ibatcher->SetSparseFeatureOutput(sparse_projection);
        }
        spdlog::info(
            "TrainingExecutor: sparse first-projection route {}",
            sparse_projection ? "enabled for compatible batchers"
                              : "disabled; using dense batch compatibility");
    }

    if (mode_ == DatasetMode::SequenceExternal && active_sequence_batcher) {
        active_sequence_batcher->SetPhase(BatcherPhase::Train);
        num_train_samples = active_sequence_batcher->GetNumSamples();
        active_sequence_batcher->SetPhase(BatcherPhase::Val);
        num_val_samples = active_sequence_batcher->GetNumSamples();
        if (active_sequence_batcher->HasPhase(BatcherPhase::Test)) {
            active_sequence_batcher->SetPhase(BatcherPhase::Test);
            num_test_samples = active_sequence_batcher->GetNumSamples();
        }
        active_sequence_batcher->SetPhase(BatcherPhase::Train);
    } else if (active_train_ibatcher) {
        active_train_ibatcher->SetPhase(train_batcher_phase);
        num_train_samples = active_train_ibatcher->GetNumSamples();

        if (active_val_ibatcher) {
            active_val_ibatcher->SetPhase(val_batcher_phase);
            num_val_samples = active_val_ibatcher->GetNumSamples();
            active_val_ibatcher->SetPhase(train_batcher_phase);
        }

        if (active_test_ibatcher) {
            active_test_ibatcher->SetPhase(test_batcher_phase);
            num_test_samples = active_test_ibatcher->GetNumSamples();
            active_test_ibatcher->SetPhase(train_batcher_phase);
        }

        active_train_ibatcher->SetPhase(train_batcher_phase);
    }

    UpdateMetrics([num_train_samples, num_val_samples, num_test_samples](
                      TrainingMetrics& m) {
        m.train_sample_count = num_train_samples;
        m.val_sample_count = num_val_samples;
        m.test_sample_count = num_test_samples;
    });
    FinalizePartitionManifest(
        config_.dataset_roles,
        static_cast<int64_t>(num_train_samples),
        static_cast<int64_t>(num_val_samples),
        static_cast<int64_t>(num_test_samples));

    spdlog::info("TrainingExecutor: Starting training for {} epochs, batch_size={}, samples={}",
                 epochs, batch_size, num_train_samples);

    spdlog::debug("TrainingExecutor: Step 1 - Notifying plugin hooks");
    // Notify plugin hooks: training start
    {
        hook_total_epochs_ = epochs;
        cyxwiz::plugin::TrainingContext ctx;
        ctx.total_epochs = epochs;
        ctx.learning_rate = optimizer_
            ? static_cast<float>(optimizer_->GetLearningRate())
            : config_.learning_rate;
        cyxwiz::plugin::PluginTrainingHookManager::Instance().NotifyTrainingStart(ctx);
    }

    spdlog::debug("TrainingExecutor: Step 2 - Setting model to training mode");
    // Set model to training mode
    model_->SetTraining(true);

    spdlog::debug("TrainingExecutor: Step 3 - Entering training loop");
    CrashRunRecorder::Instance().UpdateSampleCount(num_train_samples);
    BackendDebugHooks::SetDebugEventCallback([](const std::string& source,
                                                const std::string& message) {
        if (source == "ModelForward" || source == "ModelBackward") {
            // Per-layer timing: aggregated, not an event per layer per step
            // (an event carries a memory snapshot). TOFIX118 P8.
            const auto field = [&message](const char* key) {
                const std::string tag = std::string(key) + "=";
                const auto at = message.find(tag);
                if (at == std::string::npos) return std::string();
                const auto begin = at + tag.size();
                return message.substr(begin, message.find(' ', begin) - begin);
            };
            std::string index = field("layer");
            if (index.size() < 2) index.insert(0, 2 - index.size(), '0');
            TrainingTraceCollector::Instance().RecordNamedTiming(
                source + " " + index + " " + field("name"),
                static_cast<float>(std::atof(field("duration_ms").c_str())));
        } else if (source == "ModelSpan") {
            const auto name_at = message.find("name=");
            const auto duration_at = message.find(" duration_ms=");
            if (name_at != std::string::npos && duration_at != std::string::npos) {
                TrainingTraceCollector::Instance().RecordNamedTiming(
                    "ModelSpan " + message.substr(name_at + 5, duration_at - name_at - 5),
                    static_cast<float>(std::atof(message.c_str() + duration_at + 13)));
            }
        } else if (source.rfind("Model", 0) == 0) {
            TrainingTraceCollector::Instance().RecordRuntimeEvent(source, message);
        } else {
            CrashRunRecorder::Instance().MarkBackendEvent(source, message);
            TrainingTraceCollector::Instance().RecordRuntimeWarning(source, message);
        }
    });
    const auto last_run = CrashRunRecorder::LoadLastRun();
    const auto trace_snapshot = TrainingTraceCollector::Instance().Snapshot();
    if (!trace_snapshot.available || trace_snapshot.status != "running") {
        TrainingTraceCollector::Instance().StartRun(
            last_run ? last_run->run_id : "training-run");
    } else {
        TrainingTraceCollector::Instance().RecordRuntimeEvent(
            "TrainingLoop",
            "Training loop attached to existing setup trace");
    }
    ReportPinMemoryTransferStatus(config_);
    {
        std::lock_guard<std::mutex> lock(layer_snapshots_mutex_);
        layer_snapshots_.clear();
    }
    snapshot_run_record_.epochs.clear();
    gradient_accumulator_.clear();
    gradient_accumulated_batches_ = 0;
    gradient_accumulation_weight_ = 0.0f;
    gradient_accumulation_device_weight_ = Tensor();
    gradient_accumulation_device_weight_initialized_ = false;
    joint_adam_ = AdamRoute{};
    pending_grad_norm_.reset();

    std::unique_ptr<CheckpointManager> checkpoint_manager;
    std::optional<TrainingSchedulerResumeState> best_scheduler_state;
    float best_val_loss = std::numeric_limits<float>::infinity();
    int epochs_without_improvement = 0;
    const int early_stopping_patience = std::max(0, config_.early_stopping_patience);
    const bool save_best_checkpoint = config_.save_best_checkpoint;
    const int validation_freq = std::max(1, config_.validation_freq);
    const int log_interval = std::max(0, config_.log_interval);
    spdlog::info("TrainingExecutor: DataLoader runtime policy validation_freq={} epoch(s), metric_report_interval={} batch(es), seed={}, grad_accum_steps={}",
                 validation_freq, log_interval, config_.dataloader_seed,
                 training_contract::ClampGradientAccumulationSteps(
                     config_.grad_accum_steps));
    const std::string reporting_cadence = log_interval > 0
        ? fmt::format(
              "Metrics are sampled on batch 1, every {} batches, and the final batch "
              "(language-model training accuracy is measured on those batches).",
              log_interval)
        : "Metrics are sampled on the first and final batch "
          "(language-model training accuracy is measured on those batches).";
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "TrainingExecutor.ReportingCadence",
        reporting_cadence);
    std::string terminal_status;
    std::string terminal_reason;

    // No folder given (no project open): the user's no-project folder, never
    // the working folder (an installed Engine's base is read-only).
    std::filesystem::path checkpoint_root = config_.checkpoint_dir.empty()
        ? RequireNoProjectRunDir("checkpoints")
        : std::filesystem::path(config_.checkpoint_dir);
    checkpoint_root /= last_run ? last_run->run_id : "training-run";
    checkpoint_manager = std::make_unique<CheckpointManager>(checkpoint_root.string());

    // Warm start (TOFIX143): a new run that begins from another run's weights.
    // Unlike resume, the optimizer, schedule, data order and epochs start fresh.
    const std::string& tokenizer_artifact = config_.sequence_batch.tokenizer_vocabulary_artifact;
    const std::string tokenizer_sha256 = tokenizer_artifact.empty()
        ? std::string{} : Utilities::HashText(tokenizer_artifact, "sha256").sha256_hash;
    std::string initialized_from;
    if (!config_.initialize_from_checkpoint.empty()) {
        if (!resume_from_.empty()) {
            fail_run("warm_start_failed: a run either resumes a checkpoint or starts from one, not both");
            return;
        }
        // Any executable model: a layer stack or a graph with branches.
        const std::filesystem::path source = std::filesystem::absolute(config_.initialize_from_checkpoint);
        std::string warm_error;
        const auto loaded = LoadWarmStartCheckpoint(source, *model_, tokenizer_sha256, warm_error);
        if (!loaded) {
            fail_run("warm_start_failed: " + warm_error);
            return;
        }
        initialized_from = source.lexically_normal().string();
        UpdateMetrics([&](TrainingMetrics& m) { m.initialized_from = initialized_from; });
        spdlog::info("TrainingExecutor: initialized model weights from {} (source epoch {}, val_loss {}); "
                     "optimizer, schedule and epochs start fresh", initialized_from, loaded->epoch, loaded->val_loss);
        TrainingTraceCollector::Instance().RecordRuntimeEvent("WarmStart", initialized_from);
    }
    // A published weight file: matched by node name; layers without fitting
    // weights start fresh. Optimizer, schedule, data order and epochs start fresh.
    if (!config_.initialize_from_weights_file.empty()) {
        if (!resume_from_.empty() || !config_.initialize_from_checkpoint.empty()) {
            fail_run("weights_file_failed: a run starts from a weights file, starts from a checkpoint or resumes "
                     "one; choose one");
            return;
        }
        const std::filesystem::path source = std::filesystem::absolute(config_.initialize_from_weights_file);
        weight_match::Report report;
        std::string weights_error;
        if (!StartFromWeightsFile(source, *model_, module_provenance_, report, weights_error)) {
            fail_run("weights_file_failed: " + source.filename().string() + ": " + weights_error);
            return;
        }
        initialized_from = source.lexically_normal().string();
        const std::string summary = report.Summary();
        UpdateMetrics([&](TrainingMetrics& m) { m.initialized_from = initialized_from; });
        spdlog::info("TrainingExecutor: started from {} ({}): {}; optimizer, schedule and epochs start fresh",
                     source.filename().string(), report.format, summary);
        for (const auto& row : report.layers) {
            if (!row.loaded) spdlog::debug("TrainingExecutor: {} ({}) starts fresh: {}", row.node_name, row.type_label, row.reason);
        }
        TrainingTraceCollector::Instance().RecordRuntimeEvent("WeightsFile", initialized_from + ": " + summary);
    }
    checkpoint_manager->SetProvenance(tokenizer_sha256,
                                      static_cast<int>(config_.sequence_batch.enabled ? config_.input_size : 0),
                                      initialized_from);
    checkpoint_manager->SetTokenizer(CheckpointTokenizerFromConfig(config_));
    CheckpointDataSplit split;
    split.known = true;
    split.train = config_.train_ratio;
    split.val = config_.val_ratio;
    split.test = config_.test_ratio;
    split.stratified = config_.stratified;
    split.seed = config_.split_seed;
    split.excluded_files = config_.image_excluded_files;
    checkpoint_manager->SetDataSplit(std::move(split));

    generation_preview_.reset();
    generation_preview_checkpoints_ = nullptr;
    last_generation_preview_step_ = -1;
    if (config_.generation_preview.enabled) {
        if (!config_.sequence_batch.create_causal_lm_targets || !model_->AsSequentialModel())
            throw std::invalid_argument("Generation previews require a causal SequentialModel");
        generation_preview_ = std::make_unique<TrainingGenerationPreview>(
            config_.generation_preview, config_.output_size);
        generation_preview_dir_ = checkpoint_root / "generation_previews";
        generation_preview_run_id_ = training_run_id;
        generation_preview_checkpoints_ = checkpoint_manager.get();
    }
    // The checkpoint manager is local to this call.
    struct GenerationPreviewRelease {
        TrainingExecutor& executor;
        ~GenerationPreviewRelease() {
            executor.generation_preview_.reset();
            executor.generation_preview_checkpoints_ = nullptr;
        }
    } generation_preview_release{*this};

    // Resume (TOFIX118 P4e): restore the checkpoint into the model and
    // optimizer just built, and continue at the epoch after it.
    int start_epoch = 1;
    const int run_model_seed = GetMetrics().randomness.model_seed;
    resume_total_epochs_ = epochs;
    resume_model_seed_ = run_model_seed;
    resume_best_val_loss_ = best_val_loss;
    resume_epochs_without_improvement_ = epochs_without_improvement;
    pending_epoch_resume_.reset();
    last_mid_epoch_checkpoint_step_ = -1;
    if (!resume_from_.empty()) {
        TrainingResumeRuntime restored;
        TrainingResumeIdentity checkpoint_identity;
        std::string resume_error;
        if (!LoadTrainingResumeCheckpoint(resume_from_, *model_, *optimizer_, restored, checkpoint_identity,
                                          resume_error)) {
            fail_run("resume_failed: " + resume_error);
            return;
        }
        if (!resume_identity_.graph_fingerprint.empty() && checkpoint_identity.graph_fingerprint != "unrecorded" &&
            checkpoint_identity.graph_fingerprint != resume_identity_.graph_fingerprint) {
            fail_run("resume_failed: the checkpoint belongs to a different graph");
            return;
        }
        if (scheduler_controller_) {
            // Attached at build (a scheduler node or one set on the executor):
            // continue from the checkpoint's scheduler state.
            std::string scheduler_error;
            if (!restored.scheduler) {
                fail_run("resume_failed: the checkpoint has no scheduler state, but this run has a scheduler");
                return;
            }
            if (!scheduler_controller_->Restore(*restored.scheduler, scheduler_error)) {
                fail_run("resume_failed: the scheduler state does not match this run's scheduler: " +
                         scheduler_error);
                return;
            }
            const double resumed_lr = scheduler_controller_->GetScheduler()->GetLR();
            UpdateMetrics([resumed_lr](TrainingMetrics& m) { m.learning_rate = resumed_lr; });
        } else {
            graph_schedule_resume_ = restored.scheduler;
        }
        start_epoch = restored.completed_epoch + 1;
        if (restored.in_epoch) {
            if (mode_ != DatasetMode::SequenceExternal) {
                fail_run("resume_failed: a checkpoint taken inside an epoch needs the sequence data path");
                return;
            }
            start_epoch = restored.in_epoch->epoch;
            pending_epoch_resume_ = restored.in_epoch;
        }
        best_val_loss = restored.best_val_loss_set ? restored.best_val_loss : std::numeric_limits<float>::infinity();
        epochs_without_improvement = restored.epochs_without_improvement;
        resume_best_val_loss_ = best_val_loss;
        resume_epochs_without_improvement_ = epochs_without_improvement;
        const bool exact = restored.model_seed >= 0 && restored.model_seed == run_model_seed &&
                           restored.data_order_exact;
        UpdateMetrics([&](TrainingMetrics& m) {
            m.loss_history = restored.loss_history;
            m.accuracy_history = restored.accuracy_history;
            m.mae_history = restored.mae_history;
            m.rmse_history = restored.rmse_history;
            m.val_loss_history = restored.val_loss_history;
            m.val_accuracy_history = restored.val_accuracy_history;
            m.val_mae_history = restored.val_mae_history;
            m.val_rmse_history = restored.val_rmse_history;
            m.learning_rate_history = restored.learning_rate_history;
            m.optimizer_step_count = restored.optimizer_step_count;
            m.scheduler_step_count = restored.scheduler_step_count;
            m.last_executed_epoch = restored.completed_epoch;
            m.current_epoch = restored.completed_epoch;
            m.resumed_after_epoch = restored.completed_epoch;
            m.resume_exact = exact;
            m.last_resume_checkpoint = resume_from_.string();
        });
        spdlog::info("TrainingExecutor: resumed from {} after epoch {} ({})", resume_from_.string(),
                     restored.completed_epoch, exact ? "exact" : "not exact: unseeded run or unseeded data order");
        TrainingTraceCollector::Instance().RecordRuntimeEvent(
            "Resume", resume_from_.string() + "; completed_epoch=" + std::to_string(restored.completed_epoch));
    }

    if (generation_preview_ && config_.generation_preview.baseline && start_epoch == 1) {
        GenerationPreviewPoint point;
        point.kind = "baseline";
        point.total_epochs = epochs;
        RunGenerationPreview(point);
    }

    // Training loop
    const bool regression_metrics = UsesRegressionMetrics(config_);
    for (int epoch = start_epoch; epoch <= epochs; ++epoch) {
        spdlog::debug("TrainingExecutor: Epoch {} starting", epoch);
        if (ShouldStop()) break;
        // Check plugin early stopping
        {
            cyxwiz::plugin::TrainingContext stop_ctx;
            stop_ctx.current_epoch = epoch;
            stop_ctx.total_epochs = epochs;
            stop_ctx.learning_rate = optimizer_
                ? static_cast<float>(optimizer_->GetLearningRate())
                : config_.learning_rate;
            if (cyxwiz::plugin::PluginTrainingHookManager::Instance().ShouldStopEarly(stop_ctx)) {
                spdlog::info("TrainingExecutor: Plugin requested early stop");
                terminal_status = "early_stopped";
                terminal_reason = "plugin_requested_early_stop";
                UpdateMetrics([&](TrainingMetrics& m) {
                    m.terminal_status = terminal_status;
                    m.terminal_reason = terminal_reason;
                    m.status_message = "Early stopping: plugin requested stop";
                });
                break;
            }
        }
        if (!WaitWhilePaused()) break;

        // Each epoch's randomness and data order come from (run seed, epoch)
        // alone, so a run resumed at this epoch replays it (TOFIX118 P4e).
        if (run_model_seed >= 0) {
            SeedCurrentArrayFireRandomEngine(TrainingEpochSeed(static_cast<std::uint64_t>(run_model_seed), epoch));
        }
        {
            bool seeded = config_.dataloader_seed >= 0;
            if (seeded) {
                const auto shuffle_seed = TrainingEpochSeed(static_cast<std::uint64_t>(config_.dataloader_seed), epoch);
                if (mode_ == DatasetMode::SequenceExternal && active_sequence_batcher) {
                    seeded = active_sequence_batcher->SetEpochShuffleSeed(shuffle_seed);
                } else if (active_train_ibatcher) {
                    seeded = active_train_ibatcher->SetEpochShuffleSeed(shuffle_seed);
                }
            }
            data_order_exact_ = data_order_exact_ && seeded;
        }

        auto epoch_start = std::chrono::steady_clock::now();

        UpdateMetrics([epoch](TrainingMetrics& m) {
            m.current_epoch = epoch;
            m.status_message = "Training epoch " + std::to_string(epoch) + "...";
        });

        // Notify plugin hooks: epoch start
        {
            cyxwiz::plugin::TrainingContext ctx;
            ctx.current_epoch = epoch;
            ctx.total_epochs = epochs;
            ctx.learning_rate = optimizer_
                ? static_cast<float>(optimizer_->GetLearningRate())
                : config_.learning_rate;
            cyxwiz::plugin::PluginTrainingHookManager::Instance().NotifyEpochStart(ctx);
        }

        spdlog::debug("TrainingExecutor: About to call RunTrainingEpoch");
        // Run training epoch - dispatch by dataset mode. Sequence batchers
        // use the sequence loop; every other mode is an IBatcher.
        if (mode_ == DatasetMode::SequenceExternal &&
                   active_sequence_batcher) {
            RunTrainingEpochSequence(*active_sequence_batcher, epoch, batch_cb);
        } else if (active_train_ibatcher) {
            RunTrainingEpochArrow(*active_train_ibatcher, epoch, batch_cb);
        }

        if (ShouldStop()) break;

        // Run validation (eval mode).
        //
        // For image/audio batchers, active_train_ibatcher and
        // active_val_ibatcher point to the *same* instance - the batcher
        // holds both train_indices_ and val_indices_ internally and switches
        // between them via SetPhase. Without SetPhase(Val) the val pass
        // would iterate the training indices, producing bogus "perfect val"
        // metrics (this was the source of the suspicious 100% val acc).
        // For Arrow/Parquet/legacy paths these are separate instances so
        // SetPhase is a no-op on the default IBatcher impl.
        const bool should_validate_this_epoch =
            !range_test_ && ShouldRunValidationEpoch(config_, epoch, epochs);
        bool validation_ran_this_epoch = false;
        if (should_validate_this_epoch) {
            model_->SetTraining(false);
        }
        // Dead units: the ReLUs' outputs on the validation pass (layer stacks).
        SequentialModel* observed = health_ && should_validate_this_epoch ? model_->AsSequentialModel() : nullptr;
        if (observed) {
            TrainingHealthRecorder* recorder = health_.get();
            observed->SetForwardObserver([recorder](size_t index, const Module& module, const Tensor& output) {
                recorder->OnValidationOutput(index, module, output);
            });
        }
        if (should_validate_this_epoch &&
                   mode_ == DatasetMode::SequenceExternal &&
                   active_sequence_batcher) {
            active_sequence_batcher->SetPhase(BatcherPhase::Val);
            validation_ran_this_epoch = RunValidationSequence(*active_sequence_batcher);
            active_sequence_batcher->SetPhase(BatcherPhase::Train);
        } else if (should_validate_this_epoch && active_val_ibatcher && num_val_samples > 0) {
            // Not without a validation part (an image Data Split at 0.9 / 0 /
            // 0.1): it scored 0 samples and gave early stopping metrics of 0.
            active_val_ibatcher->SetPhase(val_batcher_phase);
            try {
                RunValidationArrow(*active_val_ibatcher);
            } catch (MissingValuesError& e) {
                if (supplied_role_input(config_.dataset_roles.dev)) e.SetSuppliedRole("Validation");
                throw;
            }
            active_val_ibatcher->SetPhase(train_batcher_phase);
            validation_ran_this_epoch = true;
            if ((config_.pair_metrics || config_.retrieval_metrics) && metric_eval_val) {
                metric_eval_val->SetPhase(val_batcher_phase);
                const MetricEvaluation evaluation = EvaluateMetricLearning(
                    *metric_eval_val, [this](const Batch& batch) { return ForwardBatch(batch); },
                    MetricEvaluationSpecFor(config_));
                metric_eval_val->SetPhase(train_batcher_phase);
                spdlog::info("Epoch {} validation: {}", epoch, DescribeMetricEvaluation(evaluation));
                UpdateMetrics([&evaluation](TrainingMetrics& m) {
                    m.val_pair_metrics = evaluation.pair;
                    m.val_retrieval_metrics = evaluation.retrieval;
                });
            }
        } else if (!should_validate_this_epoch) {
            spdlog::debug("TrainingExecutor: Skipping validation at epoch {} (validation_freq={})",
                          epoch, validation_freq);
        }
        if (should_validate_this_epoch) {
            model_->SetTraining(true);
        }

        auto epoch_end = std::chrono::steady_clock::now();
        float epoch_time = std::chrono::duration<float>(epoch_end - epoch_start).count();

        if (observed) observed->SetForwardObserver({});
        if (health_) {
            // Frozen layers get no gradients: judged, they would read as vanishing.
            EpochHealth epoch_health = health_->EndEpoch(epoch, model_->GetTrainableParameters());
            if (!validation_ran_this_epoch) epoch_health.relus.clear();
            UpdateMetrics([&epoch_health](TrainingMetrics& m) { m.health.epochs.push_back(std::move(epoch_health)); });
        }

        // Get current metrics for callback
        TrainingMetrics current = GetMetrics();

        // Compute samples per second
        float samples_per_sec = static_cast<float>(num_train_samples) / epoch_time;

        // Update history
        UpdateMetrics([&](TrainingMetrics& m) {
            m.last_executed_epoch = epoch;
            m.epoch_time_seconds = epoch_time;
            m.samples_per_second = samples_per_sec;
            m.loss_history.push_back(m.train_loss);
            if (regression_metrics) {
                m.mae_history.push_back(m.train_mae);
                m.rmse_history.push_back(m.train_rmse);
            } else {
                m.accuracy_history.push_back(m.train_accuracy);
            }
            if (validation_ran_this_epoch) {
                m.val_loss_history.push_back(m.val_loss);
                if (regression_metrics) {
                    m.val_mae_history.push_back(m.val_mae);
                    m.val_rmse_history.push_back(m.val_rmse);
                } else {
                    m.val_accuracy_history.push_back(m.val_accuracy);
                }
            }
        });
        CrashRunRecorder::Instance().UpdateLastExecutedEpoch(epoch);

        if (scheduler_controller_) {
            const std::optional<float> scheduler_validation_loss =
                validation_ran_this_epoch &&
                        current.val_sample_count > 0 &&
                        std::isfinite(current.val_loss)
                    ? std::optional<float>(current.val_loss)
                    : std::nullopt;
            ApplySchedulerAdvance(
                scheduler_controller_->OnEpochCompleted(
                    scheduler_validation_loss));
            current = GetMetrics();
        }

        // Epoch callback
        if (epoch_cb) {
            epoch_cb(epoch, current.train_loss, current.train_accuracy,
                     validation_ran_this_epoch ? current.val_loss : -1.0f,
                     validation_ran_this_epoch ? current.val_accuracy : -1.0f,
                     epoch_time);
        }

        if (validation_ran_this_epoch && regression_metrics) {
            spdlog::info(
                "Epoch {}/{}: loss={:.4f}, mae={:.4f}, rmse={:.4f}, "
                "val_loss={:.4f}, val_mae={:.4f}, val_rmse={:.4f} "
                "({:.1f}s, {:.0f} samples/sec)",
                epoch, epochs, current.train_loss, current.train_mae,
                current.train_rmse, current.val_loss, current.val_mae,
                current.val_rmse, epoch_time, samples_per_sec);
            TrainingTraceCollector::Instance().RecordValidationMetrics(
                epoch, current.train_loss, 0.0f, current.val_loss, 0.0f,
                epoch_time * 1000.0f);
        } else if (validation_ran_this_epoch) {
            spdlog::info("Epoch {}/{}: loss={:.4f}, acc={:.2f}%, val_loss={:.4f}, val_acc={:.2f}% ({:.1f}s, {:.0f} samples/sec)",
                         epoch, epochs, current.train_loss, current.train_accuracy * 100,
                         current.val_loss, current.val_accuracy * 100, epoch_time, samples_per_sec);
            TrainingTraceCollector::Instance().RecordValidationMetrics(
                epoch,
                current.train_loss,
                current.train_accuracy,
                current.val_loss,
                current.val_accuracy,
                epoch_time * 1000.0f);
        } else if (regression_metrics) {
            spdlog::info(
                "Epoch {}/{}: loss={:.4f}, mae={:.4f}, rmse={:.4f}, "
                "validation skipped (validation_freq={}) "
                "({:.1f}s, {:.0f} samples/sec)",
                epoch, epochs, current.train_loss, current.train_mae,
                current.train_rmse, validation_freq, epoch_time,
                samples_per_sec);
        } else {
            spdlog::info("Epoch {}/{}: loss={:.4f}, acc={:.2f}%, validation skipped (validation_freq={}) ({:.1f}s, {:.0f} samples/sec)",
                         epoch, epochs, current.train_loss, current.train_accuracy * 100,
                         validation_freq, epoch_time, samples_per_sec);
        }

        bool stop_after_epoch = false;
        if (validation_ran_this_epoch && std::isfinite(current.val_loss)) {
            if (current.val_loss < best_val_loss) {
                best_val_loss = current.val_loss;
                epochs_without_improvement = 0;
                if (checkpoint_manager && save_best_checkpoint) {
                    // The checkpoint's provenance: how the run computed up to here
                    checkpoint_manager->SetComputePath(ComputePathRecordJson(compute_record(false)).dump());
                    // Any model: a checkpoint holds its parameter map (a graph
                    // with branches too, TOFIX157).
                    if (checkpoint_manager->SaveBestModel(
                            *model_,
                            optimizer_.get(),
                            current,
                            current.val_loss)) {
                        if (scheduler_controller_) {
                            TrainingSchedulerResumeState scheduler_state;
                            std::string scheduler_error;
                            if (!scheduler_controller_->ExportResumeState(
                                    scheduler_state,
                                    scheduler_error)) {
                                throw std::runtime_error(
                                    "TrainingExecutor: best checkpoint "
                                    "scheduler state export failed: " +
                                    scheduler_error);
                            }
                            best_scheduler_state =
                                std::move(scheduler_state);
                        }
                        TrainingTraceCollector::Instance()
                            .RecordCheckpointSaved(
                                epoch,
                                checkpoint_manager->GetBestCheckpoint(),
                                current.val_loss,
                                current.val_accuracy,
                                true);
                        spdlog::info(
                            "TrainingExecutor: Best validation checkpoint saved at epoch {} (val_loss={:.4f})",
                            epoch,
                            current.val_loss);
                    }
                }
            } else {
                ++epochs_without_improvement;
                spdlog::info("TrainingExecutor: No validation improvement for {} epoch(s) (best val_loss={:.4f})",
                             epochs_without_improvement, best_val_loss);
                if (early_stopping_patience > 0 &&
                    epochs_without_improvement >= early_stopping_patience) {
                    spdlog::info("TrainingExecutor: Early stopping after {} non-improving epoch(s) (patience={})",
                                 epochs_without_improvement, early_stopping_patience);
                    terminal_status = "early_stopped";
                    terminal_reason =
                        "validation_loss_plateau_patience_" +
                        std::to_string(early_stopping_patience);
                    UpdateMetrics([&](TrainingMetrics& m) {
                        m.terminal_status = terminal_status;
                        m.terminal_reason = terminal_reason;
                        m.status_message = "Early stopping: validation loss plateaued";
                    });
                    stop_after_epoch = true;
                }
            }
        }

        // An early stop makes this the last epoch for "after the last epoch".
        if (generation_preview_ &&
            ShouldRunPreviewAfterEpoch(config_.generation_preview, epoch, stop_after_epoch ? epoch : epochs)) {
            GenerationPreviewPoint point;
            point.kind = "epoch";
            point.epoch = epoch;
            point.total_epochs = epochs;
            point.step = GetMetrics().optimizer_step_count;
            if (validation_ran_this_epoch) point.validation_loss = current.val_loss;
            if (!RunGenerationPreview(point)) break;
        }

        if (layer_snapshot_schedule_) {
            const TrainingMetrics m = GetMetrics();
            TrainingEpochRecord record;
            record.epoch = epoch;
            record.train_loss = m.train_loss;
            record.train_metric = regression_metrics ? m.train_mae : m.train_accuracy;
            if (validation_ran_this_epoch) {
                record.val_loss = m.val_loss;
                record.val_metric = regression_metrics ? m.val_mae : m.val_accuracy;
            }
            snapshot_run_record_.run_id = training_run_id;
            snapshot_run_record_.graph_name = layer_snapshot_schedule_->graph_name;
            snapshot_run_record_.total_epochs = epochs;
            snapshot_run_record_.regression = regression_metrics;
            snapshot_run_record_.epochs.push_back(record);
            if (epoch % std::max(1, layer_snapshot_schedule_->every_epochs) == 0 || epoch == epochs ||
                stop_after_epoch)
                TakeLayerSnapshot(epoch, training_run_id);
        }

        // Notify plugin hooks: epoch end
        {
            cyxwiz::plugin::TrainingContext ctx;
            ctx.current_epoch = epoch;
            ctx.total_epochs = epochs;
            ctx.train_loss = current.train_loss;
            ctx.train_accuracy = current.train_accuracy;
            ctx.val_loss = validation_ran_this_epoch
                ? current.val_loss
                : -1.0f;
            ctx.val_accuracy = validation_ran_this_epoch
                ? current.val_accuracy
                : -1.0f;
            ctx.learning_rate = optimizer_
                ? static_cast<float>(optimizer_->GetLearningRate())
                : config_.learning_rate;
            cyxwiz::plugin::PluginTrainingHookManager::Instance().NotifyEpochEnd(ctx);
        }

        if (stop_after_epoch) {
            break;
        }

        // Resume checkpoint at the epoch boundary (TOFIX118 P4e). A failed
        // save is reported, not fatal: training continues.
        resume_best_val_loss_ = best_val_loss;
        resume_epochs_without_improvement_ = epochs_without_improvement;
        if (!resume_root_.empty() && !ShouldStop()) {
            SaveResumeCheckpoint(epoch, std::nullopt);
        }

        // Reset batchers for next epoch
        {
            if (mode_ == DatasetMode::SequenceExternal &&
                active_sequence_batcher) {
                active_sequence_batcher->Reset();
            } else {
                // Batch coverage (TOFIX140 A5): the training sampler is the
                // first one; rows whose class had no partner in their batch
                // taught nothing this epoch.
                if (!metric_samplers.empty() && metric_samplers.front()->RowsLeftOut() > 0) {
                    const auto& sampler = *metric_samplers.front();
                    spdlog::warn(
                        "Epoch {}: {} of {} rows ({:.1f}%) had no partner in their batch (their class had no other "
                        "row, or no other class was in the batch) and were left out; raise the Data Loader batch "
                        "size so each batch holds several rows of each class",
                        epoch, sampler.RowsLeftOut(), sampler.RowsSeen(),
                        100.0 * static_cast<double>(sampler.RowsLeftOut()) /
                            static_cast<double>(std::max<size_t>(sampler.RowsSeen(), 1)));
                }
                // The Train batcher is reset at the start of the next epoch
                // (RunTrainingEpochArrow), with that epoch's seed.
                if (active_val_ibatcher != active_train_ibatcher) {
                    active_val_ibatcher->Reset();
                }
                if (active_test_ibatcher &&
                    active_test_ibatcher != active_train_ibatcher &&
                    active_test_ibatcher != active_val_ibatcher) {
                    active_test_ibatcher->Reset();
                }
            }
        }
    }

    // A run stopped between reported batches ends with its last step's norm
    PublishGradNorm();
    TrainingMetrics final_metrics = GetMetrics();

    // Mark complete
    if (terminal_status.empty()) {
        terminal_status = stop_requested_.load() ? "cancelled" : "completed";
        terminal_reason = stop_requested_.load()
            ? "user_cancelled"
            : "completed_all_epochs";
    }
    UpdateMetrics([&](TrainingMetrics& m) {
        m.is_training = false;
        m.is_paused = false;
        m.is_complete = true;
        m.terminal_status = terminal_status;
        m.terminal_reason = terminal_reason;
        if (terminal_status == "early_stopped") {
            m.status_message = "Training early-stopped: " + terminal_reason;
        } else if (terminal_status == "cancelled") {
            m.status_message = "Training cancelled";
        } else {
            m.status_message = "Training complete";
        }
    });
    // The run's compute path record: one outcome line, information when the
    // run kept to its expected path and a warning when a part left it. A
    // Strict + path run that a provider declined mid-run is judged here.
    {
        const ComputePathRecord record = compute_record(true);
        const std::string line = ComputePathRecordLine(record);
        const bool off_path = record.OffExpectedPath();
        if (off_path) spdlog::warn("TrainingExecutor: {}", line);
        else spdlog::info("TrainingExecutor: {}", line);
        // The ids and reason codes behind the plain line
        if (record.Deviations() > 0)
            spdlog::info("TrainingExecutor: compute path record: {}", ComputePathRecordDeviationCodes(record));
        TrainingTraceCollector::Instance().RecordComputePathRecord("TrainingExecutor.ComputePathRecord", line, off_path);
        UpdateMetrics([&](TrainingMetrics& m) {
            m.compute_path = line;
            m.compute_path_off_expected = off_path;
        });
    }
    final_metrics = GetMetrics();
    TrainingTraceCollector::Instance().RecordTerminalEvent(
        terminal_status,
        terminal_reason,
        final_metrics.current_epoch,
        final_metrics.train_loss,
        final_metrics.train_accuracy);

    if (!stop_requested_.load() && checkpoint_manager && save_best_checkpoint) {
        const std::string best_checkpoint = checkpoint_manager->GetBestCheckpoint();
        if (!best_checkpoint.empty()) {
            const std::optional<CheckpointMetadata> restored =
                checkpoint_manager->LoadCheckpoint(*model_, optimizer_.get(), "best");
            if (restored) {
                if (scheduler_controller_ && best_scheduler_state) {
                    std::string scheduler_error;
                    if (!scheduler_controller_->Restore(
                            *best_scheduler_state,
                            scheduler_error)) {
                        throw std::runtime_error(
                            "TrainingExecutor: best checkpoint scheduler "
                            "restore failed: " + scheduler_error);
                    }
                }
                const double active_learning_rate = optimizer_
                    ? optimizer_->GetLearningRate()
                    : static_cast<double>(config_.learning_rate);
                final_metrics.checkpoint_used = best_checkpoint;
                final_metrics.restored_checkpoint_epoch = restored->epoch;
                final_metrics.restored_checkpoint_step = restored->global_step;
                final_metrics.active_model_provenance =
                    "restored_best_checkpoint";
                UpdateMetrics([&](TrainingMetrics& m) {
                    m.checkpoint_used = best_checkpoint;
                    m.restored_checkpoint_epoch = restored->epoch;
                    m.restored_checkpoint_step = restored->global_step;
                    m.active_model_provenance =
                        "restored_best_checkpoint";
                    m.learning_rate = active_learning_rate;
                    m.terminal_status = terminal_status;
                    m.terminal_reason = terminal_reason;
                    m.status_message = std::string(
                        "Restored best validation checkpoint after ") +
                        terminal_status + ": " + terminal_reason;
                });
                CrashRunRecorder::Instance().MarkActiveModelCheckpoint(
                    best_checkpoint,
                    restored->epoch,
                    restored->global_step,
                    "restored_best_checkpoint");
                TrainingTraceCollector::Instance().RecordCheckpointRestored(
                    restored->epoch,
                    best_checkpoint,
                    restored->val_loss,
                    restored->val_accuracy);
                spdlog::info("TrainingExecutor: Restored best checkpoint from epoch {} (val_loss={:.4f})",
                             restored->epoch, restored->val_loss);
            }
        }
    }

    if (!stop_requested_.load() && mode_ == DatasetMode::SequenceExternal &&
        active_sequence_batcher) {
        if (!active_sequence_batcher->HasPhase(BatcherPhase::Test)) {
            spdlog::debug(
                "TrainingExecutor: no explicit Sequence Test phase; "
                "held-out metrics were skipped");
        } else {
            active_sequence_batcher->SetPhase(BatcherPhase::Test);
        }
        if (active_sequence_batcher->HasPhase(BatcherPhase::Test) &&
            active_sequence_batcher->GetNumSamples() > 0) {
            model_->SetTraining(false);
            const auto test_evaluation =
                EvaluateSequenceBatcher(*active_sequence_batcher);
            UpdateMetrics([test_evaluation](TrainingMetrics& m) {
                m.test_loss = test_evaluation.loss;
                m.test_accuracy = test_evaluation.accuracy;
                m.test_token_accuracy = test_evaluation.accuracy;
                m.test_entity_f1 = test_evaluation.entity_f1;
                m.test_token_count = test_evaluation.token_count;
                m.has_test_metrics = true;
            });
            final_metrics.test_loss = test_evaluation.loss;
            final_metrics.test_accuracy = test_evaluation.accuracy;
            final_metrics.test_token_accuracy = test_evaluation.accuracy;
            final_metrics.test_entity_f1 = test_evaluation.entity_f1;
            final_metrics.test_token_count = test_evaluation.token_count;
            final_metrics.has_test_metrics = true;
            TrainingTraceCollector::Instance().RecordHeldOutTestMetrics(
                final_metrics.last_executed_epoch,
                test_evaluation.loss,
                test_evaluation.accuracy,
                final_metrics.active_model_provenance,
                final_metrics.checkpoint_used);
            spdlog::info(
                "TrainingExecutor: Held-out Sequence test metrics "
                "test_loss={:.4f}, token_acc={:.2f}%{} "
                "({} samples, {} tokens)",
                test_evaluation.loss,
                test_evaluation.accuracy * 100.0f,
                config_.sequence_batch.create_causal_lm_targets
                    ? std::string()
                    : fmt::format(", entity_f1={:.2f}%", test_evaluation.entity_f1 * 100.0f),
                active_sequence_batcher->GetNumSamples(),
                test_evaluation.token_count);
        } else if (active_sequence_batcher->HasPhase(BatcherPhase::Test)) {
            spdlog::warn(
                "TrainingExecutor: configured Sequence test split produced "
                "0 held-out samples; test metrics were skipped");
        }
    } else if (!stop_requested_.load() && active_test_ibatcher && num_test_samples > 0) {
        // num_test_samples: counted in the test phase (a batcher's count
        // follows its phase; out of it, a wired test set reads 0).
        model_->SetTraining(false);
        active_test_ibatcher->SetPhase(test_batcher_phase);
        const auto test_evaluation = [&] {
            try {
                return EvaluateArrowBatcher(*active_test_ibatcher);
            } catch (MissingValuesError& e) {
                if (supplied_role_input(config_.dataset_roles.test)) e.SetSuppliedRole("Test");
                throw;
            }
        }();
        active_test_ibatcher->SetPhase(train_batcher_phase);
        UpdateMetrics([test_evaluation](TrainingMetrics& m) {
            m.test_loss = test_evaluation.loss;
            m.test_accuracy = test_evaluation.accuracy;
            m.test_mae = test_evaluation.mae;
            m.test_rmse = test_evaluation.rmse;
            m.has_test_metrics = true;
        });
        final_metrics.test_loss = test_evaluation.loss;
        final_metrics.test_accuracy = test_evaluation.accuracy;
        final_metrics.test_mae = test_evaluation.mae;
        final_metrics.test_rmse = test_evaluation.rmse;
        final_metrics.has_test_metrics = true;
        TrainingTraceCollector::Instance().RecordHeldOutTestMetrics(
            final_metrics.last_executed_epoch,
            test_evaluation.loss,
            test_evaluation.accuracy,
            final_metrics.active_model_provenance,
            final_metrics.checkpoint_used);
        if (regression_metrics) {
            spdlog::info(
                "TrainingExecutor: Held-out test metrics test_loss={:.4f}, "
                "test_mae={:.4f}, test_rmse={:.4f} ({} samples)",
                test_evaluation.loss, test_evaluation.mae,
                test_evaluation.rmse,
                num_test_samples);
        } else {
            spdlog::info("TrainingExecutor: Held-out test metrics test_loss={:.4f}, test_acc={:.2f}% ({} samples)",
                         test_evaluation.loss, test_evaluation.accuracy * 100.0f,
                         num_test_samples);
        }
        if ((config_.pair_metrics || config_.retrieval_metrics) && metric_eval_test) {
            model_->SetTraining(false);
            metric_eval_test->SetPhase(test_batcher_phase);
            const MetricEvaluation evaluation = EvaluateMetricLearning(
                *metric_eval_test, [this](const Batch& batch) { return ForwardBatch(batch); },
                MetricEvaluationSpecFor(config_));
            metric_eval_test->SetPhase(train_batcher_phase);
            spdlog::info("Held-out test: {}", DescribeMetricEvaluation(evaluation));
            UpdateMetrics([&evaluation](TrainingMetrics& m) {
                m.test_pair_metrics = evaluation.pair;
                m.test_retrieval_metrics = evaluation.retrieval;
            });
        }
    } else if (!stop_requested_.load() && active_test_ibatcher) {
        spdlog::warn("TrainingExecutor: configured test split produced 0 held-out samples; "
                     "test metrics were skipped");
    }

    // Embedding Output (TOFIX140 A5): the trained encoder's embeddings of the
    // chosen partition, written to a Parquet file.
    if (config_.embedding_output && !stop_requested_.load()) {
        std::vector<EmbeddingExportPart> parts;
        const std::string& partition = config_.embedding_output_partition;
        if (partition == "all" || partition == "train") parts.push_back({"train", metric_eval_train});
        if (partition == "all" || partition == "validation") parts.push_back({"validation", metric_eval_val});
        if (partition == "all" || partition == "test") parts.push_back({"test", metric_eval_test});
        const BatcherPhase phases[] = {train_batcher_phase, val_batcher_phase, test_batcher_phase};
        try {
            model_->SetTraining(false);
            for (auto& part : parts) {
                if (!part.rows) continue;
                part.rows->SetPhase(part.partition == "train" ? phases[0]
                                    : part.partition == "validation" ? phases[1] : phases[2]);
            }
            const size_t rows = WriteEmbeddingsParquet(
                parts, [this](const Batch& batch) { return ForwardBatch(batch); },
                config_.embedding_output_metadata, config_.embedding_output_path);
            for (auto& part : parts) {
                if (part.rows) part.rows->SetPhase(train_batcher_phase);
            }
            spdlog::info("Embedding Output: wrote {} rows ({}) to {}", rows, partition,
                         config_.embedding_output_path);
            UpdateMetrics([&](TrainingMetrics& m) {
                m.embedding_output_file = config_.embedding_output_path;
                m.embedding_output_rows = rows;
            });
        } catch (const std::exception& e) {
            spdlog::error("Embedding Output failed: {}", e.what());
        }
    }

    // Notify plugin hooks: training end
    final_metrics = GetMetrics();
    {
        cyxwiz::plugin::TrainingContext ctx;
        ctx.current_epoch = final_metrics.current_epoch;
        ctx.total_epochs = final_metrics.total_epochs;
        ctx.train_loss = final_metrics.train_loss;
        ctx.train_accuracy = final_metrics.train_accuracy;
        ctx.val_loss = final_metrics.val_loss;
        ctx.val_accuracy = final_metrics.val_accuracy;
        ctx.learning_rate = optimizer_
            ? static_cast<float>(optimizer_->GetLearningRate())
            : config_.learning_rate;
        cyxwiz::plugin::PluginTrainingHookManager::Instance().NotifyTrainingEnd(ctx);
    }

    if (stop_requested_.load()) {
        CrashRunRecorder::Instance().MarkCancelled();
        TrainingTraceCollector::Instance().FinishRun("cancelled");
    } else if (terminal_status == "early_stopped") {
        CrashRunRecorder::Instance().MarkEarlyStopped(terminal_reason);
        TrainingTraceCollector::Instance().FinishRun("early_stopped");
    } else {
        CrashRunRecorder::Instance().MarkCompleted();
        TrainingTraceCollector::Instance().FinishRun("completed");
    }
    BackendDebugHooks::SetDebugEventCallback({});

    is_training_.store(false);

    // Complete callback
    if (complete_cb) {
        complete_cb(GetMetrics());
    }

    spdlog::info("TrainingExecutor: Training complete");
    } catch (const MissingValuesError& e) {
        keep_missing_columns(e);
        const std::string coded_error = errors::FormatError(
            errors::Training::TrainingExecutionFailed,
            "Training failed",
            e.what());
        fail_run(coded_error);
        spdlog::error("TrainingExecutor: {}", coded_error);
        throw;
    } catch (const std::exception& e) {
        const std::string coded_error = errors::FormatError(
            errors::Training::TrainingExecutionFailed,
            "Training failed",
            e.what());
        fail_run(coded_error);
        spdlog::error("TrainingExecutor: {}", coded_error);
        throw;
    } catch (...) {
        const std::string coded_error = errors::FormatError(
            errors::Training::TrainingExecutionFailed,
            "Training failed with unknown native exception");
        fail_run(coded_error);
        spdlog::error("TrainingExecutor: {}", coded_error);
        throw;
    }
}

Tensor TrainingExecutor::Forward(const Tensor& input) {
    if (!model_) {
        spdlog::error("TrainingExecutor::Forward: Model not initialized");
        return Tensor();
    }

    // Batcher ownership stays batch-first, including prefetch. Convert only
    // here on the bound execution thread; no layout work on loader workers.
    last_predictions_ = UsesSpatialSequentialInput(config_)
        ? model_->Forward(SpatialBatchFromRows(input, config_.input_shape))
        : model_->Forward(input);
    return last_predictions_;
}

Tensor TrainingExecutor::ForwardBatch(const Batch& batch) {
    if (!batch.HasSparseFeatures()) {
        return Forward(batch.data);
    }
    if (!model_ || !model_->SupportsSparseCsrInput()) {
        throw std::runtime_error(
            "TrainingExecutor received sparse features for a model without "
            "a Linear first projection");
    }
    const auto sparse_view = batch.sparse_features->View();
    last_predictions_ = model_->ForwardSparseCsr(sparse_view);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Forward",
        "rows=" + std::to_string(sparse_view.rows) +
            " features=" + std::to_string(sparse_view.columns) +
            " nnz=" + std::to_string(sparse_view.nnz));
    return last_predictions_;
}

Tensor TrainingExecutor::ComputeLossTensor(
    const Tensor& predictions,
    const Tensor& targets) {
    if (!loss_) {
        spdlog::error("TrainingExecutor::ComputeLoss: No loss function");
        return Tensor::Zeros({1}, DataType::Float32);
    }

    return loss_->Forward(predictions, targets);
}

float TrainingExecutor::ComputeLoss(
    const Tensor& predictions,
    const Tensor& targets) {
    Tensor loss_tensor = ComputeLossTensor(predictions, targets);
    const ScopedArrayFireHostSyncAttribution loss_sync_attribution(
        ArrayFireHostSyncCategory::LossScalarReadback,
        "TrainingExecutor::ComputeLoss");
    const float* loss_data = loss_tensor.ReadData<float>();
    return loss_data[0];
}

float TrainingExecutor::ComputeAccuracy(const Tensor& predictions, const Tensor& targets) {
    const auto& shape = predictions.Shape();
    if (shape.size() != 2) return 0.0f;

    size_t batch_size = shape[0];
    size_t num_classes = shape[1];

    const auto accuracy_count = CountClassificationDecisionScalars(
        predictions, targets, batch_size, num_classes,
        ClassificationDecisionModeForLoss(config_.loss_type, config_.metric_mining),
        ClassificationMetricIgnoreIndex(config_),
        config_.pair_decision_threshold);
    return accuracy_count.total > 0
        ? static_cast<float>(accuracy_count.correct) /
              static_cast<float>(accuracy_count.total)
        : 0.0f;
}

void TrainingExecutor::Backward(const Tensor& predictions, const Tensor& targets) {
    if (!model_) {
        spdlog::error("TrainingExecutor::Backward: Model not initialized");
        return;
    }

    if (!loss_) {
        spdlog::error("TrainingExecutor::Backward: No loss function");
        return;
    }

    // Compute loss gradient
    Tensor grad = loss_->Backward(predictions, targets);

    // ArrayFire can flatten trailing-1 dimensions (e.g. [16,1] -> [16]).
    // Restore the semantic model shape without materializing on the host.
    if (grad.Shape() != predictions.Shape() &&
        grad.NumElements() == predictions.NumElements()) {
        grad = grad.Reshape(predictions.Shape());
    }

    // Backward through model
    model_->Backward(grad);
}

void TrainingExecutor::BackwardBatch(
    const Tensor& predictions,
    const Tensor& targets,
    const Batch& batch) {
    if (!batch.HasSparseFeatures()) {
        Backward(predictions, targets);
        return;
    }
    if (!model_ || !model_->SupportsSparseCsrInput()) {
        throw std::runtime_error(
            "TrainingExecutor cannot backpropagate sparse features through "
            "a model without a Linear first projection");
    }
    if (!loss_) {
        throw std::runtime_error(
            "TrainingExecutor cannot backpropagate without a loss function");
    }

    Tensor grad = loss_->Backward(predictions, targets);
    if (grad.Shape() != predictions.Shape() &&
        grad.NumElements() == predictions.NumElements()) {
        grad = grad.Reshape(predictions.Shape());
    }
    const auto sparse_view = batch.sparse_features->View();
    model_->BackwardSparseCsr(sparse_view, grad);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Backward",
        "rows=" + std::to_string(sparse_view.rows) +
            " features=" + std::to_string(sparse_view.columns) +
            " nnz=" + std::to_string(sparse_view.nnz) +
            " input_gradient=not_materialized");
}

void TrainingExecutor::PublishGradNorm() {
    if (!pending_grad_norm_) return;
    float norm = 0.0f;
    {
        const ScopedArrayFireHostSyncAttribution sync_attribution(
            ArrayFireHostSyncCategory::MetricScalarReadback, "TrainingExecutor::GradNorm");
        norm = pending_grad_norm_->ReadData<float>()[0];
    }
    pending_grad_norm_.reset();
    UpdateMetrics([norm](TrainingMetrics& m) { m.grad_norm = norm; });
}

bool TrainingExecutor::AccumulateGradientsAndMaybeStep(
    int epoch,
    int batch_num,
    int total_batches,
    float batch_loss,
    float current_acc,
    float gradient_weight,
    const Tensor* device_gradient_weight,
    bool force_step) {
    if (!model_ || !optimizer_) {
        return false;
    }

    const auto accumulation_start = std::chrono::steady_clock::now();
    const auto record_accumulation = [&accumulation_start] {
        TrainingProfileStageFence();
        TrainingTraceCollector::Instance().RecordStageTiming(
            TrainingTraceStage::AccumulateGradients,
            std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - accumulation_start).count());
    };
    auto grads = model_->GetGradients();
    if (grads.empty()) {
        return false;
    }

    if (device_gradient_weight == nullptr &&
        (!std::isfinite(gradient_weight) || gradient_weight < 0.0f)) {
        throw std::runtime_error(
            "TrainingExecutor: gradient accumulation weight must be finite and non-negative");
    }
    const bool mean_reduction = loss_->GetReduction() == Reduction::Mean;
    if (mean_reduction && gradient_accumulated_batches_ > 0 &&
        gradient_accumulation_device_weight_initialized_ !=
            (device_gradient_weight != nullptr)) {
        throw std::runtime_error(
            "TrainingExecutor: gradient accumulation cannot mix host and device mean denominators");
    }
    for (const auto& [name, grad] : grads) {
        if (grad.GetDataType() != DataType::Float32) {
            throw std::runtime_error(
                "TrainingExecutor: gradient accumulation requires Float32 gradients for '" +
                name + "'");
        }
    }
    const int grad_accum_steps =
        training_contract::ClampGradientAccumulationSteps(
            config_.grad_accum_steps);

    std::map<std::string, Tensor> averaged_grads;
    if (gradient_accumulated_batches_ == 0 &&
        (force_step || grad_accum_steps <= 1)) {
        // A step from this batch alone: its weighted gradient divided by its
        // own weight is the gradient the model gave, so that goes to the
        // optimizer as it is. Weighting and dividing cost two device passes
        // per parameter tensor every step and changed nothing but rounding
        // (none for a power-of-two batch size).
        averaged_grads = std::move(grads);
    } else {
        // This function owns `grads`: a gradient that needs no weight (a sum
        // reduction) moves into the accumulator, it is not copied
        for (auto& [name, grad] : grads) {
            Tensor weighted_grad = !mean_reduction
                ? std::move(grad)
                : device_gradient_weight != nullptr
                    ? ApplyDeviceScalar(grad, *device_gradient_weight, false)
                    : grad * gradient_weight;
            auto found = gradient_accumulator_.find(name);
            if (found == gradient_accumulator_.end()) {
                gradient_accumulator_[name] = std::move(weighted_grad);
                continue;
            }

            Tensor& accumulated = found->second;
            if (accumulated.Shape() != weighted_grad.Shape()) {
                throw std::runtime_error(
                    "TrainingExecutor: gradient accumulation shape mismatch for '" +
                    name + "'");
            }

            accumulated = accumulated + weighted_grad;
        }

        ++gradient_accumulated_batches_;
        if (mean_reduction) {
            if (device_gradient_weight != nullptr) {
                AccumulateDeviceScalar(
                    gradient_accumulation_device_weight_,
                    gradient_accumulation_device_weight_initialized_,
                    *device_gradient_weight);
            } else {
                gradient_accumulation_weight_ += gradient_weight;
            }
        }
        if (!force_step && gradient_accumulated_batches_ < grad_accum_steps) {
            record_accumulation();
            // A reported batch shows the last step's norm
            if (ShouldReportTrainingBatch(config_, batch_num, total_batches, force_step)) PublishGradNorm();
            return false;
        }

        const bool device_weight = mean_reduction &&
                                   gradient_accumulation_device_weight_initialized_;
        const float host_scale = mean_reduction && !device_weight
            ? (gradient_accumulation_weight_ > 0.0f
                   ? 1.0f / gradient_accumulation_weight_
                   : 0.0f)
            : 1.0f;
        // One clipped weight for every tensor of the step.
        const Tensor safe_weight = device_weight
            ? gradient_accumulation_device_weight_.Clip(
                  std::numeric_limits<float>::min(),
                  std::numeric_limits<float>::max())
            : Tensor();
        for (const auto& [name, accumulated] : gradient_accumulator_) {
            averaged_grads[name] = device_weight
                ? ApplyDeviceScalar(accumulated, safe_weight, true)
                : accumulated * host_scale;
        }
    }
    record_accumulation();

    CrashRunRecorder::Instance().MarkStage(
        TrainingTraceStage::UpdateParameters, epoch, batch_num,
        total_batches, batch_loss, current_acc);

    const auto optimizer_start = std::chrono::steady_clock::now();
    OptimizerStepSettings step_settings;
    step_settings.regularization_l1 = config_.regularization_l1;
    step_settings.regularization_l2 = config_.regularization_l2;
    step_settings.grad_clip_norm = config_.grad_clip_norm;
    if (health_) {
        step_settings.on_gradients = [this](const std::map<std::string, Tensor>& g) {
            // Part of the step's time, also shown on its own.
            const auto health_start = std::chrono::steady_clock::now();
            health_->OnStep(g);
            TrainingProfileStageFence();
            TrainingTraceCollector::Instance().RecordNamedTiming(
                "UpdateParameters.TrainingHealth",
                std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - health_start).count());
        };
    }
    // A plain Adam steps every tensor, with the clip, in one provider launch
    // while the run's provider takes it (optimizer_step.h)
    if (config_.optimizer_type == gui::NodeType::Adam) step_settings.joint_adam = &joint_adam_;
    GradientNorm norm = ApplyOptimizerStep(*model_, *optimizer_, averaged_grads, step_settings);
    // With clipping on, the norm as computed: NaN and infinite ones too (they
    // are not refused). The joint step's stays on the device until a reported
    // batch reads it.
    if (step_settings.grad_clip_norm > 0.0f) {
        pending_grad_norm_ = std::move(norm.device);
        if (!pending_grad_norm_) UpdateMetrics([host = norm.host](TrainingMetrics& m) { m.grad_norm = host; });
    }
    if (ShouldReportTrainingBatch(config_, batch_num, total_batches, force_step)) PublishGradNorm();
    TrainingProfileStageFence();
    const auto optimizer_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - optimizer_start).count();

    TrainingTraceCollector::Instance().RecordStage(
        TrainingTraceStage::UpdateParameters, epoch, batch_num,
        total_batches, batch_loss, current_acc, optimizer_ms);

    UpdateMetrics([](TrainingMetrics& m) {
        ++m.optimizer_step_count;
    });
    if (scheduler_controller_) {
        ApplySchedulerAdvance(
            scheduler_controller_->OnOptimizerStep());
    }
    if (range_test_) {
        const bool done = range_test_->Record(range_batch_loss_);
        const double next = range_test_->CurrentLearningRate();
        UpdateMetrics([this, next](TrainingMetrics& m) {
            m.range_points = range_test_->Points();
            m.range_stop_reason = range_test_->StopReason();
            m.learning_rate = next;
        });
        if (done) Stop();
        else optimizer_->SetLearningRate(next);
    }

    gradient_accumulator_.clear();
    gradient_accumulated_batches_ = 0;
    gradient_accumulation_weight_ = 0.0f;
    gradient_accumulation_device_weight_ = Tensor();
    gradient_accumulation_device_weight_initialized_ = false;
    return true;
}

void TrainingExecutor::EnableLayerSnapshots(LayerSnapshotSchedule schedule) {
    layer_snapshot_schedule_ = std::move(schedule);
}

std::vector<TrainingExecutor::LayerSnapshot> TrainingExecutor::LayerSnapshots() const {
    std::lock_guard<std::mutex> lock(layer_snapshots_mutex_);
    return layer_snapshots_;
}

void TrainingExecutor::TakeLayerSnapshot(int epoch, const std::string& run_id) {
    const auto& schedule = *layer_snapshot_schedule_;
    try {
        const Tensor input = UsesSpatialSequentialInput(config_)
                                 ? SpatialBatchFromRows(schedule.features, config_.input_shape)
                                 : schedule.features;
        LayerCaptureOptions options = schedule.options;
        options.images_batch_first = !UsesSpatialSequentialInput(config_);  // TOFIX207
        options.input_channels = config_.image_channels;
        auto capture = CaptureStep(*model_, *loss_, input, schedule.labels, options, module_provenance_);
        spdlog::info("TrainingExecutor: layer snapshot after epoch {} ({} layers, {:.1f} MB{})", epoch,
                     capture->Layers().size(), capture->BytesHeld() / 1048576.0,
                     capture->Truncated() ? ", over the budget: some tensors left out" : "");
        LayerSnapshot snapshot{epoch, std::move(capture), {}, {}};
        if (schedule.save) {
            const std::string label = EpochCaptureLabel(epoch);
            std::string error;
            if (SaveLayerCapture(*snapshot.capture, run_id, label, &error)) {
                snapshot.run_id = run_id;
                snapshot.label = label;
                // It is on disk now: holding every epoch's tensors on the device
                // would grow with the run.
                snapshot.capture.reset();
                if (!SaveTrainingRunRecord(snapshot_run_record_, &error))
                    spdlog::warn("TrainingExecutor: the run's epochs were not saved with the snapshot: {}", error);
                PruneLayerCaptures(schedule.keep_runs);
            } else {
                spdlog::warn("TrainingExecutor: the layer snapshot after epoch {} was not saved: {}", epoch, error);
            }
        }
        std::lock_guard<std::mutex> lock(layer_snapshots_mutex_);
        layer_snapshots_.push_back(std::move(snapshot));
    } catch (const std::exception& e) {
        spdlog::warn("TrainingExecutor: layer snapshot after epoch {} failed: {}", epoch, e.what());
    }
}

bool TrainingExecutor::RunGenerationPreview(GenerationPreviewPoint point) {
    const std::string where = point.kind == "baseline" ? std::string("before training")
        : point.kind == "step" ? "step " + std::to_string(point.step)
                               : "epoch " + std::to_string(point.epoch);
    // Best weights: swap the best checkpoint in for this pass and put the
    // current weights back afterwards; until a best exists, current is used.
    std::optional<std::map<std::string, Tensor>> current_weights;
    if (config_.generation_preview.weights == GenerationPreviewWeights::Best &&
        generation_preview_checkpoints_ && !generation_preview_checkpoints_->GetBestCheckpoint().empty()) {
        current_weights = model_->GetParameters();
        if (generation_preview_checkpoints_->LoadCheckpoint(*model_, nullptr, "best")) {
            point.weights = "best";
        } else {
            spdlog::warn("Generation preview at {}: the best checkpoint could not be loaded ({}); using the current "
                         "weights", where, generation_preview_checkpoints_->GetLastError());
            model_->SetParameters(*current_weights);
            current_weights.reset();
        }
    }
    struct RestoreWeights {
        IExecutableModel& model;
        std::optional<std::map<std::string, Tensor>>& weights;
        ~RestoreWeights() { if (weights) model.SetParameters(*weights); }
    } restore{*model_, current_weights};

    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "GenerationPreview.Started", where + "; weights=" + point.weights);
    bool completed = false;
    try {
        completed = generation_preview_->Run(*model_->AsSequentialModel(), point, generation_preview_run_id_,
                                             generation_preview_dir_, [this] { return ShouldStop(); });
    } catch (const std::exception& error) {
        TrainingTraceCollector::Instance().RecordRuntimeEvent("GenerationPreview.Failed", where + "; " + error.what());
        throw;
    }
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        completed ? "GenerationPreview.Completed" : "GenerationPreview.Cancelled",
        where + "; reports under " + generation_preview_dir_.string());
    return completed;
}

void TrainingExecutor::ConfigureWeightDecayExclusions() {
    if (config_.weight_decay_exclude == "none") return;
    auto* adam = dynamic_cast<AdamOptimizer*>(optimizer_.get());
    auto* sgd = dynamic_cast<SGDOptimizer*>(optimizer_.get());
    if (!adam && !sgd) {
        throw std::runtime_error("TrainingExecutor: weight_decay_exclude needs the AdamW or SGD optimizer");
    }
    // 1-D tensors are biases and normalization scales/shifts; embedding tables
    // are the Embedding and learned-position modules (parameters are named
    // "layer<i>.<name>" by module index, in a layer stack and in a graph with
    // branches alike).
    std::set<std::string> excluded;
    std::set<std::string> embedding_prefixes;
    if (config_.weight_decay_exclude == "norms_biases_embeddings") {
        for (size_t i = 0; i < model_->LayerCount(); ++i) {
            Module* module = model_->LayerModule(i);
            if (dynamic_cast<EmbeddingModule*>(module) || dynamic_cast<LearnedPositionalEmbeddingModule*>(module)) {
                embedding_prefixes.insert("layer" + std::to_string(i) + ".");
            }
        }
    }
    size_t total = 0;
    for (const auto& [name, tensor] : model_->GetTrainableParameters()) {
        ++total;
        bool embedding = false;
        for (const auto& prefix : embedding_prefixes) embedding = embedding || name.rfind(prefix, 0) == 0;
        // A Cyx Transformer Decoder's step embedding is an embedding table too
        // (TOFIX124 E7; the CyxBlock A2 run kept it out of decay).
        static const std::string kStepEmbedding = ".step_embedding";
        embedding = embedding || (config_.weight_decay_exclude == "norms_biases_embeddings" &&
                                  name.size() > kStepEmbedding.size() &&
                                  name.compare(name.size() - kStepEmbedding.size(), kStepEmbedding.size(),
                                               kStepEmbedding) == 0);
        if (tensor.Shape().size() < 2 || embedding) excluded.insert(name);
    }
    spdlog::info("TrainingExecutor: {} weight decay skips {} of {} parameter tensors ({})", adam ? "AdamW" : "SGD",
                 excluded.size(), total, config_.weight_decay_exclude);
    if (adam) adam->SetNoDecayParameters(std::move(excluded));
    else sgd->SetNoDecayParameters(std::move(excluded));
}

void TrainingExecutor::EnableResumeCheckpoints(std::filesystem::path root, TrainingResumeIdentity identity,
                                               int keep, int every_optimizer_steps) {
    resume_root_ = std::move(root);
    resume_identity_ = std::move(identity);
    resume_keep_ = std::max(1, keep);
    resume_every_steps_ = std::max(0, every_optimizer_steps);
}

bool TrainingExecutor::SaveResumeCheckpoint(int completed_epoch,
                                            const std::optional<TrainingEpochProgress>& in_epoch) {
    const TrainingMetrics snapshot = GetMetrics();
    TrainingResumeRuntime runtime;
    runtime.completed_epoch = completed_epoch;
    runtime.total_epochs = resume_total_epochs_;
    runtime.optimizer_step_count = snapshot.optimizer_step_count;
    runtime.scheduler_step_count = snapshot.scheduler_step_count;
    runtime.best_val_loss_set = std::isfinite(resume_best_val_loss_);
    runtime.best_val_loss = resume_best_val_loss_;
    runtime.epochs_without_improvement = resume_epochs_without_improvement_;
    runtime.model_seed = resume_model_seed_;
    runtime.dataloader_seed = config_.dataloader_seed;
    runtime.data_order_exact = data_order_exact_;
    runtime.loss_history = snapshot.loss_history;
    runtime.accuracy_history = snapshot.accuracy_history;
    runtime.mae_history = snapshot.mae_history;
    runtime.rmse_history = snapshot.rmse_history;
    runtime.val_loss_history = snapshot.val_loss_history;
    runtime.val_accuracy_history = snapshot.val_accuracy_history;
    runtime.val_mae_history = snapshot.val_mae_history;
    runtime.val_rmse_history = snapshot.val_rmse_history;
    runtime.learning_rate_history = snapshot.learning_rate_history;
    runtime.in_epoch = in_epoch;
    std::string save_error;
    if (scheduler_controller_) {
        TrainingSchedulerResumeState scheduler_state;
        if (scheduler_controller_->ExportResumeState(scheduler_state, save_error)) {
            runtime.scheduler = std::move(scheduler_state);
        }
    }
    TrainingResumeIdentity identity = resume_identity_;
    if (identity.loss_type.empty() && loss_) identity.loss_type = loss_->GetName();
    if (identity.optimizer_type.empty()) {
        identity.optimizer_type = "node_type_" + std::to_string(static_cast<int>(config_.optimizer_type));
    }
    const auto directory = resume_root_ / (in_epoch ? TrainingResumeCheckpointName(in_epoch->epoch, in_epoch->next_batch)
                                                    : TrainingResumeCheckpointName(completed_epoch + 1, 0));
    if (!SaveTrainingResumeCheckpoint(directory, identity, *model_, *optimizer_, runtime, save_error)) {
        spdlog::warn("TrainingExecutor: resume checkpoint {} not saved: {}", directory.string(), save_error);
        TrainingTraceCollector::Instance().RecordRuntimeEvent("ResumeCheckpoint.Failed", save_error);
        return false;
    }
    PruneTrainingResumeCheckpoints(resume_root_, resume_keep_);
    UpdateMetrics([&](TrainingMetrics& m) { m.last_resume_checkpoint = directory.string(); });
    TrainingTraceCollector::Instance().RecordRuntimeEvent("ResumeCheckpoint.Saved", directory.string());
    if (resume_checkpoint_callback_) {
        resume_checkpoint_callback_(directory, in_epoch ? in_epoch->epoch : completed_epoch,
                                    in_epoch ? in_epoch->next_batch : 0);
    }
    return true;
}

void TrainingExecutor::SetResumeFrom(std::filesystem::path checkpoint) {
    resume_from_ = std::move(checkpoint);
}

void TrainingExecutor::AttachGraphScheduleIfPending(size_t batches_per_epoch) {
    if (!graph_schedule_pending_) return;
    graph_schedule_pending_ = false;
    const int accumulation = training_contract::ClampGradientAccumulationSteps(config_.grad_accum_steps);
    const long long per_epoch = (static_cast<long long>(batches_per_epoch) + accumulation - 1) / accumulation;
    const long long total = std::max<long long>(1, per_epoch * std::max(1, training_epochs_));
    if (total > std::numeric_limits<int>::max()) {
        throw std::runtime_error("TrainingExecutor: lr_schedule step count exceeds the supported range");
    }
    std::string error;
    const auto resume_state = std::exchange(graph_schedule_resume_, std::nullopt);
    if (config_.lr_schedule == "one_cycle") {
        // torch.optim.lr_scheduler.OneCycleLR (cos, two phases, cycle_momentum off): from
        // learning_rate / 25 up to learning_rate over warmup_ratio of the updates, then
        // down to learning_rate / 250,000.
        OneCycleLRSchedulerSpec cycle;
        cycle.max_lr = config_.learning_rate;
        cycle.total_steps = static_cast<int>(total);
        cycle.pct_start = config_.warmup_ratio;
        scheduler_controller_ = std::make_unique<TrainingSchedulerController>(cycle);
        if (!scheduler_controller_->Attach(*optimizer_, resume_state, error)) {
            scheduler_controller_.reset();
            throw std::runtime_error("TrainingExecutor: lr_schedule could not be attached: " + error);
        }
        const double first_lr = scheduler_controller_->GetScheduler()->GetLR();
        spdlog::info("TrainingExecutor: lr_schedule=one_cycle max_lr={:.6g} rise={:.3g} of {} updates first_lr={:.6g}",
                     cycle.max_lr, cycle.pct_start, cycle.total_steps, first_lr);
        UpdateMetrics([first_lr](TrainingMetrics& m) { m.learning_rate = first_lr; });
        return;
    }
    WarmupDecayLRSchedulerSpec spec;
    spec.peak_lr = config_.learning_rate;
    spec.total_steps = static_cast<int>(total);
    spec.warmup_steps = static_cast<int>(std::llround(config_.warmup_ratio * static_cast<double>(total)));
    spec.decay = config_.lr_schedule == "warmup_linear" ? "linear"
               : config_.lr_schedule == "warmup_constant" ? "constant" : "cosine";
    spec.min_lr_ratio = config_.min_lr_ratio;
    scheduler_controller_ = std::make_unique<TrainingSchedulerController>(spec);
    if (!scheduler_controller_->Attach(*optimizer_, resume_state, error)) {
        scheduler_controller_.reset();
        throw std::runtime_error("TrainingExecutor: lr_schedule could not be attached: " + error);
    }
    spdlog::info("TrainingExecutor: lr_schedule={} peak_lr={:.6g} warmup_steps={} total_updates={} "
                 "min_lr_ratio={:.3g} first_lr={:.6g}",
                 config_.lr_schedule, spec.peak_lr, spec.warmup_steps, spec.total_steps,
                 spec.min_lr_ratio, scheduler_controller_->GetScheduler()->GetLR());
    const double first_lr = scheduler_controller_->GetScheduler()->GetLR();
    UpdateMetrics([first_lr](TrainingMetrics& m) { m.learning_rate = first_lr; });
}

void TrainingExecutor::ApplySchedulerAdvance(
    const TrainingSchedulerAdvanceResult& result) {
    if (!result.ok) {
        throw std::runtime_error(
            "TrainingExecutor: scheduler lifecycle failed: " +
            result.error);
    }
    if (!result.stepped) {
        return;
    }

    UpdateMetrics([&](TrainingMetrics& metrics) {
        ++metrics.scheduler_step_count;
        metrics.learning_rate = result.learning_rate;
        metrics.learning_rate_history.push_back(result.learning_rate);
    });

    const auto* scheduler = scheduler_controller_
        ? scheduler_controller_->GetScheduler()
        : nullptr;
    const std::string scheduler_name = scheduler
        ? scheduler->GetName()
        : "unknown";
    const auto cadence = scheduler_controller_
        ? scheduler_controller_->GetCadence()
        : TrainingSchedulerCadence::CompletedEpoch;
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "TrainingScheduler.Advance",
        fmt::format(
            "scheduler={} cadence={} completed_epochs={} "
            "completed_optimizer_steps={} learning_rate={:.9g}",
            scheduler_name,
            TrainingSchedulerCadenceName(cadence),
            result.completed_epochs,
            result.completed_optimizer_steps,
            result.learning_rate));
}

void TrainingExecutor::Stop() {
    stop_requested_.store(true);
    is_paused_.store(false);  // Unpause so thread can exit
}

void TrainingExecutor::StopWithCheckpoint() {
    checkpoint_on_stop_.store(true);
    Stop();
}

void TrainingExecutor::Pause() {
    is_paused_.store(true);
    UpdateMetrics([](TrainingMetrics& m) {
        m.is_paused = true;
        m.status_message = "Training paused";
    });
}

void TrainingExecutor::Resume() {
    is_paused_.store(false);
    UpdateMetrics([](TrainingMetrics& m) {
        m.is_paused = false;
        m.status_message = "Training resumed";
    });
}

TrainingMetrics TrainingExecutor::GetMetrics() const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return metrics_;
}

void TrainingExecutor::NotifyPluginBatch(bool start, int epoch, int batch, int total_batches,
                                         float loss, float accuracy) {
    auto& hooks = cyxwiz::plugin::PluginTrainingHookManager::Instance();
    if (hooks.GetHookCount() == 0) return;
    cyxwiz::plugin::TrainingContext ctx;
    ctx.current_epoch = epoch;
    ctx.total_epochs = hook_total_epochs_;
    ctx.current_batch = batch;
    ctx.total_batches = total_batches;
    ctx.train_loss = loss;
    ctx.train_accuracy = accuracy;
    ctx.learning_rate = optimizer_ ? static_cast<float>(optimizer_->GetLearningRate()) : config_.learning_rate;
    if (start) {
        hooks.NotifyBatchStart(ctx);
    } else {
        hooks.NotifyBatchEnd(ctx);
    }
}

void TrainingExecutor::UpdateMetrics(const std::function<void(TrainingMetrics&)>& updater) {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    updater(metrics_);
}

bool TrainingExecutor::WaitWhilePaused() {
    while (is_paused_.load() && !stop_requested_.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return !stop_requested_.load();
}

void TrainingExecutor::PreprocessBatch(Batch& /*batch*/) {
    // Preprocessing is handled by DatasetBatcher
}

namespace {


} // namespace

void TrainingExecutor::RunTrainingEpochSequence(
    ISequenceBatcher& batcher,
    int epoch,
    BatchCallback batch_cb)
{
    float epoch_loss = 0.0f;
    float loss_weight_sum = 0.0f;
    int batch_num = 0;
    size_t sample_count = 0;
    SequenceTagMetrics aggregate_metrics;
    ReportWindow report_window;

    const size_t total_batches = batcher.GetNumBatches();
    AttachGraphScheduleIfPending(total_batches);
    UpdateMetrics([total_batches](TrainingMetrics& m) {
        m.total_batches = static_cast<int>(total_batches);
        m.current_batch = 0;
    });

    const auto epoch_start_time = std::chrono::steady_clock::now();
    batcher.Reset();
    // Resumed inside this epoch (TOFIX118 P4e-2): same order, so skip what
    // the checkpoint already trained and continue its running sums.
    if (pending_epoch_resume_ && pending_epoch_resume_->epoch == epoch) {
        const auto resume_point = *pending_epoch_resume_;
        pending_epoch_resume_.reset();
        batcher.SkipBatches(static_cast<size_t>(resume_point.next_batch));
        batch_num = resume_point.next_batch;
        epoch_loss = resume_point.epoch_loss;
        loss_weight_sum = resume_point.loss_weight_sum;
        sample_count = static_cast<size_t>(resume_point.sample_count);
        aggregate_metrics = resume_point.metrics;
    }
    const int run_model_seed = GetMetrics().randomness.model_seed;

    while (!batcher.IsEpochComplete()) {
        if (ShouldStop()) {
            // Keep the work done so far in this epoch (TOFIX118 gap 6): only
            // on a completed optimizer step, like the periodic checkpoint.
            if (checkpoint_on_stop_.load() && !resume_root_.empty() && batch_num > 0 &&
                gradient_accumulated_batches_ == 0) {
                TrainingEpochProgress progress;
                progress.epoch = epoch;
                progress.next_batch = batch_num;
                progress.epoch_loss = epoch_loss;
                progress.loss_weight_sum = loss_weight_sum;
                progress.sample_count = sample_count;
                progress.metrics = aggregate_metrics;
                SaveResumeCheckpoint(epoch - 1, progress);
            }
            break;
        }
        if (!WaitWhilePaused()) break;

        // Each batch draws from (seed, epoch, batch): a batch replayed after
        // a mid-epoch resume draws the same numbers.
        if (run_model_seed >= 0) {
            SeedCurrentArrayFireRandomEngine(
                TrainingStepSeed(static_cast<std::uint64_t>(run_model_seed), epoch, batch_num + 1));
        }

        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::GetNextBatch, epoch, batch_num + 1,
            static_cast<int>(total_batches));
        const auto fetch_start = std::chrono::steady_clock::now();
        SequenceBatch batch = batcher.GetNextSequenceBatch();
        TrainingProfileStageFence();
        const auto fetch_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - fetch_start).count();
        if (!batch.IsValid()) break;
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::GetNextBatch, epoch, batch_num + 1,
            static_cast<int>(total_batches), 0.0f, 0.0f, fetch_ms);
        if (!batch.IsSupervised()) {
            throw std::runtime_error(
                "TrainingExecutor: sequence batch is missing tag_ids or target_ids");
        }
        const bool is_language_modeling = batch.HasTargetIds();
        const Tensor& targets =
            is_language_modeling ? batch.target_ids : batch.tag_ids;
        const int64_t ignore_index = is_language_modeling
            ? config_.sequence_batch.target_ignore_index
            : config_.sequence_batch.ignore_index;

        ++batch_num;
        sample_count += batch.size;
        NotifyPluginBatch(true, epoch, batch_num, static_cast<int>(total_batches), 0.0f, 0.0f);

        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::Forward, epoch, batch_num,
            static_cast<int>(total_batches));
        const auto forward_start = std::chrono::steady_clock::now();
        Tensor model_input = BuildSequenceModelInput(batch, config_);
        Tensor predictions = Forward(model_input);
        TrainingProfileStageFence();
        const auto forward_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - forward_start).count();
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::Forward, epoch, batch_num,
            static_cast<int>(total_batches), 0.0f, 0.0f, forward_ms);

        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::ComputeLoss, epoch, batch_num,
            static_cast<int>(total_batches));
        const auto loss_start = std::chrono::steady_clock::now();
        const float batch_loss = ComputeLoss(predictions, targets);
        range_batch_loss_ = batch_loss;
        const std::string loss_status =
            std::isfinite(batch_loss) ? "ok" : "failed";
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::ComputeLoss, epoch, batch_num,
            static_cast<int>(total_batches), batch_loss, 0.0f, 0.0f,
            loss_status,
            std::isfinite(batch_loss) ? "" :
                "Sequence training loss became NaN or Inf.");
        if (!std::isfinite(batch_loss)) {
            throw std::runtime_error(
                "TrainingExecutor: sequence training loss is not finite");
        }
        size_t batch_loss_observations = 0;
        TrainingProfileStageFence();
        const auto metric_start = std::chrono::steady_clock::now();
        TrainingTraceCollector::Instance().RecordNamedTiming(
            "ComputeLoss.loss",
            std::chrono::duration<float, std::milli>(metric_start - loss_start).count());
        if (is_language_modeling) {
            // Training accuracy is sampled on the reporting cadence (batch 1,
            // every log_interval batches, the final batch): the argmax over the
            // vocabulary logits costs ~10% of a step (owner decision
            // 2026-09-26, TOFIX118 P8). The loss weighting still counts every
            // batch's valid tokens; validation accuracy stays exact.
            batch_loss_observations = CountValidTargetTokens(targets, ignore_index);
            if (ShouldReportTrainingBatch(config_, batch_num, static_cast<int>(total_batches), false)) {
                const auto accuracy_count = CountNextTokenAccuracyFromLogits(
                    predictions, targets, ignore_index);
                TrainingTraceCollector::Instance().RecordNamedTiming(
                    "ComputeLoss.accuracy",
                    std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - metric_start).count());
                aggregate_metrics.total_tokens += accuracy_count.valid;
                aggregate_metrics.correct_tokens += accuracy_count.correct;
                aggregate_metrics.token_accuracy =
                    aggregate_metrics.total_tokens == 0 ? 0.0 :
                        static_cast<double>(aggregate_metrics.correct_tokens) /
                        static_cast<double>(aggregate_metrics.total_tokens);
            }
        } else {
            const auto batch_metrics = ComputeSequenceTagMetricsFromLogits(
                predictions, targets, sequence_id_to_label_, ignore_index);
            batch_loss_observations = batch_metrics.total_tokens;
            AccumulateSequenceTagMetrics(aggregate_metrics, batch_metrics);
            FinalizeSequenceTagMetricRates(aggregate_metrics);
        }
        const float loss_weight = LossAggregationWeight(
            *loss_, batch_loss_observations);
        epoch_loss += batch_loss * loss_weight;
        loss_weight_sum += loss_weight;
        // Loss plus the per-batch accuracy readback (both wait for the device).
        TrainingTraceCollector::Instance().RecordStageTiming(
            TrainingTraceStage::ComputeLoss,
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - loss_start).count());

        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::Backward, epoch, batch_num,
            static_cast<int>(total_batches), batch_loss);
        const auto backward_start = std::chrono::steady_clock::now();
        Backward(predictions, targets);
        TrainingProfileStageFence();
        const auto backward_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - backward_start).count();
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::Backward, epoch, batch_num,
            static_cast<int>(total_batches), batch_loss, 0.0f, backward_ms);

        const float current_loss = FinalizeAggregatedLoss(
            *loss_, epoch_loss, loss_weight_sum);
        const float current_acc =
            static_cast<float>(aggregate_metrics.token_accuracy);
        const float current_f1 =
            static_cast<float>(aggregate_metrics.entity_f1);

        AccumulateGradientsAndMaybeStep(
            epoch, batch_num, static_cast<int>(total_batches),
            batch_loss, current_acc, loss_weight, nullptr,
            batcher.IsEpochComplete());

        UpdateMetrics([batch_num,
                       current_loss,
                       current_acc,
                       current_f1,
                       token_count = aggregate_metrics.total_tokens]
                      (TrainingMetrics& m) {
            m.current_batch = batch_num;
            m.train_loss = current_loss;
            m.train_accuracy = current_acc;
            m.train_token_accuracy = current_acc;
            m.train_entity_f1 = current_f1;
            m.train_token_count = token_count;
        });

        if (ShouldLogTrainingBatch(config_, batch_num)) {
            const auto now = std::chrono::steady_clock::now();
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - epoch_start_time).count();
            const float elapsed_s = elapsed_ms / 1000.0f;
            const float rate = elapsed_ms > 0
                ? (batch_num * 1000.0f / static_cast<float>(elapsed_ms))
                : 0.0f;
            const auto snapshot = GetMetrics();
            // Entity F1 is a token-tagging metric; a language model has no entities.
            const std::string entity_f1 = config_.sequence_batch.create_causal_lm_targets
                ? std::string()
                : fmt::format(" entity_f1={:.2f}%", current_f1 * 100.0f);
            spdlog::info("Epoch {} [{}/{}] seq_loss={:.4f} "
                         "token_acc={:.2f}%{} "
                         "({:.1f}s, {:.1f} batches/s) lr={:.3g}{}",
                         epoch, batch_num, total_batches, current_loss,
                         current_acc * 100.0f, entity_f1,
                         elapsed_s, rate,
                         snapshot.learning_rate > 0.0 ? snapshot.learning_rate
                                                      : static_cast<double>(config_.learning_rate),
                         config_.grad_clip_norm > 0.0f
                             ? fmt::format(" grad_norm={:.3g}", snapshot.grad_norm) : std::string());
        }

        if (ShouldReportTrainingBatch(config_, batch_num, static_cast<int>(total_batches), false) &&
            ReportWindow::Ends(epoch, batch_num)) {
            const float window_loss = report_window.Loss(loss_->GetReduction(), current_loss, loss_weight_sum);
            const float window_acc = report_window.Accuracy(aggregate_metrics.correct_tokens,
                                                            aggregate_metrics.total_tokens, current_acc);
            UpdateMetrics([window_loss, window_acc](TrainingMetrics& m) {
                m.report_loss = window_loss;
                m.report_accuracy = window_acc;
            });
        }
        NotifyPluginBatch(false, epoch, batch_num, static_cast<int>(total_batches), batch_loss, current_acc);
        if (batch_cb) {
            CrashRunRecorder::Instance().MarkStage(
                TrainingTraceStage::BatchCallback, epoch, batch_num,
                static_cast<int>(total_batches), batch_loss, current_acc);
            TrainingTraceCollector::Instance().RecordStage(
                TrainingTraceStage::BatchCallback, epoch, batch_num,
                static_cast<int>(total_batches), batch_loss, current_acc);
            // The epoch's running loss with its running accuracy, as the
            // Arrow epoch reports them (the batch's own loss went here, beside
            // the running accuracy: ORA-33).
            batch_cb(epoch, batch_num, static_cast<int>(total_batches),
                     current_loss, current_acc);
        }

        // Mid-epoch resume checkpoint (TOFIX118 P4e-2): every N optimizer
        // steps, only on a completed step (no accumulated gradients pending)
        // and not on the epoch's last batch (the epoch-end checkpoint covers it).
        if (resume_every_steps_ > 0 && !resume_root_.empty() && gradient_accumulated_batches_ == 0 &&
            !batcher.IsEpochComplete() && !ShouldStop()) {
            const int steps = GetMetrics().optimizer_step_count;
            if (steps > 0 && steps % resume_every_steps_ == 0 && steps != last_mid_epoch_checkpoint_step_) {
                last_mid_epoch_checkpoint_step_ = steps;
                TrainingEpochProgress progress;
                progress.epoch = epoch;
                progress.next_batch = batch_num;
                progress.epoch_loss = epoch_loss;
                progress.loss_weight_sum = loss_weight_sum;
                progress.sample_count = sample_count;
                progress.metrics = aggregate_metrics;
                SaveResumeCheckpoint(epoch - 1, progress);
            }
        }

        // Generation previews every N optimizer steps (TOFIX159), on a
        // completed step; the epoch's last batch is covered by the epoch end.
        if (generation_preview_ && gradient_accumulated_batches_ == 0 &&
            !batcher.IsEpochComplete() && !ShouldStop()) {
            const long long steps = GetMetrics().optimizer_step_count;
            if (steps != last_generation_preview_step_ &&
                ShouldRunPreviewAfterStep(config_.generation_preview, steps)) {
                last_generation_preview_step_ = steps;
                GenerationPreviewPoint point;
                point.kind = "step";
                point.epoch = epoch - 1;
                point.total_epochs = resume_total_epochs_;
                point.step = steps;
                RunGenerationPreview(point);
            }
        }
    }

    FinalizeSequenceTagMetricRates(aggregate_metrics);
    const float final_loss = FinalizeAggregatedLoss(
        *loss_, epoch_loss, loss_weight_sum);
    const float final_acc =
        static_cast<float>(aggregate_metrics.token_accuracy);
    const float final_f1 =
        static_cast<float>(aggregate_metrics.entity_f1);

    UpdateMetrics([final_loss,
                   final_acc,
                   final_f1,
                   token_count = aggregate_metrics.total_tokens]
                  (TrainingMetrics& m) {
        m.train_loss = final_loss;
        m.train_accuracy = final_acc;
        m.train_token_accuracy = final_acc;
        m.train_entity_f1 = final_f1;
        m.train_token_count = token_count;
    });
    CrashRunRecorder::Instance().MarkStage(
        TrainingTraceStage::EpochComplete, epoch, batch_num,
        static_cast<int>(total_batches), final_loss, final_acc);
    TrainingTraceCollector::Instance().RecordStage(
        TrainingTraceStage::EpochComplete, epoch, batch_num,
        static_cast<int>(total_batches), final_loss, final_acc);

    spdlog::debug("TrainingExecutor: sequence epoch {} consumed {} samples",
                  epoch, sample_count);
}

bool TrainingExecutor::RunValidationSequence(ISequenceBatcher& batcher) {
    // An empty validation partition (e.g. a ratio split that rounds to zero
    // units) is no validation: reporting its loss as 0 would make epoch 1 the
    // "best" checkpoint and restore it at the end.
    const bool has_validation = batcher.HasPhase(BatcherPhase::Val) && batcher.GetNumSamples() > 0;
    const auto evaluation = has_validation ? EvaluateSequenceBatcher(batcher) : SequenceEvaluationMetrics{};
    if (evaluation.token_count == 0) {
        if (!empty_validation_reported_) {
            empty_validation_reported_ = true;
            spdlog::warn("TrainingExecutor: the validation partition is empty; this run has no validation "
                         "metrics (check the Data Split ratios against the number of documents)");
            TrainingTraceCollector::Instance().RecordRuntimeWarning(
                "TrainingExecutor.Validation", "validation partition is empty");
        }
        return false;
    }
    UpdateMetrics([evaluation](TrainingMetrics& m) {
        m.val_loss = evaluation.loss;
        m.val_accuracy = evaluation.accuracy;
        m.has_validation_metrics = true;
        m.val_token_accuracy = evaluation.accuracy;
        m.val_entity_f1 = evaluation.entity_f1;
        m.val_token_count = evaluation.token_count;
    });
    return true;
}

TrainingExecutor::SequenceEvaluationMetrics
TrainingExecutor::EvaluateSequenceBatcher(ISequenceBatcher& batcher) {
    float evaluation_loss = 0.0f;
    float loss_weight_sum = 0.0f;
    SequenceTagMetrics aggregate_metrics;

    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        if (ShouldStop()) break;

        SequenceBatch batch = batcher.GetNextSequenceBatch();
        if (!batch.IsValid()) break;
        if (!batch.IsSupervised()) {
            throw std::runtime_error(
                "TrainingExecutor: sequence validation batch is missing tag_ids or target_ids");
        }
        const bool is_language_modeling = batch.HasTargetIds();
        const Tensor& targets =
            is_language_modeling ? batch.target_ids : batch.tag_ids;
        const int64_t ignore_index = is_language_modeling
            ? config_.sequence_batch.target_ignore_index
            : config_.sequence_batch.ignore_index;

        Tensor model_input = BuildSequenceModelInput(batch, config_);
        Tensor predictions = Forward(model_input);
        const float batch_loss = ComputeLoss(predictions, targets);
        if (!std::isfinite(batch_loss)) {
            throw std::runtime_error(
                "TrainingExecutor: sequence evaluation loss is not finite");
        }
        size_t batch_loss_observations = 0;
        if (is_language_modeling) {
            const auto accuracy_count = CountNextTokenAccuracyFromLogits(
                predictions, targets, ignore_index);
            batch_loss_observations = accuracy_count.valid;
            aggregate_metrics.total_tokens += accuracy_count.valid;
            aggregate_metrics.correct_tokens += accuracy_count.correct;
            aggregate_metrics.token_accuracy =
                aggregate_metrics.total_tokens == 0 ? 0.0 :
                    static_cast<double>(aggregate_metrics.correct_tokens) /
                    static_cast<double>(aggregate_metrics.total_tokens);
        } else {
            const auto batch_metrics = ComputeSequenceTagMetricsFromLogits(
                predictions, targets, sequence_id_to_label_, ignore_index);
            batch_loss_observations = batch_metrics.total_tokens;
            AccumulateSequenceTagMetrics(aggregate_metrics, batch_metrics);
        }
        const float loss_weight = LossAggregationWeight(
            *loss_, batch_loss_observations);
        evaluation_loss += batch_loss * loss_weight;
        loss_weight_sum += loss_weight;
    }

    FinalizeSequenceTagMetricRates(aggregate_metrics);
    SequenceEvaluationMetrics evaluation;
    evaluation.loss = FinalizeAggregatedLoss(
        *loss_, evaluation_loss, loss_weight_sum);
    evaluation.accuracy =
        static_cast<float>(aggregate_metrics.token_accuracy);
    evaluation.entity_f1 =
        static_cast<float>(aggregate_metrics.entity_f1);
    evaluation.token_count = aggregate_metrics.total_tokens;
    return evaluation;
}

// =============================================================================
// Arrow-specific training methods
// =============================================================================

void TrainingExecutor::RunTrainingEpochArrow(
    IBatcher& batcher,
    int epoch,
    BatchCallback batch_cb)
{
    spdlog::debug("RunTrainingEpochArrow: Entered, epoch={}", epoch);

    float epoch_loss = 0.0f;
    float loss_weight_sum = 0.0f;
    const bool regression_metrics = UsesRegressionMetrics(config_);
    RegressionMetricAccumulator regression(
        &config_.regression_target_transform);
    Tensor device_loss_sum;
    bool device_loss_sum_initialized = false;
    Tensor device_loss_weight_sum;
    bool device_loss_weight_sum_initialized = false;
    Tensor device_accuracy_counts;
    bool device_accuracy_counts_initialized = false;
    const auto metric_ignore_index = ClassificationMetricIgnoreIndex(config_);
    int batch_num = 0;
    float current_loss = 0.0f;
    float current_acc = 0.0f;
    ReportWindow report_window;
    double fetch_total_ms = 0.0;
    double fetch_max_ms = 0.0;

    spdlog::debug("RunTrainingEpochArrow: Getting num batches");
    size_t total_batches = batcher.GetNumBatches();
    spdlog::debug("RunTrainingEpochArrow: total_batches={}", total_batches);
    AttachGraphScheduleIfPending(total_batches);

    UpdateMetrics([total_batches](TrainingMetrics& m) {
        m.total_batches = static_cast<int>(total_batches);
        m.current_batch = 0;
    });

    // Epoch wall-clock start for the periodic progress log below.
    // Without per-batch logging the training run goes completely
    // silent between the first-batch debug dump and the epoch-end
    // summary, which can be 100+ seconds on a real dataset - making
    // it impossible to tell "alive but slow" from "hung". This is
    // the fix for the tofix.md entry "Training logs silent mid-epoch".
    const auto epoch_start_time = std::chrono::steady_clock::now();

    // The epoch's order comes from its own seed (set just before, from
    // (run seed, epoch)), as in RunTrainingEpochSequence. Without this Reset
    // the seed took effect only at the epoch's end: epoch 1 trained in the
    // batcher's construction order and epoch k in epoch k-1's, so a resumed
    // run did not replay its data order (TOFIX228 1.6, the level 3 oracle).
    batcher.Reset();

    spdlog::debug("RunTrainingEpochArrow: Entering batch loop");
    while (!batcher.IsEpochComplete()) {
        if (ShouldStop()) break;
        if (!WaitWhilePaused()) break;

        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::GetNextBatch, epoch, batch_num + 1,
            static_cast<int>(total_batches));
        const auto fetch_start = std::chrono::steady_clock::now();
        Batch batch = batcher.GetNextBatch();
        TrainingProfileStageFence();
        const double fetch_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - fetch_start).count();
        if (!batch.IsValid()) break;

        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::GetNextBatch, epoch, batch_num + 1,
            static_cast<int>(total_batches), 0.0f, 0.0f,
            static_cast<float>(fetch_ms));

        batch_num++;
        fetch_total_ms += fetch_ms;
        fetch_max_ms = std::max(fetch_max_ms, fetch_ms);
        NotifyPluginBatch(true, epoch, batch_num, static_cast<int>(total_batches), 0.0f, 0.0f);

        // Forward pass through model
        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::Forward, epoch, batch_num,
            static_cast<int>(total_batches));
        const auto forward_start = std::chrono::steady_clock::now();
        Tensor predictions = ForwardBatch(batch);
        TrainingProfileStageFence();
        const auto forward_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - forward_start).count();
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::Forward, epoch, batch_num,
            static_cast<int>(total_batches), 0.0f, 0.0f, forward_ms);

        // DEBUG: Log sample values for first batch of first epoch.
        if (epoch == 1 && batch_num == 1 &&
            !ShouldMaterializeFirstBatchDebugSamples(config_)) {
            RecordSkippedFirstBatchDebugSampleDump();
        } else if (epoch == 1 && batch_num == 1) {
            const ScopedArrayFireHostSyncAttribution debug_sync_attribution(
                ArrayFireHostSyncCategory::DebugSampleDump,
                "TrainingExecutor::FirstArrowBatchDebugSampleDump");
            if (batch.HasSparseFeatures()) {
                const auto& sparse = *batch.sparse_features;
                const double cells = static_cast<double>(sparse.rows) *
                                     static_cast<double>(sparse.columns);
                const double density = cells > 0.0
                    ? static_cast<double>(sparse.values.size()) / cells
                    : 0.0;
                spdlog::info(
                    "DEBUG Arrow: Sparse CSR input rows={}, features={}, "
                    "nnz={}, density={:.6f}",
                    sparse.rows,
                    sparse.columns,
                    sparse.values.size(),
                    density);
            } else {
                const float* input_data = batch.data.ReadData<float>();
                float min_input = input_data[0], max_input = input_data[0];
                const auto& input_shape = batch.data.Shape();
                if (input_shape.size() >= 2) {
                    size_t input_size = input_shape[0] * input_shape[1];
                    for (size_t i = 1;
                         i < std::min(input_size, size_t(1000));
                         ++i) {
                        min_input = std::min(min_input, input_data[i]);
                        max_input = std::max(max_input, input_data[i]);
                    }
                    spdlog::info(
                        "DEBUG Arrow: Input data range: [{:.4f}, {:.4f}]",
                        min_input,
                        max_input);
                }
            }

            // Debug labels
            const auto& label_shape = batch.labels.Shape();
            std::string shape_str;
            for (auto d : label_shape) shape_str += std::to_string(d) + " ";
            spdlog::info("DEBUG Arrow: Label shape: [{}], output_size={}", shape_str, config_.output_size);

            size_t label_count = 0;
            if (!label_shape.empty()) {
                label_count = 1;
                for (size_t dim : label_shape) {
                    label_count *= dim;
                }
            }
            if (label_count > 0) {
                const size_t sample_count = std::min<size_t>(label_count, 3);
                std::string label_str = "  [";
                if (batch.labels.GetDataType() == DataType::Int32) {
                    const int32_t* label_data =
                        batch.labels.ReadData<int32_t>();
                    for (size_t i = 0; i < sample_count; ++i) {
                        label_str += fmt::format("{}", label_data[i]);
                        if (i + 1 < sample_count) label_str += ", ";
                    }
                } else {
                    const float* label_data =
                        batch.labels.ReadData<float>();
                    for (size_t i = 0; i < sample_count; ++i) {
                        label_str += fmt::format("{:.1f}", label_data[i]);
                        if (i + 1 < sample_count) label_str += ", ";
                    }
                }
                label_str += "]";
                spdlog::info("DEBUG Arrow: First label values: {}", label_str);
            } else {
                spdlog::error("DEBUG Arrow: Labels tensor is empty or invalid!");
            }

            // Debug predictions
            const auto& pred_shape = predictions.Shape();
            std::string pred_shape_str;
            for (auto d : pred_shape) pred_shape_str += std::to_string(d) + " ";
            spdlog::info("DEBUG Arrow: Predictions shape: [{}]", pred_shape_str);
        }

        // Compute loss
        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::ComputeLoss, epoch, batch_num,
            static_cast<int>(total_batches));
        const auto loss_start = std::chrono::steady_clock::now();
        float batch_loss = current_loss;
        std::string loss_status = "device_resident";
        LossAggregationWeightValue loss_weight;
        if (regression_metrics) {
            batch_loss = ComputeLoss(predictions, batch.labels);
            range_batch_loss_ = batch_loss;
            loss_weight = ResolveLossAggregationWeight(*loss_, batch.size);
            loss_weight_sum += loss_weight.host;
            epoch_loss += batch_loss * loss_weight.host;
            loss_status = std::isfinite(batch_loss) ? "ok" : "failed";
        } else {
            Tensor loss_tensor = ComputeLossTensor(predictions, batch.labels);
            if (range_test_) {
                // The range test reads every batch's loss (the run is short).
                const ScopedArrayFireHostSyncAttribution range_sync_attribution(
                    ArrayFireHostSyncCategory::LossScalarReadback,
                    "TrainingExecutor::RangeTestBatchLoss");
                range_batch_loss_ = loss_tensor.ReadData<float>()[0];
            }
            loss_weight = ResolveLossAggregationWeight(*loss_, batch.size);
            AccumulateWeightedDeviceLoss(
                device_loss_sum, device_loss_sum_initialized,
                device_loss_weight_sum, device_loss_weight_sum_initialized,
                loss_tensor, loss_weight);
            if (loss_weight.device == nullptr) {
                loss_weight_sum += loss_weight.host;
            }
        }
        TrainingProfileStageFence();
        const auto loss_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - loss_start).count();
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::ComputeLoss, epoch, batch_num,
            static_cast<int>(total_batches), batch_loss, 0.0f, loss_ms,
            loss_status,
            loss_status == "failed" ? "Training loss became NaN or Inf." : "");

        // Compute accuracy
        auto metrics_start = std::chrono::steady_clock::now();
        if (regression_metrics) {
            AddRegressionMetricScalars(
                regression,
                predictions,
                batch.labels,
                batch.size,
                config_.output_size,
                config_);
        } else {
            const auto accuracy_scalar = BuildClassificationDecisionScalar(
                predictions, batch.labels, batch.size, config_.output_size,
                ClassificationDecisionModeForLoss(config_.loss_type, config_.metric_mining),
                metric_ignore_index, config_.pair_decision_threshold);
            AccumulateDeviceClassificationCounts(
                device_accuracy_counts,
                device_accuracy_counts_initialized,
                accuracy_scalar.counts);
        }
        TrainingProfileStageFence();
        float metrics_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - metrics_start).count();

        // Backward pass
        CrashRunRecorder::Instance().MarkStage(
            TrainingTraceStage::Backward, epoch, batch_num,
            static_cast<int>(total_batches), batch_loss);
        const auto backward_start = std::chrono::steady_clock::now();
        BackwardBatch(predictions, batch.labels, batch);
        TrainingProfileStageFence();
        const auto backward_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - backward_start).count();
        TrainingTraceCollector::Instance().RecordStage(
            TrainingTraceStage::Backward, epoch, batch_num,
            static_cast<int>(total_batches), batch_loss, 0.0f, backward_ms);

        // The report interval's reads count as the batch's metric work.
        metrics_start = std::chrono::steady_clock::now();
        const bool should_report = ShouldReportTrainingBatch(
            config_, batch_num, static_cast<int>(total_batches),
            batcher.IsEpochComplete());
        if (!regression_metrics && should_report) {
            current_loss = ReadAccumulatedLoss(
                device_loss_sum, *loss_, loss_weight_sum,
                device_loss_weight_sum_initialized
                    ? &device_loss_weight_sum
                    : nullptr);
            const auto accuracy_count = ReadClassificationDecisionScalar(
                ClassificationDecisionScalar{device_accuracy_counts},
                "TrainingExecutor::ReadAccumulatedAccuracy");
            current_acc = accuracy_count.total > 0
                ? static_cast<float>(accuracy_count.correct) /
                      static_cast<float>(accuracy_count.total)
                : 0.0f;
            batch_loss = current_loss;
            if (ReportWindow::Ends(epoch, batch_num)) {
                double weight = loss_weight_sum;
                if (device_loss_weight_sum_initialized) {
                    const ScopedArrayFireHostSyncAttribution weight_sync_attribution(
                        ArrayFireHostSyncCategory::LossScalarReadback,
                        "TrainingExecutor::ReportWindowWeight");
                    weight = device_loss_weight_sum.ReadData<float>()[0];
                }
                const float window_loss = report_window.Loss(loss_->GetReduction(), current_loss, weight);
                const float window_acc =
                    report_window.Accuracy(accuracy_count.correct, accuracy_count.total, current_acc);
                UpdateMetrics([window_loss, window_acc](TrainingMetrics& m) {
                    m.report_loss = window_loss;
                    m.report_accuracy = window_acc;
                });
            }
        } else if (regression_metrics) {
            current_loss = FinalizeAggregatedLoss(
                *loss_, epoch_loss, loss_weight_sum);
            if (should_report && ReportWindow::Ends(epoch, batch_num)) {
                const float window_loss = report_window.Loss(loss_->GetReduction(), current_loss, loss_weight_sum);
                UpdateMetrics([window_loss](TrainingMetrics& m) { m.report_loss = window_loss; });
            }
        }

        // A NaN or infinite loss fails the run, before the optimizer step, as
        // the sequence loop does (TOFIX223 0.6). The classification loss is
        // summed on the device and read on the report interval (always on an
        // epoch's last batch), so it is checked there: no extra device sync.
        // A learning rate range test ends on a non-finite loss itself (its
        // Record, after the step): that is its result, not a failure.
        if (!range_test_ && (regression_metrics || should_report)) {
            const float checked_loss = regression_metrics ? batch_loss : current_loss;
            if (!std::isfinite(checked_loss)) {
                throw std::runtime_error("the training loss became " +
                                         std::string(std::isnan(checked_loss) ? "NaN" : "infinite") +
                                         " at epoch " + std::to_string(epoch) + ", batch " +
                                         std::to_string(batch_num) +
                                         " (a learning rate too high, or NaN / infinite values in the data)");
            }
        }

        // Update metrics
        const float current_mae = regression.Mae();
        const float current_rmse = regression.Rmse();
        metrics_ms += std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - metrics_start).count();
        TrainingTraceCollector::Instance().RecordStageTiming(
            TrainingTraceStage::Metrics, metrics_ms);

        AccumulateGradientsAndMaybeStep(
            epoch, batch_num, static_cast<int>(total_batches),
            batch_loss, current_acc, loss_weight.host, loss_weight.device,
            batcher.IsEpochComplete());

        UpdateMetrics([batch_num, current_loss, current_acc,
                       current_mae, current_rmse](TrainingMetrics& m) {
            m.current_batch = batch_num;
            m.train_loss = current_loss;
            m.train_accuracy = current_acc;
            m.train_mae = current_mae;
            m.train_rmse = current_rmse;
        });

        // Periodic progress log so the user knows training is alive.
        // Fires on batch 1 (so they see immediate feedback that the
        // loop entered) and every 50 batches after. Throughput is
        // computed against epoch_start_time so the "batches/s" reading
        // naturally warms up as the batcher + GPU pools stabilize.
        if (ShouldLogTrainingBatch(config_, batch_num)) {
            const auto now = std::chrono::steady_clock::now();
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now - epoch_start_time).count();
            const float elapsed_s = elapsed_ms / 1000.0f;
            const float rate = elapsed_ms > 0
                ? (batch_num * 1000.0f / static_cast<float>(elapsed_ms))
                : 0.0f;
            if (regression_metrics) {
                spdlog::info(
                    "Epoch {} [{}/{}] loss={:.4f} mae={:.4f} rmse={:.4f} "
                    "({:.1f}s, {:.1f} batches/s)",
                    epoch, batch_num, total_batches,
                    current_loss, current_mae, current_rmse,
                    elapsed_s, rate);
            } else {
                spdlog::info("Epoch {} [{}/{}] loss={:.4f} acc={:.2f}% "
                             "({:.1f}s, {:.1f} batches/s)",
                             epoch, batch_num, total_batches,
                             current_loss, current_acc * 100.0f,
                             elapsed_s, rate);
            }
        }

        NotifyPluginBatch(false, epoch, batch_num, static_cast<int>(total_batches), batch_loss, current_acc);
        // Batch callback
        if (batch_cb) {
            CrashRunRecorder::Instance().MarkStage(
                TrainingTraceStage::BatchCallback, epoch, batch_num,
                static_cast<int>(total_batches), batch_loss, current_acc);
            TrainingTraceCollector::Instance().RecordStage(
                TrainingTraceStage::BatchCallback, epoch, batch_num,
                static_cast<int>(total_batches), batch_loss, current_acc);
            const auto callback_start = std::chrono::steady_clock::now();
            batch_cb(epoch, batch_num, static_cast<int>(total_batches), current_loss, current_acc);
            TrainingTraceCollector::Instance().RecordStageTiming(
                TrainingTraceStage::BatchCallback,
                std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - callback_start).count());
        }
    }

    // Final epoch metrics
    float final_loss = current_loss;
    float final_acc = current_acc;
    const float final_mae = regression.Mae();
    const float final_rmse = regression.Rmse();

    UpdateMetrics([final_loss, final_acc, final_mae, final_rmse](TrainingMetrics& m) {
        m.train_loss = final_loss;
        m.train_accuracy = final_acc;
        m.train_mae = final_mae;
        m.train_rmse = final_rmse;
    });
    if (batch_num > 0) {
        spdlog::info(
            "Arrow loader timing epoch {}: batches={}, avg_fetch={:.2f} ms, max_fetch={:.2f} ms",
            epoch,
            batch_num,
            fetch_total_ms / static_cast<double>(batch_num),
            fetch_max_ms);
    }
    CrashRunRecorder::Instance().MarkStage(
        TrainingTraceStage::EpochComplete, epoch, batch_num,
        static_cast<int>(total_batches), final_loss, final_acc);
    TrainingTraceCollector::Instance().RecordStage(
        TrainingTraceStage::EpochComplete, epoch, batch_num,
        static_cast<int>(total_batches), final_loss, final_acc);
}

ObjectiveEvaluationMetrics TrainingExecutor::EvaluateArrowBatcher(
    IBatcher& batcher) {
    float val_loss = 0.0f;
    float loss_weight_sum = 0.0f;
    Tensor device_loss_sum;
    bool device_loss_sum_initialized = false;
    Tensor device_loss_weight_sum;
    bool device_loss_weight_sum_initialized = false;
    const bool regression_metrics = UsesRegressionMetrics(config_);
    RegressionMetricAccumulator regression(
        &config_.regression_target_transform);
    int correct = 0;
    int total = 0;
    const auto metric_ignore_index = ClassificationMetricIgnoreIndex(config_);
    int batch_num = 0;
    double fetch_total_ms = 0.0;
    double fetch_max_ms = 0.0;

    batcher.Reset();

    while (!batcher.IsEpochComplete()) {
        if (ShouldStop()) break;

        const auto fetch_start = std::chrono::steady_clock::now();
        Batch batch = batcher.GetNextBatch();
        const double fetch_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - fetch_start).count();
        if (!batch.IsValid()) break;

        batch_num++;
        fetch_total_ms += fetch_ms;
        fetch_max_ms = std::max(fetch_max_ms, fetch_ms);

        // Forward pass only (no backprop)
        Tensor predictions = ForwardBatch(batch);

        // Compute loss
        if (regression_metrics) {
            const float batch_loss = ComputeLoss(predictions, batch.labels);
            const float loss_weight = LossAggregationWeight(*loss_, batch.size);
            val_loss += batch_loss * loss_weight;
            loss_weight_sum += loss_weight;
        } else {
            Tensor loss_tensor = ComputeLossTensor(predictions, batch.labels);
            const auto loss_weight =
                ResolveLossAggregationWeight(*loss_, batch.size);
            AccumulateWeightedDeviceLoss(
                device_loss_sum, device_loss_sum_initialized,
                device_loss_weight_sum, device_loss_weight_sum_initialized,
                loss_tensor, loss_weight);
            if (loss_weight.device == nullptr) {
                loss_weight_sum += loss_weight.host;
            }
        }

        // Compute accuracy
        if (regression_metrics) {
            AddRegressionMetricScalars(
                regression,
                predictions,
                batch.labels,
                batch.size,
                config_.output_size,
                config_);
        } else {
            const auto accuracy_count = CountClassificationDecisionScalars(
                predictions, batch.labels, batch.size, config_.output_size,
                ClassificationDecisionModeForLoss(config_.loss_type, config_.metric_mining),
                metric_ignore_index, config_.pair_decision_threshold);
            correct += static_cast<int>(accuracy_count.correct);
            total += static_cast<int>(accuracy_count.total);
        }
    }

    float final_loss = 0.0f;
    if (regression_metrics) {
        final_loss = FinalizeAggregatedLoss(
            *loss_, val_loss, loss_weight_sum);
    } else if (device_loss_sum_initialized) {
        final_loss = ReadAccumulatedLoss(
            device_loss_sum,
            *loss_,
            loss_weight_sum,
            device_loss_weight_sum_initialized
                ? &device_loss_weight_sum
                : nullptr,
            "TrainingExecutor::ReadValidationLoss");
    }
    if (batch_num > 0 && !std::isfinite(final_loss)) {
        // As the sequence evaluation does: early stopping and the best model
        // cannot use a NaN or infinite loss (TOFIX223 0.6).
        throw std::runtime_error("the evaluation loss became " +
                                 std::string(std::isnan(final_loss) ? "NaN" : "infinite") +
                                 " (NaN / infinite values in the evaluation data, or a diverged model)");
    }
    float final_acc = total > 0 ? static_cast<float>(correct) / total : 0.0f;

    if (batch_num > 0) {
        spdlog::info(
            "Arrow loader timing validation: batches={}, avg_fetch={:.2f} ms, max_fetch={:.2f} ms",
            batch_num,
            fetch_total_ms / static_cast<double>(batch_num),
            fetch_max_ms);
    }

    return {final_loss, final_acc, regression.Mae(), regression.Rmse()};
}

void TrainingExecutor::RunValidationArrow(IBatcher& batcher) {
    const auto evaluation = EvaluateArrowBatcher(batcher);

    UpdateMetrics([evaluation](TrainingMetrics& m) {
        m.val_loss = evaluation.loss;
        m.val_accuracy = evaluation.accuracy;
        m.val_mae = evaluation.mae;
        m.val_rmse = evaluation.rmse;
        m.has_validation_metrics = true;
    });
}

} // namespace cyxwiz
