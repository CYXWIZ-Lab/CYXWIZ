#include "training_executor.h"
#include "studio_live_debug.h"
#include "studio_health.h"
#include "studio_live_pins.h"
#include "backward_history.h"
#include "update_capture.h"
#include "user_folders.h"
#include "training_report_window.h"
#include "metric_accumulator.h"
#include "training_pass.h"
#include "preference_step.h"
#include <set>
#include <cyxwiz/optimizers/adam.h>
#include "optimizer_step.h"
#include "path_text.h"
#include "training_generation_preview.h"
#include "spatial_batch_layout.h"
#include "spatial_sequential_head.h"
#include "classification_decision.h"
#include "metric_learning_evaluation.h"
#include "metric_learning_sampling.h"
#include "speaker_layers.h"
#include "sha256_digest.h"
#include "weight_start.h"
#include "layer_capture_store.h"
#include "dense_chain_runner.h"
#include "sequence_arrow_batcher.h"
#include "crash_run_recorder.h"
#include "error_codes.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "gradient_window_weights.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "core/tensor_math_utils.h"
#include "training_profile_fence.h"
#include <cyxwiz/debug_hooks.h>
#include <cyxwiz/linear_execution.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/utilities.h>
#include "execution_device_context.h"
#include "execution_device_preferences.h"
#include "compute_path_record.h"
#include "execution_placement_plan.h"
#include "training_trace_collector.h"
#include "probe_diagnostics.h"
#include "training_activity.h"
#include "batch_size_try.h"
#include "backend_placement_capabilities.h"
#include "model_builder.h"
#include "run_execution_device.h"
#include "input_as_answer.h"
#include "normalize_from_training.h"
#include "table_feature_order.h"
#include "normalize_statistics.h"
#include "runtime_log_run_context.h"
#include "sequence_tag_metrics.h"
#include "training_batcher_setup.h"
#include "sample_trace_sources.h"
#include "image_dataset_batcher.h"
#include "sample_trace_partition.h"
#include "training_parameter_contract.h"
#include "../plugin/registries/plugin_training_hook_manager.h"
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <algorithm>
#include <filesystem>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <cstdio>
#include <utility>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

// The longest a try of a batch size looks for the data's longest row
constexpr std::chrono::seconds kLongestTryReading{15};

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

// A batch stage in the run's trace (TOFIX242 2.2b, TRN-07): its time goes into
// the stage's counters on every batch; a full event (the device, the memory
// held, the stage's values) only on a report batch, where the loss and metrics
// are read. Every batch built one, with two memory queries.
void TraceBatchStage(bool full_event, TrainingTraceStage stage, int epoch, int batch, int total_batches,
                     float loss = 0.0f, float accuracy = kNoAccuracy, float duration_ms = 0.0f,
                     const std::string& status = "ok", const LoaderSample* loader = nullptr) {
    auto& trace = TrainingTraceCollector::Instance();
    if (full_event) {
        trace.RecordStage(stage, epoch, batch, total_batches, loss, accuracy, duration_ms, status, "", loader);
    } else {
        trace.RecordStageTiming(stage, duration_ms);
    }
}

using training_detail::DeviceGradientWeights;
using training_detail::HostGradientWeights;
using training_detail::NextGradientWeights;

Tensor EvaluatedGradient(af::array result, const Tensor& like) {
    result.eval();
    return tensor_math_utils::FromElementwiseArray(result, like.Shape());
}

// Fuse scaling and addition into one device expression per parameter.
Tensor AddGradient(Tensor&& gradient, const Tensor* previous, const HostGradientWeights* host,
                   const DeviceGradientWeights* device) {
    if (!device && !host) return previous ? *previous + gradient : std::move(gradient);  // Sum reduction
    if (!previous && host && host->current == 1.f) return std::move(gradient);
    if (gradient.NumElements() == 0) return std::move(gradient);
    const af::array values = tensor_math_utils::ElementwiseArray(gradient);
    if (previous) {
        const af::array old = tensor_math_utils::ElementwiseArray(*previous);
        return EvaluatedGradient(device ? device->Combine(old, values) : host->Combine(old, values), gradient);
    }
    return EvaluatedGradient(device ? device->ScaleCurrent(values) : values * host->current, gradient);
}

// Both reductions are already in optimizer units. Keep a separate
// handle for the optimizer, which may replace gradients during clipping or
// regularization. The window stays intact until the step succeeds. A Tensor
// copy here would also duplicate any current host mirror.
Tensor GradientForStep(const Tensor& value) {
    if (value.NumElements() == 0) return Tensor(value.Shape(), value.GetDataType());
    return tensor_math_utils::FromElementwiseArray(tensor_math_utils::ElementwiseArray(value), value.Shape());
}

// Marks the run's pass for as long as it lives, and back to training when
// it ends (an exception included). `mark` sets the pass in the live metrics.
template <typename Mark>
class PassMark {
public:
    PassMark(Mark mark, TrainingRunPass pass) : mark_(std::move(mark)) { mark_(pass); }
    ~PassMark() { mark_(TrainingRunPass::Train); }
    PassMark(const PassMark&) = delete;
    PassMark& operator=(const PassMark&) = delete;

private:
    Mark mark_;
};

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

} // namespace

// ============================================================================
// TrainingExecutor Implementation
// ============================================================================

RunBatchers RunBatchers::Roles(RoleBatchers built) {
    RunBatchers run;
    run.rows = [built = std::move(built)](const TrainingConfiguration&, int) { return built; };
    return run;
}

RunBatchers RunBatchers::RolesFrom(RoleBatcherFactory build) {
    RunBatchers run;
    run.rows = std::move(build);
    return run;
}

RunBatchers RunBatchers::Table(std::shared_ptr<ArrowDataset> dataset, std::string label_column) {
    RunBatchers run;
    run.rows = [dataset = std::move(dataset), label_column = std::move(label_column)](
                   const TrainingConfiguration& config, int batch_size) {
        return TakeRoleBatchers(BuildArrowTrainingBatchers(config, dataset, label_column, batch_size));
    };
    run.split_table = true;
    return run;
}

RunBatchers RunBatchers::Table(std::shared_ptr<ArrowDataset> dataset, std::string label_column,
                               std::shared_ptr<const LabelPolicy> labels) {
    RunBatchers run;
    run.rows = [dataset = std::move(dataset), label_column = std::move(label_column), labels = std::move(labels)](
                   const TrainingConfiguration& config, int batch_size) {
        return TakeRoleBatchers(BuildArrowTrainingBatchers(config, dataset, label_column, batch_size, &labels));
    };
    run.split_table = true;
    return run;
}

RunBatchers RunBatchers::Table(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column) {
    RunBatchers run;
    run.rows = [dataset = std::move(dataset), label_column = std::move(label_column)](
                   const TrainingConfiguration& config, int batch_size) {
        return TakeRoleBatchers(BuildParquetTrainingBatchers(config, dataset, label_column, batch_size));
    };
    run.split_table = true;
    return run;
}

RunBatchers RunBatchers::Sequence(std::unique_ptr<IBatcher> batcher, std::vector<std::string> labels) {
    RunBatchers run;
    run.sequences = std::move(batcher);
    run.sequence_labels = std::move(labels);
    return run;
}

TrainingExecutor::TrainingExecutor(TrainingConfiguration config, RunBatchers batchers)
    : config_(std::move(config))
    , batchers_(std::move(batchers))
{
    if (batchers_.sequences && config_.sequence_batch.create_causal_lm_targets)
        config_.sequence_batch.expected_token_vocabulary = batchers_.sequence_labels;
    metrics_ = StartMetrics(config_);
    spdlog::info("TrainingExecutor: Created with {}, {} layers, input_size={}, output_size={}",
                 batchers_.sequences ? "a sequence batcher (" + std::to_string(batchers_.sequence_labels.size()) +
                                           " labels)"
                 : batchers_.split_table ? std::string("a table split on the training thread")
                                         : std::string("role batchers"),
                 config_.layers.size(), config_.input_size, config_.output_size);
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
    if (!ResolveRunTargetTransform(config_.regression_target_transform, config_.output_size,
                                   target_transform_error)) {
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

    if (config_.sequence_batch.enabled && !batchers_.sequences) {
        spdlog::error("TrainingExecutor: {}",
                      errors::FormatError(
                          errors::Runtime::UnsupportedNode,
                          SequenceBatchRuntimeUnsupportedMessage()));
        return false;
    }
    if (batchers_.sequences) {
        if (!config_.sequence_batch.enabled) {
            spdlog::error("TrainingExecutor: {}",
                          errors::FormatError(
                              errors::Training::InvalidTrainingSetup,
                              "sequence batch config is not enabled"));
            return false;
        }
        if (batchers_.sequence_labels.empty()) {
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
    // The loss is built once the run's data is known (Train, after its
    // batchers): its class weights come from the run's label policy.
    objective_.reset();
    loss_.reset();
    label_policy_.reset();
    optimizer_ = std::move(built.optimizer);
    scheduler_controller_.reset();
    ConfigureWeightDecayExclusions();
    graph_schedule_pending_ = false;
    graph_schedule_steps_ = 0;
    range_test_.reset();
    range_test_done_ = false;
    health_.reset();
    health_sample_pending_ = false;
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

TrainingExecutor::RoundRunResult TrainingExecutor::TrainRound(const RoundRun& round, int batch_size,
                                                              RunBatchers batchers) {
    // Rounds are the one way an executor trains more than once; an executor
    // that ran Train is not given rounds, and every round reads the same kind
    // of data as the first.
    const bool sequences = batchers.sequences != nullptr;
    std::string refusal;
    if (train_started_.load() && !rounds_) refusal = "this executor has already trained a run";
    else if (resume_enabled_ || !resume_from_.empty()) refusal = "a group's rounds save and resume no checkpoint";
    else if (rounds_ && sequences != rounds_on_sequences_)
        refusal = sequences ? "this executor trains rounds on rows, not token windows"
                            : "this executor trains rounds on token windows, not rows";
    if (!refusal.empty()) {
        RoundRunResult result;
        result.error = refusal;
        return result;
    }
    rounds_ = true;
    rounds_on_sequences_ = sequences;
    batchers_ = std::move(batchers);
    RoundRunResult result = RunRound(round, batch_size);
    batchers_.rows = nullptr;
    batchers_.sequences.reset();
    return result;
}

TrainingExecutor::RoundRunResult TrainingExecutor::TryBatchSize(int batch_size, TriedRows& rows) {
    if (train_started_.load()) {
        RoundRunResult result;
        result.error = "this executor has already trained a run";
        return result;
    }
    tried_rows_ = &rows;
    RoundRunResult result = RunRound(RoundRun{}, batch_size);
    tried_rows_ = nullptr;
    return result;
}

void TrainingExecutor::GiveDeviceBack() {
    model_.reset();
    optimizer_.reset();
    objective_.reset();
    loss_.reset();
    preference_reference_.reset();
    pending_grad_norm_.reset();
    health_.reset();
    last_predictions_ = Tensor();
    gradient_accumulator_.clear();
    gradient_accumulation_device_weight_ = Tensor();
    batchers_ = {};
    // After an out-of-memory error the device may refuse the wait too; what is
    // free goes back all the same.
    const auto free = [](const auto& step) {
        try {
            step();
        } catch (const af::exception& e) {
            spdlog::warn("TrainingExecutor: the device did not take its memory back: {}", e.what());
        }
    };
    free([] { af::sync(); });
    free([] { af::deviceGC(); });
}

TrainingExecutor::RoundRunResult TrainingExecutor::RunRound(const RoundRun& round, int batch_size) {
    RoundRunResult result;
    // A round's stop is its own (RoundRun::should_stop): the session goes on
    // to the next round.
    stop_requested_.store(false);
    round_run_ = &round;
    round_started_ = false;
    round_steps_ = 0;
    round_samples_ = 0;
    round_seconds_ = 0.0;
    // A round waiting for the GPU ends when the round is stopped: its stop
    // flag was cleared above, and the batches that poll should_stop have
    // not started.
    const std::function<bool()> host_cancel = gpu_wait_hooks_.should_cancel;
    if (round.should_stop) {
        gpu_wait_hooks_.should_cancel = [host_cancel, &round] {
            return (host_cancel && host_cancel()) || round.should_stop();
        };
    }
    try {
        Train(round.round, batch_size, [this, &round](int, int, int, float loss, float) {
            if (round.on_progress) round.on_progress(round_steps_, round_samples_, loss);
            if (round.should_stop && round.should_stop()) Stop();
        });
    } catch (const std::exception& e) {
        result.error = e.what();
    }
    gpu_wait_hooks_.should_cancel = host_cancel;
    round_run_ = nullptr;
    round_started_ = false;

    const TrainingMetrics metrics = GetMetrics();
    result.cancelled = metrics.terminal_status == "cancelled";
    result.ok = result.error.empty() && metrics.terminal_status == "completed";
    if (!result.ok && !result.cancelled && result.error.empty()) result.error = metrics.terminal_reason;
    result.steps = round_steps_;
    result.samples = round_samples_;
    result.last_loss = metrics.train_loss;
    result.train_seconds = round_seconds_;
    return result;
}

namespace {

// What a resumed run would leave out that its first part did not, or the other
// way; empty when nothing. The same steps leave other files out once the labels
// file, or what the index measured, says something else of them.
std::string LeftOutFilesChange(const CheckpointDataSplit& recorded, const std::vector<std::string>& now) {
    if (!recorded.known) return {};
    const std::set<std::string> then(recorded.excluded_files.begin(), recorded.excluded_files.end());
    const std::set<std::string> out(now.begin(), now.end());
    std::vector<std::string> differ;
    std::set_symmetric_difference(then.begin(), then.end(), out.begin(), out.end(), std::back_inserter(differ));
    if (differ.empty()) return {};
    return "the graph's steps leave other files out than the checkpoint's run did: '" + differ.front() + "' is " +
           (out.contains(differ.front()) ? "left out now, and was not then" : "used now, and was left out then");
}

}  // namespace

void TrainingExecutor::Train(
    int epochs,
    int batch_size,
    BatchCallback batch_cb,
    EpochCallback epoch_cb,
    TrainingCompleteCallback complete_cb)
{
    // The one-step estimate already holds exclusive access on this thread.
    std::optional<TrainingActivity> activity;
    if (!ScopedProbeDiagnostics::Current() && !activity.emplace()) {
        throw std::runtime_error("An RL run or memory estimate is active. Try again when it finishes.");
    }
    // One run per executor (TOFIX242 2.6a): a second Train, while the first
    // runs or after it ended, is refused; callers make a new executor.
    // A group session's rounds (TrainRound) are the exception: each is a Train
    // on the model the first one built.
    if (train_started_.exchange(true) && !(round_run_ && rounds_)) {
        spdlog::error("TrainingExecutor: this executor has already trained; a new run needs a new executor");
        return;
    }

    is_training_.store(true);
    struct FinishLive {
        std::shared_ptr<StudioLiveDebug> live;
        ~FinishLive() { if (live) live->Finish(); }
    } finish_live{studio_live_};
    training_epochs_ = std::max(1, epochs);
    if (config_.learning_rate_range.enabled) {
        // A range test: no validation, early stop, best checkpoint or previews.
        config_.save_best_checkpoint = false;
        config_.early_stopping_patience = 0;
        config_.generation_preview.enabled = false;
    }
    // The stop flag is never cleared (TOFIX242 2.6a, TRN-19): a Stop that
    // came before Train (while the caller made the run) ends it below.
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
    // Without the recorder's file (an unwritable debug folder) the run still
    // gets an id of its own: its run folder must not be another run's.
    const std::string training_run_id =
        started_run ? started_run->run_id : CrashRunRecorder::NewTrainingRunId();
    // Every line this thread logs from here on carries the run (the Logs tab
    // groups them under it); the device joins once it is bound below.
    ScopedRuntimeLogRunContext log_run_context(training_run_id);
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
        TrainingTraceCollector::Instance().RecordTerminalEvent("cancelled", "user_cancelled", 0, 0.0f, kNoAccuracy);
        TrainingTraceCollector::Instance().FinishRun("cancelled");
        BackendDebugHooks::SetDebugEventCallback({});
        is_paused_.store(false);
        is_training_.store(false);
    };

    if (stop_requested_.load()) {
        spdlog::info("TrainingExecutor: stopped before the run started");
        cancel_run("Training cancelled before it started");
        return;
    }

    if (config_.loss_type == gui::NodeType::PreferencePairLoss && resume_from_.empty() &&
        config_.initialize_from_checkpoint.empty() && config_.initialize_from_weights_file.empty() &&
        PreferenceReferenceCheckpoint(config_).empty()) {
        fail_run("preference_setup_failed: Set a Reference checkpoint on Preference Loss or initialize "
                 "the policy from a checkpoint in Data Loader.");
        return;
    }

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
    // A try leaves the device as it found it: after what it reads and holds is
    // gone, while the device is still bound and leased.
    struct TryEnds {
        TrainingExecutor* executor;
        ~TryEnds() { if (executor) executor->GiveDeviceBack(); }
    } const try_ends{tried_rows_ ? this : nullptr};
    CrashRunRecorder::Instance().MarkBackendEvent(
        "ExecutionDeviceContext.Bind", execution_context.Describe());
    RecordRunExecutionDeviceBind(execution_context, training_run_id, "TrainingExecutor");
    log_run_context.SetDevice(execution_context);
    run_plan_ = TrainingRunPlan{};
    run_plan_.execution_device =
        execution_context.effective_backend + ":" + std::to_string(execution_context.effective_device_id);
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
    // Every checkpoint this run saves carries its compute path record so far
    // (CheckpointStateNow); the reader lives as long as this scope.
    compute_path_now_ = [&] { return ComputePathRecordJson(compute_record(false)).dump(); };
    struct ComputePathReaderReset {
        std::function<std::string()>& reader;
        ~ComputePathReaderReset() { reader = nullptr; }
    } compute_path_reader_reset{compute_path_now_};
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
        // A run without a model or DataLoader seed draws one here, before
        // anything draws from it, and records it, so it can resume exactly
        // as a seeded run does (TOFIX242 2.1b, owner Q3).
        TrainingRandomness randomness;
        const auto draw_seed = [] { return static_cast<int>(std::random_device{}() & 0x7FFFFFFF); };
        if (config_.model_seed < 0) {
            config_.model_seed = draw_seed();
            randomness.model_seed_drawn = true;
        }
        if (config_.dataloader_seed < 0) {
            config_.dataloader_seed = draw_seed();
            randomness.dataloader_seed_drawn = true;
        }
        randomness.model_seed = ParseModelRandomSeed(std::to_string(config_.model_seed));
        randomness.dataloader_seed = config_.dataloader_seed;
        randomness.execution_device = execution_context.Describe();
        // A later round keeps the model the first one built.
        const bool keep_model = round_run_ != nullptr && model_ != nullptr;
        if (randomness.model_seed >= 0 && !keep_model) {
            randomness.generator = SeedCurrentArrayFireRandomEngine(
                static_cast<uint64_t>(randomness.model_seed));
        }
        UpdateMetrics([&](TrainingMetrics& metrics) { metrics.randomness = randomness; });
        const auto seed_provenance = nlohmann::json(randomness).dump();
        training_trace.RecordTrainingRandomness(randomness);
        training_trace.RecordRuntimeEvent("ModelRandomSeed", seed_provenance);
        spdlog::info("TrainingExecutor: Model RNG provenance {}", seed_provenance);

        // Initialize
        if (!keep_model && !Initialize(batch_size)) {
            spdlog::error("TrainingExecutor: {}",
                          errors::FormatError(
                              errors::Training::InvalidTrainingSetup,
                              "Failed to initialize"));
            fail_run("initialization_failed");
            return;
        }
        if (studio_live_) studio_live_->Bind(training_run_id, module_provenance_, &config_);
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
    const bool preference = config_.loss_type == gui::NodeType::PreferencePairLoss;
    // The run's own measure (run_measure.h); null: none.
    const std::shared_ptr<const RunMeasure> measure = RunMeasureOf(config_);
    // The run shows its measure and no accuracy, MAE or RMSE.
    const bool measured_only = TrainMeasuredOnly(measure);
    UpdateMetrics([epochs, initial_learning_rate, preference, &measure](TrainingMetrics& m) {
        m.total_epochs = epochs;
        m.current_epoch = 0;
        m.last_executed_epoch = 0;
        m.last_validated_epoch = 0;
        m.angular_margin.clear();
        m.test_pair_scores.reset();
        m.restored_checkpoint_epoch = 0;
        m.restored_checkpoint_step = 0;
        m.checkpoint_used.clear();
        m.best_checkpoint.clear();
        m.active_model_provenance = "run_final_state";
        m.is_training = true;
        m.is_complete = false;
        m.status_message = "Starting training...";
        m.terminal_status.clear();
        m.terminal_reason.clear();
        m.loss_history.clear();
        m.accuracy_history.clear();
        m.validated_epochs.clear();
        m.val_loss_history.clear();
        m.val_accuracy_history.clear();
        m.mae_history.clear();
        m.rmse_history.clear();
        m.val_mae_history.clear();
        m.val_rmse_history.clear();
        m.loss_histories.clear();
        m.train_loss_parts.clear();
        m.report_loss_parts.clear();
        m.val_loss_parts.clear();
        m.margin_history.clear();
        m.reward_accuracy_history.clear();
        m.val_margin_history.clear();
        m.val_reward_accuracy_history.clear();
        m.measure = measure;
        m.train_measure = {};
        m.val_measure = {};
        m.test_measure = {};
        m.best_val_measure.reset();
        m.best_measure_epoch = 0;
        m.best_measure_table.reset();
        m.best_loss_epoch = 0;
        m.measure_history.clear();
        m.val_measure_history.clear();
        m.learned.clear();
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
        m.preference_metrics = preference;
        m.train_margin = 0.0f;
        m.val_margin = 0.0f;
        m.test_margin = 0.0f;
        m.train_reward_accuracy = 0.0f;
        m.val_reward_accuracy = 0.0f;
        m.test_reward_accuracy = 0.0f;
        m.train_token_count = 0;
        m.val_token_count = 0;
        m.test_token_count = 0;
    });
    CrashRunRecorder::Instance().MarkActiveModelCheckpoint(
        "", 0, 0, "run_final_state");

    // The run's batchers (RunBatchers): rows by role, built here on the
    // training thread now that the batch size is known, or token / tag
    // windows. Every kind runs through the one IBatcher loop.
    RoleBatchers roles;

    // Non-owning IBatcher pointers into the roles (or the metric samplers
    // that wrap them below).
    IBatcher* active_train_ibatcher = nullptr;
    IBatcher* active_val_ibatcher = nullptr;
    IBatcher* active_test_ibatcher = nullptr;
    BatcherPhase train_batcher_phase = BatcherPhase::Train;
    BatcherPhase val_batcher_phase = BatcherPhase::Val;
    BatcherPhase test_batcher_phase = BatcherPhase::Test;
    IBatcher* active_sequence_batcher = nullptr;
    // Pair / Triplet Dataset Builder (TOFIX140 A5): one sampler per distinct batcher.
    std::vector<std::unique_ptr<MetricBatchSampler>> metric_samplers;
    // Pair / Retrieval Metrics and Embedding Output read the plain rows.
    IBatcher* metric_eval_train = nullptr;
    IBatcher* metric_eval_val = nullptr;
    IBatcher* metric_eval_test = nullptr;

    size_t num_train_samples = 0;
    size_t num_val_samples = 0;
    size_t num_test_samples = 0;

    if (batchers_.sequences) {
        active_sequence_batcher = batchers_.sequences.get();
        spdlog::info("TrainingExecutor: Using a sequence batcher for "
                     "token tagging ({} samples, {} batches)",
                     active_sequence_batcher->GetNumSamples(), active_sequence_batcher->GetNumBatches());
        num_train_samples = active_sequence_batcher->GetNumSamples();
    } else {
        if (batchers_.rows) {
            // One rule for every kind (a table's split, a host's batchers):
            // a build that fails ends the run with the setup reason, and a
            // Stop while the data was being prepared (images may take long)
            // cancels it. Train does not throw for either.
            try {
                roles = batchers_.rows(config_, batch_size);
            } catch (const std::exception& e) {
                if (stop_requested_.load()) {
                    // Stopped while the data was being prepared: cancelled, not failed.
                    spdlog::info("TrainingExecutor: stopped while preparing the data");
                    cancel_run("Training cancelled while preparing the data");
                    return;
                }
                if (const auto* missing = dynamic_cast<const MissingValuesError*>(&e)) {
                    keep_missing_columns(*missing);
                }
                spdlog::error("TrainingExecutor: preparing the dataset batchers failed: {}", e.what());
                fail_run(std::string("dataset_batcher_setup_failed: ") + e.what());
                return;
            }
        }
        spdlog::info("TrainingExecutor: Using role batchers for training "
                     "(batch_size={}, num_workers={}, {} samples)",
                     batch_size, config_.num_workers,
                     roles.train ? roles.train->GetNumSamples() : 0);

        if (!roles.train) {
            spdlog::error("TrainingExecutor: the run has no Train batcher");
            fail_run("missing_external_train_batcher");
            return;
        }

        active_train_ibatcher = roles.train.get();
        active_val_ibatcher = roles.dev ? roles.dev.get() : active_train_ibatcher;
        active_test_ibatcher = roles.test.get();
        train_batcher_phase = roles.train_phase;
        val_batcher_phase = roles.dev ? roles.dev_phase : BatcherPhase::Val;
        test_batcher_phase = roles.test_phase;
    }

    // What each batcher reads, made once before any batch on this thread's
    // device (TOFIX251 251.8: the prepared audio set); a Stop while it is
    // made cancels the run, as one while the batchers are built does.
    if (active_train_ibatcher) {
        try {
            for (IBatcher* batcher : {active_train_ibatcher, active_val_ibatcher, active_test_ibatcher})
                if (batcher) batcher->PrepareData([this] { return stop_requested_.load(); });
        } catch (const std::exception& e) {
            if (stop_requested_.load()) {
                spdlog::info("TrainingExecutor: stopped while preparing the data");
                cancel_run("Training cancelled while preparing the data");
                return;
            }
            spdlog::error("TrainingExecutor: preparing the data failed: {}", e.what());
            fail_run(std::string("dataset_batcher_setup_failed: ") + e.what());
            return;
        }
    }

    // Pin the verified v2 manifest through restore. A run folder may publish
    // a newer best while we build the model. Archive reads still verify
    // their bytes against the descriptors that supplied these fitted steps.
    std::optional<CheckpointView> checkpoint;
    // The steps fitted on the Train rows (fitted_step.h; Normalize's per-bin
    // statistics of audio features, TOFIX251 251.7), before any batch: a
    // resumed or warm-started run takes its checkpoint's (the model's input),
    // a new one has its Train batcher fit them; a wired Validation or Test
    // set reads Train's. The configuration keeps them, so the run's
    // checkpoints and a Run Test after it read the same.
    // A resume or a warm start takes Normalize's measured values from its
    // checkpoint too (below).
    std::vector<FittedStep> source_steps;
    bool from_checkpoint = false;
    bool checkpoint_before_fitted_steps = false;  // a format 1.0 checkpoint keeps none
    if (active_train_ibatcher) {
        try {
            const std::vector<FittedStep> no_steps;
            // The checkpoint found as its loader finds it (a warm start may
            // name a run folder: its best checkpoint). One that cannot be
            // opened stops the run with the reason its loader would give,
            // here, before a missing fitted step could be blamed for it
            // (TOFIX251 251.10d audit 4).
            std::filesystem::path source = resume_from_;
            std::string failure = "resume_failed: ";
            if (source.empty() && !config_.initialize_from_checkpoint.empty()) {
                failure = "warm_start_failed: ";
                source = ResolveCheckpointFolder(std::filesystem::absolute(config_.initialize_from_checkpoint));
                if (source.empty()) {
                    fail_run(failure + "checkpoint folder not found: " + config_.initialize_from_checkpoint);
                    return;
                }
            }
            if (!source.empty()) {
                std::string open_error;
                checkpoint = OpenCheckpoint(source, open_error);
                if (!checkpoint) {
                    fail_run(failure + open_error);
                    return;
                }
                // Legacy checkpoints have no fitted steps or immutable manifest.
                if (checkpoint->Summary().format == 1) {
                    checkpoint_before_fitted_steps = true;
                    checkpoint.reset();
                }
            }
            // Only a run without a source checkpoint fits: a resume or a warm
            // start whose checkpoint lacks the steps is refused, as Run Test
            // is (weights trained on other statistics).
            config_.fitted_steps = active_train_ibatcher->PrepareFittedSteps(
                checkpoint ? checkpoint->Preparation().fitted_steps : no_steps, source.empty(),
                [this] { return stop_requested_.load(); });
            active_train_ibatcher->TellRun(config_);
            if (checkpoint) source_steps = checkpoint->Preparation().fitted_steps;
            from_checkpoint = !source.empty();
            // Compare the columns the batchers actually emit, after removing
            // targets and excluded roles. Width alone cannot detect a swap.
            // Pins with names keep their own (part_reader.h).
            const bool pins = config_.HasFields();
            auto names = pins ? std::vector<std::string>{} : active_train_ibatcher->FeatureColumnNames();
            if (const auto* saved = pins ? nullptr : CheckedTableFeatureOrder(source_steps))
                CheckTableFeatureOrder(*saved, names, "Training");
            if (!names.empty()) {
                ValidateTableFeatureNames(names);
                // IBatcher returns an empty list when feature names are unavailable.
                // Compare named roles only. A saved order still binds Training above.
                const auto check_role = [&](const IBatcher* batcher, const char* role) {
                    if (!batcher || batcher == active_train_ibatcher) return;
                    const auto actual = batcher->FeatureColumnNames();
                    if (!actual.empty()) CheckTableFeatureOrder(names, actual, role);
                };
                check_role(active_val_ibatcher, "Validation");
                if (active_test_ibatcher != active_val_ibatcher) check_role(active_test_ibatcher, "Test");
                std::erase_if(config_.fitted_steps, [](const FittedStep& s) { return s.kind == kTableFeatureOrder; });
                if (AllUtf8(names)) {
                    FittedStep& order = config_.fitted_steps.emplace_back();
                    order.kind = kTableFeatureOrder;
                    order.node = "Data Input";
                    order.fitted_on = active_train_ibatcher->GetNumSamples();
                    order.text["columns"] = std::move(names);
                } else {
                    spdlog::warn("TrainingExecutor: a column's name is not UTF-8 text, which a checkpoint cannot hold: "
                                 "the model is saved without the names, and Run Test does not compare them");
                }
            }
            for (FittedStep& step : config_.fitted_steps)
                if (step.node.empty() && step.kind == kAudioBinStatistics) step.node = config_.preprocessing.norm_node_name;
            for (IBatcher* other : {active_val_ibatcher, active_test_ibatcher})
                if (other && other != active_train_ibatcher) other->PrepareFittedSteps(config_.fitted_steps, false);
        } catch (const std::exception& e) {
            if (stop_requested_.load()) {  // Stop while the statistics were being fitted: cancelled
                spdlog::info("TrainingExecutor: stopped while fitting the steps on the Train rows");
                cancel_run("Training cancelled while fitting Normalize's statistics");
                return;
            }
            spdlog::error("TrainingExecutor: fitting the steps on the Train rows failed: {}", e.what());
            fail_run(std::string("fitted_steps_failed: ") + e.what());
            return;
        }
    }

    // Normalize from the training rows (TOFIX253 Part B): measured now, on the
    // Train part only, and the same values given to every part through their
    // role transforms; config_ keeps them, and so do the run's fitted steps,
    // so the checkpoints and the trained model carry them. A resume or a warm
    // start takes its checkpoint's (the weights were trained on them), as the
    // steps above. Data it cannot measure (sequence batches have no Train
    // items here) stops the run with the words Compile gives, never trains on
    // 0 / 1.
    if (config_.preprocessing.has_normalization && config_.preprocessing.norm_statistics == "training") {
        std::string error;
        bool measured = false;
        if (from_checkpoint) {
            if (const FittedStep* kept = FindFittedStep(source_steps, kNormalizeTrainingStatistics))
                measured = RestoreNormalization(*kept, config_.preprocessing, &error);
            else if (checkpoint_before_fitted_steps)
                error = "the checkpoint was saved before the Engine kept Normalize's values measured from the "
                        "training rows with it: train from the start";
            else
                error = "the checkpoint keeps no Normalize values measured from the training rows (it trained on "
                        "other values): train from the start";
        } else {
            error = NormalizeMeasureRefusal(config_.dataset_roles.train.storage_kind,
                                            batchers_.sequences != nullptr || !active_train_ibatcher, false);
            if (error.empty()) {
                try {
                    measured = MeasureNormalizationOnTrain(*active_train_ibatcher, config_.preprocessing, error);
                } catch (const std::exception& e) {
                    error = e.what();
                }
            }
        }
        if (measured) {
            try {
                for (IBatcher* batcher : {active_train_ibatcher, active_val_ibatcher, active_test_ibatcher})
                    if (batcher) ApplyNormalization(config_.preprocessing, *batcher);
            } catch (const std::exception& e) {
                measured = false;
                error = e.what();
            }
        }
        if (!measured) {
            spdlog::error("TrainingExecutor: Normalize: {}", error);
            fail_run(errors::FormatError(errors::Training::TrainingExecutionFailed, "Training failed",
                                         "Normalize from the training rows: " + error));
            return;
        }
        if (auto step = NormalizationStep(config_.preprocessing)) config_.fitted_steps.push_back(std::move(*step));
        const auto& pre = config_.preprocessing;
        std::string values;
        if (pre.norm_per_column && !pre.norm_channel_std.empty()) {
            const auto [narrowest, widest] =
                std::minmax_element(pre.norm_channel_std.begin(), pre.norm_channel_std.end());
            values = fmt::format("each column ({} columns), std from {:.4g} to {:.4g}", pre.norm_channel_std.size(),
                                 *narrowest, *widest);
        } else {
            values = pre.norm_per_channel ? ChannelSummary("per channel", pre.norm_channel_mean, pre.norm_channel_std)
                                          : fmt::format("mean {:.4f}, std {:.4f}", pre.norm_mean, pre.norm_std);
        }
        spdlog::info("TrainingExecutor: Normalize {} {} training {} of {}: {}",
                     from_checkpoint ? "from the checkpoint, measured on" : "measured on", pre.norm_measured_samples,
                     pre.norm_measured_unit, pre.norm_measured_total, values);
        // One value on columns of very different spreads: a note, not a stop.
        if (!pre.norm_scale_note.empty()) spdlog::warn("TrainingExecutor: Normalize: {}", pre.norm_scale_note);
    }

    // A BCE on the rows the model reads (TOFIX222): a value outside 0 to 1
    // stops the run here, not its loss on the way down past 0.
    if (active_train_ibatcher && !batchers_.sequences) {
        std::string problem;
        try {
            for (const IBatcher* rows : {active_train_ibatcher, active_val_ibatcher, active_test_ibatcher})
                if (rows && problem.empty()) problem = AnswerOutsideShares(*rows, config_);
        } catch (const std::exception& e) {
            problem = e.what();
        }
        if (!problem.empty()) {
            spdlog::error("TrainingExecutor: {}", problem);
            fail_run(errors::FormatError(errors::Training::TrainingExecutionFailed, "Training failed", problem));
            return;
        }
    }

    // A time-to-event target (TOFIX269 269.1): every row of each part, read
    // by row before the first batch, whatever made the columns (a table in
    // memory, a Parquet file, a pipeline's output): a missing time or event, a
    // time not above 0, an event other than 0 and 1, or a Train part with no
    // event stops the run here, not after a whole epoch. A validation or test
    // part may hold no event.
    if (UsesTimeToEventTargets(config_) && active_train_ibatcher && !batchers_.sequences) {
        const std::vector<std::string> columns = TrainingTargetColumns(config_, TrainingLabelColumn(config_, ""));
        const std::string time_column = columns.empty() ? std::string() : columns.front();
        struct Part {
            IBatcher* batcher;
            const char* where;
            bool need_event;
        };
        const Part parts[] = {
            {active_train_ibatcher, "the training rows", true},
            {active_val_ibatcher != active_train_ibatcher ? active_val_ibatcher : nullptr, "the validation rows",
             false},
            {active_test_ibatcher != active_train_ibatcher && active_test_ibatcher != active_val_ibatcher
                 ? active_test_ibatcher
                 : nullptr,
             "the test rows", false},
        };
        for (const Part& part : parts) {
            if (!part.batcher) continue;
            std::string summary;
            const std::string problem = TimeToEventPartProblem(*part.batcher, time_column, config_.target.event_column,
                                                               part.where, &summary, part.need_event);
            if (!problem.empty()) {
                spdlog::error("TrainingExecutor: {}", problem);
                fail_run(errors::FormatError(errors::Training::TrainingExecutionFailed, "Training failed", problem));
                return;
            }
            spdlog::info("TrainingExecutor: time-to-event {}: {}", part.where, summary);
        }
    }

    // The run's loss, built once now that its data is known: Cross Entropy's
    // class_weight=balanced takes the weights its label policy worked out
    // from the Train part's class counts, for every kind of data (TOFIX242
    // 2.4c, TRN-02). A run that reads no class label has no counts: it stops
    // with the reason instead of training unweighted (TOFIX223 0.16).
    // Token tagging and causal LM (TOFIX242 2.4f): the policy holds the
    // run's one ignore_index, which the batcher filled the padded targets
    // with (RunIgnoreIndex); the loss and the metrics read it here.
    label_policy_ =
        batchers_.sequences ? SequenceLabelPolicy(config_, batchers_.sequence_labels.size()) : roles.labels;
    train_role_transform_.reset();
    if (active_train_ibatcher) {
        if (const RoleTransform* transform = active_train_ibatcher->GetRoleTransform()) {
            train_role_transform_ = *transform;
        }
    }
    // The preference (DPO) step trains on chosen / rejected token windows:
    // any other run is refused here. Its reference model is made after the
    // warm start below (a copy of the weights the run starts from).
    preference_reference_.reset();
    if (config_.loss_type == gui::NodeType::PreferencePairLoss) {
        const std::string refusal = PreferenceRunRefusal(config_, batchers_.sequences != nullptr);
        if (!refusal.empty()) {
            spdlog::error("TrainingExecutor: {}", refusal);
            fail_run("preference_setup_failed: " + refusal);
            return;
        }
        try {
            preference_beta_ = ResolveLossConfiguration(config_, label_policy_.get()).beta.value_or(0.1f);
        } catch (const std::exception& e) {
            fail_run(std::string("preference_setup_failed: ") + e.what());
            return;
        }
    }
    try {
        if (IsBalancedClassWeightRequest(config_) && (!label_policy_ || label_policy_->class_weights.empty()))
            throw std::runtime_error(
                "class_weight=balanced cannot be computed: this run reads no class labels from its data, so its "
                "Train part has no class counts. Set the loss's class weight to none, or give manual weights.");
        loss_ = BuildLossFromConfig(config_, label_policy_.get());
    } catch (const std::exception& e) {
        spdlog::error("TrainingExecutor: {}", e.what());
        fail_run(std::string("class_weight_failed: ") + e.what());
        return;
    }
    try {
        // Every loss of the graph, the first being loss_ (TOFIX251 251.15).
        objective_ = std::make_unique<RunObjective>(config_, *loss_, label_policy_.get());
    } catch (const std::exception& e) {
        spdlog::error("TrainingExecutor: {}", e.what());
        fail_run(std::string("loss_setup_failed: ") + e.what());
        return;
    }

    // Layer snapshots on items by number (6.1c): from the batchers built
    // here, before any metric sampler wraps them.
    snapshot_run_record_ = {};
    snapshot_run_record_.run_id = training_run_id;
    auto& trace_facts = snapshot_run_record_.trace;
    const sample_trace::Sources trace_sources{roles.train.get(), roles.dev.get(), roles.test.get()};
    const bool trace_enabled = studio_live_ && studio_live_->record_history &&
                               (!layer_snapshot_schedule_ || layer_snapshot_schedule_->save);
    const bool capture_input = trace_enabled || (layer_snapshot_schedule_ && layer_snapshot_schedule_->save);
    if (capture_input && studio_live_ && studio_live_->on_prepared) {
        try {
            auto observe = std::move(studio_live_->on_prepared);
            studio_live_->SetPreparation(observe(training_run_id, config_, active_train_ibatcher,
                                                   active_val_ibatcher, active_test_ibatcher));
        } catch (const std::exception&) {
            spdlog::warn("Studio Debugger: preparation history unavailable");
        }
    }
    if (trace_enabled) {
        trace_facts.available = true;
        trace_facts.seed = config_.split_seed;
        trace_facts.stratified = config_.stratified;
        trace_facts.shuffled = config_.shuffle;
        trace_facts.objective = config_.GetLossName();
        trace_facts.pairs = config_.dataset_roles.pair_audit;
        try {
            if (active_train_ibatcher) snapshot_run_record_.class_names = active_train_ibatcher->ClassNames();
            const auto& bindings = config_.dataset_roles;
            const auto& train = bindings.train;
            const auto source_id = [&](const DatasetSourceRef& part) {
                return part.IsSupplied() && !part.joined_to_training ? part.source_node_id : train.source_node_id;
            };
            trace_facts.source_nodes = {train.source_node_id, source_id(bindings.dev), source_id(bindings.test)};
            const auto* first = sample_trace::Prepared(active_train_ibatcher);
            const auto shares = [first](const IBatcher* source) {
                return !source || sample_trace::Shares(first, sample_trace::Prepared(source));
            };
            if (shares(roles.dev.get()) && shares(roles.test.get())) {
                if (const auto* arrow = dynamic_cast<const ArrowDatasetBatcher*>(first))
                    arrow->DescribePartition(trace_facts, config_.dataset_roles.policy.whole_classes,
                                             {config_.train_ratio, config_.val_ratio, config_.test_ratio});
                else if (const auto* disk = dynamic_cast<const ParquetArrowBatcher*>(first)) {
                    if (const auto* split = disk->RowSplit()) {
                        trace_facts.assigned.assign(split->counts.begin(), split->counts.end());
                        sample_trace::RecordPartition(trace_facts, split->bucket.data(), split->bucket.size());
                    }
                } else if (roles.describe_split) roles.describe_split(trace_facts);
            } else if ((bindings.dev.IsSupplied() && !bindings.dev.joined_to_training) ||
                       (bindings.test.IsSupplied() && !bindings.test.joined_to_training)) {
                trace_facts.policy = "Separate sources";
            }
        } catch (const std::exception&) {
            spdlog::warn("Studio Debugger: incomplete split evidence");
        }
    }
    if (layer_snapshot_schedule_ && layer_snapshot_schedule_->source_count > 0) {
        auto& schedule = *layer_snapshot_schedule_;
        std::string off;
        bool found = false;
        for (IBatcher* source : {active_val_ibatcher, active_train_ibatcher, active_test_ibatcher}) {
            if (!source) continue;
            try {
                size_t taken = 0;
                auto items = GetSourceSampleRange(*source, schedule.source_index, schedule.source_count, &taken);
                if (!items) continue;
                if (config_.HasFields()) {
                    if (!items->HasFields()) {
                        off = "the selected sample has no named inputs";
                        break;
                    }
                    schedule.named_sample = std::make_shared<const Batch>(std::move(*items));
                } else {
                    if (!TensorHasValues(items->data)) {
                        off = "this data's batches carry sparse (CSR) features";
                        break;
                    }
                    schedule.features = std::move(items->data);
                    schedule.labels = std::move(items->labels);
                }
                schedule.options.samples = taken;
                // Use only the rows returned, and the source that actually supplied them.
                auto& names = snapshot_run_record_.item_names;
                for (size_t i = 0; i < taken; ++i)
                    names.push_back(source->SourceSampleName(schedule.source_index + i));
                if (std::all_of(names.begin(), names.end(), [](const std::string& n) { return n.empty(); }))
                    names.clear();
                snapshot_run_record_.class_names = source->ClassNames();
                if (trace_enabled && taken <= 64) {
                    for (size_t r = 0; r < trace_facts.source_nodes.size(); ++r)
                        if (trace_sources[r] == source) {
                            trace_facts.evaluation_source = trace_facts.source_nodes[r];
                            break;
                        }
                    for (size_t i = 0; i < taken; ++i) {
                        const size_t index = schedule.source_index + i;
                        trace_facts.evaluation_rows.push_back(static_cast<int64_t>(index));
                        int part = -1;
                        try {
                            part = sample_trace::BoundRole(trace_sources, source, index);
                        } catch (...) { part = -1; }
                        trace_facts.evaluation_parts.push_back(part);
                    }
                    const auto& nodes = trace_facts.source_nodes;
                    if (trace_facts.evaluation_source >= 0 && nodes.size() == trace_sources.size()) {
                        for (size_t r = 0; r < nodes.size(); ++r) {
                            if (!trace_sources[r] || nodes[r] < 0 || nodes[r] == trace_facts.evaluation_source ||
                                std::find(nodes.begin(), nodes.begin() + r, nodes[r]) != nodes.begin() + r)
                                continue;
                            trace_facts.source_parts.resize(nodes.size());
                            auto& parts = trace_facts.source_parts[r];
                            for (auto index : trace_facts.evaluation_rows) {
                                int part = -1;
                                try {
                                    part = sample_trace::BoundRole(trace_sources, trace_sources[r],
                                                                   static_cast<size_t>(index));
                                } catch (...) { /* This reader has no usable role information. */ }
                                parts.push_back(part);
                            }
                        }
                    }
                }
                found = true;
            } catch (const std::exception& e) {
                off = "could not read item range starting at " + std::to_string(schedule.source_index) +
                      " (" + e.what() + ")";
            }
            break;
        }
        if (!found) {
            if (off.empty()) off = "this data's batchers cannot reach an item by number";
            spdlog::warn("TrainingExecutor: layer snapshots are off: {}", off);
            layer_snapshot_schedule_.reset();
        }
    }
    // The snapshot items' labels (a few values: one small read) and how the
    // output reads, saved with the run's epochs too.
    if (layer_snapshot_schedule_) {
        const Tensor& labels = layer_snapshot_schedule_->labels;
        if (TensorHasValues(labels) && labels.NumElements() <= 4096) {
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
        if (!batchers_.split_table) {
            fail_run("The Pair / Triplet Dataset Builder trains on table datasets (Arrow or Parquet) in this version, "
                     "one table that the run splits: a table with its own Validation or Test input, "
                     "sparse features, images, audio and text are not sampled into pairs");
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

    if (config_.metric_sampling == MetricSampling::None && !active_sequence_batcher) {
        // The run's own rows (one batcher may hold every part: its phase says which).
        metric_eval_train = active_train_ibatcher;
        metric_eval_val = active_val_ibatcher;
        metric_eval_test = active_test_ibatcher;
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

    if (active_sequence_batcher) {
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
        m.samples_trained = 0;
    });
    if (trace_enabled) trace_facts.counts = {static_cast<int64_t>(num_train_samples),
        static_cast<int64_t>(num_val_samples), static_cast<int64_t>(num_test_samples)};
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
    if (!TrainingTraceCollector::Instance().IsRunning()) {
        TrainingTraceCollector::Instance().StartRun(training_run_id);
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
    gradient_accumulation_weight_ = 0.0;
    gradient_accumulation_device_weight_ = Tensor();
    gradient_accumulation_device_weight_initialized_ = false;
    joint_adam_ = AdamRoute{};
    pending_grad_norm_.reset();

    float best_val_loss = std::numeric_limits<float>::infinity();
    // A run its own measure judges (a time-to-event run's C-index, TOFIX269
    // 269.1): the best epoch, the best checkpoint and early stopping follow
    // the best validation value, higher or lower as the measure says.
    const RunMeasure* const judge = measure && measure->judges_run ? measure.get() : nullptr;
    std::optional<float> best_val_measure;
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

    // The run folder (TOFIX242 2.6d, TRN-06): the run's best and resume
    // checkpoints. A resumed run continues in its checkpoint's folder and
    // adopts its run id, so it keeps the best of its first part; a job names
    // its folder; else checkpoint_dir/<run id>. No folder given (no project
    // open): the user's no-project folder, never the working folder (an
    // installed Engine's base is read-only).
    std::string checkpoint_run_id = !resume_identity_.run_id.empty() ? resume_identity_.run_id : training_run_id;
    best_record_.reset();
    if (!resume_from_.empty()) {
        const std::filesystem::path from = resume_from_.lexically_normal();
        run_folder_ = (from.filename().empty() ? from.parent_path() : from).parent_path();
        std::string summary_error;
        if (const auto summary = ReadCheckpointSummary(from, summary_error)) checkpoint_run_id = summary->run_id;
    } else if (!run_folder_override_.empty()) {
        run_folder_ = run_folder_override_;
    } else if (round_run_) {
        // A group session's round saves no checkpoint (the group's
        // coordinator keeps the state): it has no run folder, and needs no
        // user folder on a node that runs as a service.
        run_folder_.clear();
    } else {
        run_folder_ = (config_.checkpoint_dir.empty() ? RequireNoProjectRunDir("checkpoints")
                                                      : PathFromText(config_.checkpoint_dir)) /
                      checkpoint_run_id;
    }
    resume_identity_.run_id = checkpoint_run_id;
    snapshot_run_record_.studio_graph = studio_graph_;
    if (layer_snapshot_schedule_) snapshot_run_record_.graph_name = layer_snapshot_schedule_->graph_name;
    snapshot_run_record_.total_epochs = epochs;
    snapshot_run_record_.checkpoint_id = checkpoint_run_id;
    snapshot_run_record_.module_nodes.resize(module_provenance_.size(), -1);
    for (const auto& p : module_provenance_)
        if (p.module_index && *p.module_index < snapshot_run_record_.module_nodes.size())
            snapshot_run_record_.module_nodes[*p.module_index] = p.node_id;
    snapshot_run_record_.checkpoint_folder = PathText(run_folder_);
    if (auto check = std::move(prepared_reader_check_); check) check(resume_identity_);
    if (roles.folder_fingerprints && !resume_identity_.dataset_manifest_json.empty() &&
        (resume_enabled_ || !resume_from_.empty())) {
        try {
            resume_identity_.dataset_manifest_json =
                WithFolderFingerprints(resume_identity_.dataset_manifest_json, roles.folder_fingerprints());
        } catch (const std::exception& e) {
            fail_run(std::string("checkpoint_identity_failed: ") + e.what());
            return;
        }
        resume_identity_.dataset_fingerprint =
            Utilities::HashText(resume_identity_.dataset_manifest_json, "sha256").sha256_hash;
    }

    if (trace_enabled) trace_facts.dataset = resume_identity_.dataset_fingerprint;

    // Warm start (TOFIX143): a new run that begins from another run's weights.
    // Unlike resume, the optimizer, schedule, data order and epochs start fresh.
    const std::string& tokenizer_artifact = config_.sequence_batch.tokenizer_vocabulary_artifact;
    const std::string tokenizer_sha256 = tokenizer_artifact.empty()
        ? std::string{} : Utilities::HashText(tokenizer_artifact, "sha256").sha256_hash;
    std::string initialized_from;
    PreferenceReferenceIdentity reference_identity;
    std::string initial_digest;
    if (!config_.initialize_from_checkpoint.empty()) {
        if (!resume_from_.empty()) {
            fail_run("warm_start_failed: a run either resumes a checkpoint or starts from one, not both");
            return;
        }
        // Any executable model: a layer stack or a graph with branches.
        const std::filesystem::path source = std::filesystem::absolute(config_.initialize_from_checkpoint);
        std::string warm_error;
        if (preference && !checkpoint) {
            const auto folder = ResolveCheckpointFolder(source);
            if (!folder.empty()) checkpoint = OpenCheckpoint(folder, warm_error);
            if (!checkpoint) {
                fail_run("warm_start_failed: " + (warm_error.empty() ? source.string() : warm_error));
                return;
            }
        }
        if (preference) initial_digest = checkpoint->ModelPayloadDigest();
        const auto loaded = checkpoint
            ? checkpoint->WarmStart(*model_, tokenizer_sha256, config_, warm_error)
            : LoadWarmStartCheckpoint(source, *model_, tokenizer_sha256, config_, warm_error);
        checkpoint.reset();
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
    // Pin the original reference for this run and every future resume.
    if (preference) {
        std::string reference_error;
        try {
            if (!resume_from_.empty() && !checkpoint) {
                checkpoint = OpenCheckpoint(resume_from_, reference_error);
                if (!checkpoint) {
                    fail_run("resume_failed: " + reference_error);
                    return;
                }
            }
            preference_reference_ = BuildRunPreferenceReference(
                config_, *model_, !initialized_from.empty(), tokenizer_sha256,
                checkpoint ? &*checkpoint : nullptr, reference_identity, reference_error, initial_digest);
        } catch (const std::exception& e) {
            reference_error = e.what();
        }
        if (!preference_reference_) {
            spdlog::error("TrainingExecutor: {}", reference_error);
            fail_run("preference_setup_failed: " + reference_error);
            return;
        }
        const auto& folder = reference_identity.folder;
        spdlog::info("TrainingExecutor: Preference Loss (DPO) beta={} against the reference {}; three policy "
                     "forwards per batch", preference_beta_,
                     folder.empty() ? std::string("copied from the run's start weights") : folder);
        TrainingTraceCollector::Instance().RecordRuntimeEvent(
            "PreferenceReference", folder.empty() ? std::string("start weights") : folder);
    }
    generation_preview_.reset();
    last_generation_preview_step_ = -1;
    if (config_.generation_preview.enabled) {
        if (!config_.sequence_batch.create_causal_lm_targets || !model_->AsSequentialModel())
            throw std::invalid_argument("Generation previews require a causal SequentialModel");
        generation_preview_ = std::make_unique<TrainingGenerationPreview>(
            config_.generation_preview, config_.output_size);
        generation_preview_dir_ = run_folder_ / "generation_previews";
        generation_preview_run_id_ = training_run_id;
    }
    // The preview is local to this call.
    struct GenerationPreviewRelease {
        TrainingExecutor& executor;
        ~GenerationPreviewRelease() { executor.generation_preview_.reset(); }
    } generation_preview_release{*this};

    // Resume (TOFIX118 P4e): restore the checkpoint into the model and
    // optimizer just built, and continue at the epoch after it.
    int start_epoch = round_run_ ? round_run_->round : 1;
    int run_model_seed = GetLiveMetrics().randomness.model_seed;
    FillRunPlan(epochs, batch_size);
    if (preference) reference_identity.Record(run_plan_);
    resume_model_seed_ = run_model_seed;
    resume_best_val_loss_ = best_val_loss;
    resume_best_val_measure_ = best_val_measure;
    resume_best_measure_table_.reset();
    resume_epochs_without_improvement_ = epochs_without_improvement;
    pending_epoch_resume_.reset();
    last_mid_epoch_checkpoint_step_ = -1;
    last_resume_save_ = std::chrono::steady_clock::now();
    clock_checkpoint_.clear();
    double trained_before = 0.0;  // the seconds the run trained before a resume
    if (!resume_from_.empty()) {
        // One reader (TOFIX242 2.6b): a checkpoint of runtime schema 1 is
        // refused here with the reason (it opens for testing only).
        std::string resume_error;
        if (!checkpoint) checkpoint = OpenCheckpoint(resume_from_, resume_error);
        // The plan first (TOFIX242 2.6f, D6-11), before anything is loaded:
        // a difference that changes the run's course refuses it by name.
        ResumePlanCheck plan_check;
        if (checkpoint && checkpoint->Summary().runtime_schema_version == kTrainingRuntimeSchemaVersion) {
            RunIdentity run_identity = resume_identity_;
            if (run_identity.partition_fingerprint.empty())
                run_identity.partition_fingerprint = config_.dataset_roles.manifest.manifest_fingerprint;
            plan_check = CheckResumePlan(checkpoint->Identity(), checkpoint->Runtime().plan, run_identity, run_plan_);
            if (plan_check.refusal.empty())
                plan_check.refusal = CheckpointAudioRefusal(checkpoint->Preparation().audio, config_);
            if (plan_check.refusal.empty())
                plan_check.refusal = LeftOutFilesChange(checkpoint->Preparation().data_split, config_.excluded_files);
            if (!plan_check.refusal.empty()) {
                fail_run("resume_failed: " + plan_check.refusal);
                return;
            }
        }
        if (checkpoint && checkpoint->Runtime().completed_epoch == (std::numeric_limits<int>::max)()) {
            fail_run("resume_failed: the checkpoint has reached the last representable epoch");
            return;
        }
        TrainingCheckpointState resumed_state;
        if (!checkpoint || !checkpoint->LoadTrainingState(*model_, *optimizer_, resumed_state, resume_error)) {
            fail_run("resume_failed: " + resume_error);
            return;
        }
        checkpoint.reset();
        for (const auto& note : plan_check.notes) spdlog::info("TrainingExecutor: the resumed run's plan changed: {}", note);
        TrainingResumeRuntime& restored = resumed_state.runtime;
        // The run's best (TRN-06): the very checkpoint the first part saved,
        // verified by its manifest's SHA-256; without it the resumed run
        // could not end on the first part's best.
        if (restored.best) {
            const std::filesystem::path best_manifest = run_folder_ / restored.best->folder / "manifest.json";
            std::string digest, digest_error;
            std::error_code exists_error;
            if (!std::filesystem::exists(best_manifest, exists_error)) {
                fail_run("resume_failed: the run's best checkpoint " + restored.best->folder + " is missing");
                return;
            }
            if (!Sha256File(best_manifest, digest, digest_error) || digest != restored.best->manifest_sha256) {
                fail_run("resume_failed: the run's best checkpoint " + restored.best->folder +
                         " changed after the resume checkpoint was saved");
                return;
            }
            best_record_ = restored.best;
        }
        // A checkpoint that is not the folder's newest starts another timeline
        // in the same run folder (design D6-6): the first timeline's later
        // resume checkpoints and its bests after this point go aside first, so
        // this run's checkpoints neither meet theirs nor lose to their names.
        {
            const int resume_epoch = restored.in_epoch ? restored.in_epoch->epoch : restored.completed_epoch + 1;
            const int resume_batch = restored.in_epoch ? restored.in_epoch->next_batch : 0;
            std::vector<std::filesystem::path> set_aside;
            std::string aside_error;
            if (!SetAsideLaterCheckpoints(run_folder_, resume_epoch, resume_batch, restored.completed_epoch,
                                          restored.best ? restored.best->folder : std::string(), set_aside,
                                          aside_error)) {
                fail_run("resume_failed: the checkpoints after the resumed one could not be set aside: " +
                         aside_error);
                return;
            }
            for (const auto& folder : set_aside) {
                spdlog::info("TrainingExecutor: a checkpoint after the resumed one is kept aside as {}",
                             PathText(folder));
                TrainingTraceCollector::Instance().RecordRuntimeEvent("Resume.SetAside", PathText(folder));
            }
        }
        if (scheduler_controller_) {
            // Attached at build (a scheduler node or one set on the executor):
            // continue from the checkpoint's scheduler state.
            std::string scheduler_error;
            if (!resumed_state.scheduler) {
                fail_run("resume_failed: the checkpoint has no scheduler state, but this run has a scheduler");
                return;
            }
            if (!scheduler_controller_->Restore(*resumed_state.scheduler, scheduler_error)) {
                fail_run("resume_failed: the scheduler state does not match this run's scheduler: " +
                         scheduler_error);
                return;
            }
            const double resumed_lr = scheduler_controller_->GetScheduler()->GetLR();
            UpdateMetrics([resumed_lr](TrainingMetrics& m) { m.learning_rate = resumed_lr; });
        } else {
            graph_schedule_resume_ = resumed_state.scheduler;
        }
        // A run that drew its own seeds continues the checkpoint's, so the
        // resumed epochs draw what the original run would have (TOFIX242 2.1b)
        {
            const TrainingRandomness drawn = GetLiveMetrics().randomness;
            TrainingRandomness adopted = drawn;
            if (drawn.model_seed_drawn && restored.model_seed >= 0) {
                run_model_seed = static_cast<int>(restored.model_seed);
                config_.model_seed = run_model_seed;
                adopted.model_seed = run_model_seed;
                resume_model_seed_ = run_model_seed;
            }
            if (drawn.dataloader_seed_drawn && restored.dataloader_seed >= 0) {
                config_.dataloader_seed = static_cast<int>(restored.dataloader_seed);
                adopted.dataloader_seed = config_.dataloader_seed;
            }
            if (adopted.model_seed != drawn.model_seed || adopted.dataloader_seed != drawn.dataloader_seed) {
                UpdateMetrics([&](TrainingMetrics& m) { m.randomness = adopted; });
                TrainingTraceCollector::Instance().RecordTrainingRandomness(adopted);
                spdlog::info("TrainingExecutor: resumed with the checkpoint's seeds (model {}, DataLoader {})",
                             adopted.model_seed, adopted.dataloader_seed);
            }
        }
        trained_before = restored.training_seconds;
        start_epoch = restored.completed_epoch + 1;
        // Inside an epoch: any kind of data skips the batches it trained
        // (TOFIX242 2.6e).
        if (restored.in_epoch) {
            start_epoch = restored.in_epoch->epoch;
            pending_epoch_resume_ = restored.in_epoch;
        }
        best_val_loss = restored.best_val_loss_set ? restored.best_val_loss : std::numeric_limits<float>::infinity();
        // The measure's own best and values (the plan check matched the
        // losses, so a checkpoint of another measure is not this run's).
        const bool same_measure = measure && restored.measure == measure->key;
        if (same_measure) {
            best_val_measure = restored.best_val_measure;
            resume_best_measure_table_ = restored.best_measure_table;
        }
        epochs_without_improvement = restored.epochs_without_improvement;
        resume_best_val_loss_ = best_val_loss;
        resume_best_val_measure_ = best_val_measure;
        resume_epochs_without_improvement_ = epochs_without_improvement;
        // Exact: seeded, order-exact, on the same type of device (K12).
        std::string not_exact;
        if (restored.model_seed < 0 || restored.model_seed != run_model_seed)
            not_exact = "the run's model seed is not the checkpoint's run's";
        else if (!restored.data_order_exact)
            not_exact = "the checkpoint's run did not replay its data order (no DataLoader seed)";
        else
            not_exact = plan_check.not_exact;
        const bool exact = not_exact.empty();
        // A run whose first epochs were not order-exact stays so after a resume
        data_order_exact_ = data_order_exact_ && restored.data_order_exact;
        const int best_epoch = BestEpochSoFar(restored);
        // The scale and bias of the epochs before; an epoch that is not in the
        // file is a gap in their curves.
        std::vector<LearnedNumber> learned = LearnedNumbersOf(*model_);
        for (LearnedNumber& number : learned) {
            const auto kept = restored.learned_histories.find(number.key);
            number.history = kept != restored.learned_histories.end() ? kept->second : std::vector<float>{};
            number.history.resize(static_cast<size_t>(std::max(0, restored.completed_epoch)) + 1,
                                  std::numeric_limits<float>::quiet_NaN());
        }
        UpdateMetrics([&](TrainingMetrics& m) {
            m.loss_history = std::move(restored.loss_history);
            m.accuracy_history = std::move(restored.accuracy_history);
            m.mae_history = std::move(restored.mae_history);
            m.rmse_history = std::move(restored.rmse_history);
            m.validated_epochs = std::move(restored.validated_epochs);
            m.val_loss_history = std::move(restored.val_loss_history);
            m.val_accuracy_history = std::move(restored.val_accuracy_history);
            m.val_mae_history = std::move(restored.val_mae_history);
            m.val_rmse_history = std::move(restored.val_rmse_history);
            m.learning_rate_history = std::move(restored.learning_rate_history);
            m.loss_histories = std::move(restored.loss_histories);
            m.margin_history = std::move(restored.margin_history);
            m.reward_accuracy_history = std::move(restored.reward_accuracy_history);
            m.val_margin_history = std::move(restored.val_margin_history);
            m.val_reward_accuracy_history = std::move(restored.val_reward_accuracy_history);
            if (same_measure) {
                m.measure_history = std::move(restored.measure_history);
                m.val_measure_history = std::move(restored.val_measure_history);
            }
            if (best_val_measure) {
                m.best_val_measure = best_val_measure;
                m.best_measure_epoch = best_epoch;
                m.best_measure_table = resume_best_measure_table_;
            }
            m.learned = std::move(learned);
            if (!judge) m.best_loss_epoch = best_epoch;
            m.optimizer_step_count = restored.optimizer_step_count;
            m.scheduler_step_count = restored.scheduler_step_count;
            m.last_executed_epoch = restored.completed_epoch;
            m.current_epoch = restored.completed_epoch;
            m.resumed_after_epoch = restored.completed_epoch;
            m.resume_exact = exact;
            m.resume_not_exact_reason = not_exact;
            m.last_resume_checkpoint = PathText(resume_from_);
        });
        spdlog::info("TrainingExecutor: resumed from {} after epoch {} ({})", PathText(resume_from_),
                     restored.completed_epoch, exact ? std::string("exact") : "not exact: " + not_exact);
        TrainingTraceCollector::Instance().RecordRuntimeEvent(
            "Resume", PathText(resume_from_) + "; completed_epoch=" + std::to_string(restored.completed_epoch));
    }

    if (generation_preview_ && config_.generation_preview.baseline && start_epoch == 1) {
        GenerationPreviewPoint point;
        point.kind = "baseline";
        point.total_epochs = epochs;
        RunGenerationPreview(point);
    }

    if (round_run_) {
        const std::string device = execution_context.effective_backend + ":" + std::to_string(execution_context.effective_device_id);
        if (round_device_.empty()) {
            round_device_ = device;
        } else if (round_device_ != device) {
            fail_run("round_device_changed: the model was built on " + round_device_ + ", this round is on " + device);
            return;
        }
        std::string round_error;
        if (round_run_->on_ready && !round_run_->on_ready(*model_, round_error)) {
            fail_run("round_setup_failed: " + round_error);
            return;
        }
        // The budget counts training, not the setup above.
        round_start_ = std::chrono::steady_clock::now();
        round_deadline_ = round_start_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(round_run_->train_seconds));
        round_started_ = true;
    }

    // Where the scale and bias start: as the graph says, or as the weights the
    // run starts from have them. A resumed run has its epochs' already.
    UpdateMetrics([start = LearnedNumbersOf(*model_)](TrainingMetrics& m) {
        if (m.learned.empty()) m.learned = start;
    });

    // A new cache per Train call, after the frozen model and data are final.
    PreferenceScoreCache frozen_scores(config_, active_sequence_batcher, preference_reference_.get(), epochs);

    // Training loop
    const bool regression_metrics = UsesRegressionMetrics(config_);
    // The Validation and Test classes are not in Train: they have the measure
    // and no loss or accuracy.
    const bool held_out_classes = MeasuresHeldOutClasses(measure);
    const bool rows_judge = measure && measure->key == kEqualErrorRateKey;  // Pair Metrics give the measure
    const auto measured = [](const RunMeasureValue& v) {
        return v.value ? static_cast<float>(*v.value) : std::numeric_limits<float>::quiet_NaN();
    };
    snapshot_run_record_.regression = regression_metrics;
    snapshot_run_record_.note = GetLiveMetrics().try_note;
    if (!snapshot_run_record_.note.empty() && !round_run_) {
        spdlog::warn("TrainingExecutor: {}", snapshot_run_record_.note);
        TrainingTraceCollector::Instance().RecordRuntimeWarning("DataLoader.RowsToUse", snapshot_run_record_.note);
    }
    const auto metric_kind = measured_only ? ParseRunMetric(measure->key)
                          : regression_metrics ? RunMetric::Regression
                             : active_sequence_batcher ? RunMetric::TokenAccuracy : RunMetric::Accuracy;
    training_trace.SetRunMetric(metric_kind);
    const RunMeasureValue* const no_measure = nullptr;
    // What made an epoch the best one, for the log: its score, or the measure
    // it was judged by where the score is not that measure's.
    const auto chosen_by = [&](const RunScore& score, const std::optional<float>& value) {
        if (value && judge && !IsOwnMeasure(metric_kind)) return "val_" + measure->key + "=" + MeasureText(*measure, *value);
        return CheckpointText(metric_kind, score);
    };
    run_clock_.Start(trained_before);
    long long first_epoch = start_epoch;
    // A resumed run that has trained its Stop after already has nothing left
    // to train. (One stopped inside an epoch runs that epoch's validation
    // again, after the batches it skips.)
    if (const RunLimit limit = ReachedLimit(); limit != RunLimit::None && !pending_epoch_resume_ && first_epoch <= epochs) {
        terminal_status = "completed";
        terminal_reason = RunLimitCode(limit, config_.loader);
        first_epoch = epochs + 1LL;
    }
    for (long long cursor = first_epoch; cursor <= epochs; ++cursor) {
        const int epoch = static_cast<int>(cursor);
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
            // The Train batcher's epoch begins here with that seed (TOFIX242
            // 2.1a): its order, balancing and augmentation come from it, and
            // the epoch's batch count is read after it (an Image or Audio
            // batcher still held validation's part before, N1).
            const bool seeded = config_.dataloader_seed >= 0;
            const auto shuffle_seed =
                seeded ? TrainingEpochSeed(static_cast<std::uint64_t>(config_.dataloader_seed), epoch) : 0;
            bool exact = false;
            if (active_sequence_batcher) {
                if (seeded) exact = active_sequence_batcher->BeginEpoch(shuffle_seed);
                else active_sequence_batcher->Reset();
            } else if (active_train_ibatcher) {
                if (seeded) exact = active_train_ibatcher->BeginEpoch(shuffle_seed);
                else active_train_ibatcher->Reset();
            }
            data_order_exact_ = data_order_exact_ && exact;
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

        std::optional<RepeatedBatch> tried_batch;
        if (tried_rows_) {
            IBatcher& source = active_sequence_batcher ? *active_sequence_batcher : *active_train_ibatcher;
            const auto reading_ends = std::chrono::steady_clock::now() + kLongestTryReading;
            Batch largest = TakeLargestBatch(source, *tried_rows_, [&] {
                return stop_requested_.load() || std::chrono::steady_clock::now() >= reading_ends;
            });
            if (stop_requested_.load()) break;
            // A run's batches made ahead (Prefetch) wait beside this one, any
            // of them as large, as far as the epoch has more; the reader's own
            // queue is ended and given back.
            const size_t more = active_sequence_batcher ? 0 : std::max<size_t>(1, source.GetNumBatches()) - 1;
            source.Reset();
            tried_batch.emplace(source, std::move(largest),
                                size_t{2} * static_cast<size_t>(std::max(1, config_.grad_accum_steps)),
                                std::min(more, static_cast<size_t>(std::max(0, config_.prefetch_factor))));
            af::deviceGC();  // the sizes the reading left in ArrayFire's cache
        }

        // Keep BLAS for sustained training. For short OpenCL jobs the first
        // BLAS dispatch alone can take longer than the entire Dense run.
        const ScopedLinearExecution linear_execution(
            bound_platform == DeviceType::OPENCL && !round_run_ && !active_sequence_batcher &&
            active_train_ibatcher && ScopedLinearExecution::ShortRun(active_train_ibatcher->GetNumBatches(),
                                                                     training_epochs_));

        // One epoch loop for every kind of batch (TOFIX242 2.2c)
        size_t pass_samples = 0;
        if (active_sequence_batcher) {
            // The frozen scores are kept for the run's own rows, not for a batch tried again and again.
            TrainingPassBatches batches(tried_batch ? *tried_batch : *active_sequence_batcher, *label_policy_);
            pass_samples = RunTrainingEpoch(batches, epoch, batch_cb, tried_batch ? nullptr : &frozen_scores);
        } else if (active_train_ibatcher) {
            TrainingPassBatches batches(tried_batch ? *tried_batch : *active_train_ibatcher, config_);
            pass_samples = RunTrainingEpoch(batches, epoch, batch_cb);
        }
        // The training pass alone, for samples per second (validation came into it: TRN-23)
        const float pass_seconds =
            std::chrono::duration<float>(std::chrono::steady_clock::now() - epoch_start).count();

        if (round_run_) {
            // A round is one pass over its own data at most.
            round_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - round_start_).count();
            break;
        }
        // A stop after the epoch's last batch, before or during its
        // validation (TOFIX242 2.6e, K6): with a checkpoint asked for, the
        // trained epoch is kept at its end (every batch), and the resumed run
        // runs the validation. A validation a stop cut short is not the
        // epoch's: its figures are not used.
        const auto stop_after_training_pass = [&]() {
            if (checkpoint_on_stop_.load() && resume_enabled_ && trained_epoch_)
                SaveResumeCheckpoint(epoch - 1, trained_epoch_);
        };
        if (ShouldStop()) {
            stop_after_training_pass();
            break;
        }

        // Stop after steps / minutes: this is the run's last epoch, whole or
        // not, and ends as the last one does. Epochs that end with it win.
        const bool whole_epoch = trained_epoch_.has_value();
        const bool last_whole_epoch = epoch == epochs && whole_epoch;
        RunLimit limit = last_whole_epoch ? RunLimit::None : ReachedLimit();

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
            !range_test_ && (limit != RunLimit::None || ShouldRunValidationEpoch(config_, epoch, epochs));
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
        if (should_validate_this_epoch && active_sequence_batcher) {
            active_sequence_batcher->SetPhase(BatcherPhase::Val);
            if (active_sequence_batcher->HasPhase(BatcherPhase::Val) && active_sequence_batcher->GetNumSamples() > 0) {
                TrainingPassBatches validation(*active_sequence_batcher, *label_policy_);
                validation_ran_this_epoch = RunValidation(validation);
            } else {
                validation_ran_this_epoch = NoValidation();
            }
            active_sequence_batcher->SetPhase(BatcherPhase::Train);
        } else if (should_validate_this_epoch && active_val_ibatcher && num_val_samples > 0) {
            // Not without a validation part (an image Data Split at 0.9 / 0 /
            // 0.1): it scored 0 samples and gave early stopping metrics of 0.
            if (!held_out_classes) {
                active_val_ibatcher->SetPhase(val_batcher_phase);
                try {
                    TrainingPassBatches validation(*active_val_ibatcher, config_);
                    validation_ran_this_epoch = RunValidation(validation);
                } catch (MissingValuesError& e) {
                    if (supplied_role_input(config_.dataset_roles.dev)) e.SetSuppliedRole("Validation");
                    throw;
                }
                active_val_ibatcher->SetPhase(train_batcher_phase);
            }
            if ((config_.pair_metrics || config_.retrieval_metrics) && metric_eval_val && !ShouldStop()) {
                const PassMark validating(
                    [this](TrainingRunPass pass) { UpdateMetrics([pass](TrainingMetrics& m) { m.pass = pass; }); },
                    TrainingRunPass::Validation);
                const MetricEvaluation evaluation =
                    EvaluateRowMetrics(*metric_eval_val, val_batcher_phase, train_batcher_phase, 0);
                if (held_out_classes) validation_ran_this_epoch = evaluation.rows > 0 || NoValidation();
                spdlog::info("Epoch {} validation: {}", epoch, DescribeMetricEvaluation(evaluation));
                UpdateMetrics([&](TrainingMetrics& m) {
                    m.val_pair_metrics = evaluation.pair;
                    m.val_retrieval_metrics = evaluation.retrieval;
                    if (rows_judge) m.val_measure = MeasureValueOf(evaluation, config_);
                });
            }
        } else if (!should_validate_this_epoch) {
            spdlog::debug("TrainingExecutor: Skipping validation at epoch {} (validation_freq={})",
                          epoch, validation_freq);
        }
        if (should_validate_this_epoch) {
            model_->SetTraining(true);
        }
        if (ShouldStop()) {
            if (observed) observed->SetForwardObserver({});
            stop_after_training_pass();
            break;
        }
        // Minutes that ended during the validation; without one the next
        // epoch ends at its first step, with its own.
        if (limit == RunLimit::None && should_validate_this_epoch && !last_whole_epoch) limit = ReachedLimit();
        // Its epoch schedulers and its patience count whole epochs.
        const bool cut_short = limit != RunLimit::None && !whole_epoch;

        auto epoch_end = std::chrono::steady_clock::now();
        float epoch_time = std::chrono::duration<float>(epoch_end - epoch_start).count();

        if (observed) observed->SetForwardObserver({});
        if (health_) {
            // Frozen layers get no gradients: judged, they would read as vanishing.
            EpochHealth epoch_health = health_->EndEpoch(epoch, model_->GetTrainableParameters());
            if (!validation_ran_this_epoch) epoch_health.relus.clear();
            PutOnCompiledLayers(epoch_health, CompiledLayerOfModule(module_provenance_));
            UpdateMetrics([&epoch_health](TrainingMetrics& m) { m.health.epochs.push_back(std::move(epoch_health)); });
        }

        // Get current metrics for callback
        const bool validation_has_loss = validation_ran_this_epoch && !held_out_classes;
        if (validation_ran_this_epoch) UpdateMetrics([epoch](TrainingMetrics& m) { m.last_validated_epoch = epoch; });
        TrainingRunLive current = GetLiveMetrics();

        // Compute samples per second
        const float samples_per_sec =
            pass_seconds > 0.0f ? static_cast<float>(pass_samples) / pass_seconds : 0.0f;

        const std::vector<LearnedNumber> learned_now = LearnedNumbersOf(*model_);

        // Update history
        UpdateMetrics([&](TrainingMetrics& m) {
            m.last_executed_epoch = epoch;
            if (validation_ran_this_epoch) m.validated_epochs.push_back(epoch);
            for (size_t i = 0; i < std::min(m.learned.size(), learned_now.size()); ++i)
                m.learned[i].history.push_back(learned_now[i].history.front());
            m.epoch_time_seconds = epoch_time;
            m.samples_per_second = samples_per_sec;
            m.loss_history.push_back(m.train_loss);
            if (measure) m.measure_history.push_back(measured(m.train_measure));
            if (measured_only) {
                // No accuracy, MAE or RMSE.
            } else if (regression_metrics) {
                m.mae_history.push_back(m.train_mae);
                m.rmse_history.push_back(m.train_rmse);
            } else {
                m.accuracy_history.push_back(m.train_accuracy);
            }
            // Each loss's (several losses only).
            if (!m.train_loss_parts.empty()) {
                m.loss_histories.resize(m.train_loss_parts.size());
                for (size_t i = 0; i < m.train_loss_parts.size(); ++i) {
                    m.loss_histories[i].train.push_back(m.train_loss_parts[i]);
                    if (validation_ran_this_epoch && i < m.val_loss_parts.size())
                        m.loss_histories[i].val.push_back(m.val_loss_parts[i]);
                }
            }
            if (preference_reference_) {
                m.margin_history.push_back(m.train_margin);
                m.reward_accuracy_history.push_back(m.train_reward_accuracy);
                if (validation_ran_this_epoch) {
                    m.val_margin_history.push_back(m.val_margin);
                    m.val_reward_accuracy_history.push_back(m.val_reward_accuracy);
                }
            }
            if (validation_ran_this_epoch && measure) m.val_measure_history.push_back(measured(m.val_measure));
            if (validation_has_loss) {
                m.val_loss_history.push_back(m.val_loss);
                if (measured_only) {
                    // No accuracy, MAE or RMSE.
                } else if (regression_metrics) {
                    m.val_mae_history.push_back(m.val_mae);
                    m.val_rmse_history.push_back(m.val_rmse);
                } else {
                    m.val_accuracy_history.push_back(m.val_accuracy);
                }
            }
        });
        const RunScore train_score = ReportScore(metric_kind, epoch, current.train_loss, current.train_accuracy,
            current.train_mae, current.train_rmse, HasTrainScore(metric_kind) ? &current.train_measure : no_measure);
        const RunScore validation_score = validation_has_loss
            ? ReportScore(metric_kind, epoch, current.val_loss, current.val_accuracy, current.val_mae,
                          current.val_rmse, &current.val_measure)
            : RunScore{};
        CrashRunRecorder::Instance().UpdateLastExecutedEpoch(epoch, metric_kind, train_score);
        training_trace.RecordEpochMetrics(train_score, validation_score, epoch_time * 1000.0f);

        if (scheduler_controller_ && !cut_short) {
            // What a plateau scheduler watches fall: the validation loss, or
            // without one the measure that judges the run.
            std::optional<float> scheduler_validation_loss;
            if (validation_has_loss && current.val_sample_count > 0 && std::isfinite(current.val_loss)) {
                scheduler_validation_loss = current.val_loss;
            } else if (validation_ran_this_epoch && held_out_classes && judge && current.val_measure.value) {
                const float value = measured(current.val_measure);
                scheduler_validation_loss = judge->higher_is_better ? -value : value;
            }
            ApplySchedulerAdvance(
                scheduler_controller_->OnEpochCompleted(
                    scheduler_validation_loss));
            current = GetLiveMetrics();
        }

        // Epoch callback
        std::string epoch_message;
        // The run's measure beside other figures (nothing without one).
        const std::string beside =
            (current.angular_margin.empty() ? std::string() : ", margin=" + current.angular_margin) +
            (measure && !measured_only
                 ? MeasureLogWords(*measure, &current.train_measure, validation_ran_this_epoch ? &current.val_measure : nullptr)
                 : std::string());
        const std::string train_words = measure && measure->has_train_value
                                            ? ", " + measure->key + "=" + MeasureWords(*measure, current.train_measure)
                                            : std::string();
        if (validation_ran_this_epoch && held_out_classes) {
            epoch_message = fmt::format("Epoch {}/{}: loss={:.4f}, acc={:.2f}%{} ({:.1f}s, {:.0f} samples/sec)", epoch, epochs,
                         current.train_loss, current.train_accuracy * 100,
                         current.val_measure.value ? beside : beside + ", val_" + measure->key + "=" + measure->none_log +
                                                                  (current.val_measure.note.empty()
                                                                       ? std::string()
                                                                       : " (" + current.val_measure.note + ")"),
                         epoch_time, samples_per_sec);
            TrainingTraceCollector::Instance().RecordRuntimeEvent(
                "Validation", "epoch " + std::to_string(epoch) + ": " + MeasureHeaderWords(*measure, current.val_measure));
        } else if (validation_ran_this_epoch && measured_only) {
            // Without a Train value the line ends with Validation's figures, or
            // with why it has none.
            const RunMeasureValue& val = current.val_measure;
            const std::string extra = measure->has_train_value               ? current.train_measure.log_extra
                                      : !val.value && !val.note.empty() ? " (" + val.note + ")"
                                                                             : val.log_extra;
            epoch_message = fmt::format("Epoch {}/{}: loss={:.4f}{}, val_loss={:.4f}, val_{}={}{} ({:.1f}s, {:.0f} samples/sec)",
                         epoch, epochs, current.train_loss, train_words, current.val_loss, measure->key,
                         MeasureWords(*measure, val), extra, epoch_time, samples_per_sec);
        } else if (validation_ran_this_epoch && regression_metrics) {
            epoch_message = fmt::format(
                "Epoch {}/{}: loss={:.4f}, mae={:.4f}, rmse={:.4f}, "
                "val_loss={:.4f}, val_mae={:.4f}, val_rmse={:.4f}{} "
                "({:.1f}s, {:.0f} samples/sec)",
                epoch, epochs, current.train_loss, current.train_mae,
                current.train_rmse, current.val_loss, current.val_mae,
                current.val_rmse, beside, epoch_time, samples_per_sec);

        } else if (validation_ran_this_epoch) {
            epoch_message = fmt::format("Epoch {}/{}: loss={:.4f}, acc={:.2f}%, val_loss={:.4f}, val_acc={:.2f}%{} ({:.1f}s, {:.0f} samples/sec)",
                         epoch, epochs, current.train_loss, current.train_accuracy * 100,
                         current.val_loss, current.val_accuracy * 100, beside, epoch_time, samples_per_sec);

        } else if (measured_only) {
            epoch_message = fmt::format("Epoch {}/{}: loss={:.4f}{}, validation skipped (validation_freq={}){} ({:.1f}s, {:.0f} "
                         "samples/sec)",
                         epoch, epochs, current.train_loss, train_words, validation_freq,
                         current.train_measure.log_extra, epoch_time, samples_per_sec);
        } else if (regression_metrics) {
            epoch_message = fmt::format(
                "Epoch {}/{}: loss={:.4f}, mae={:.4f}, rmse={:.4f}{}, "
                "validation skipped (validation_freq={}) "
                "({:.1f}s, {:.0f} samples/sec)",
                epoch, epochs, current.train_loss, current.train_mae,
                current.train_rmse, beside, validation_freq, epoch_time,
                samples_per_sec);
        } else {
            epoch_message = fmt::format("Epoch {}/{}: loss={:.4f}, acc={:.2f}%{}, validation skipped (validation_freq={}) ({:.1f}s, {:.0f} samples/sec)",
                         epoch, epochs, current.train_loss, current.train_accuracy * 100, beside,
                         validation_freq, epoch_time, samples_per_sec);
        }

        spdlog::info("{}", epoch_message);

        bool stop_after_epoch = false;
        // The epoch-end resume checkpoint. A failed save is reported, not
        // fatal: training continues. The epoch is whole here, so a stop with
        // a checkpoint that came after its validation keeps it too.
        const auto keep_epoch_end_checkpoint = [&]() {
            resume_best_val_loss_ = best_val_loss;
            resume_best_val_measure_ = best_val_measure;
            resume_epochs_without_improvement_ = epochs_without_improvement;
            if (resume_enabled_ && (!ShouldStop() || checkpoint_on_stop_.load())) SaveResumeCheckpoint(epoch, std::nullopt);
        };
        // A run its measure judges: the epoch's validation value (one with
        // nothing to measure is not judged); every other run: its validation
        // loss.
        const float val_measured = measured(current.val_measure);
        const bool judged = validation_ran_this_epoch && (held_out_classes || std::isfinite(current.val_loss)) &&
                            (!judge || std::isfinite(val_measured));
        const float val_loss_now = validation_has_loss ? current.val_loss : std::numeric_limits<float>::quiet_NaN();
        const bool improved = judge ? BecomesBest(*judge, current.val_measure.value, best_val_measure)
                                    : current.val_loss < best_val_loss;
        if (judged) {
            if (improved) {
                const float recorded_best_val_loss = best_val_loss;
                const std::optional<float> recorded_best_val_measure = best_val_measure;
                const auto recorded_best_measure_table = resume_best_measure_table_;
                if (validation_has_loss) best_val_loss = current.val_loss;
                if (judge) {
                    best_val_measure = val_measured;
                    resume_best_measure_table_ = current.val_measure.table;
                }
                bool kept = true;
                epochs_without_improvement = 0;
                if (save_best_checkpoint) {
                    // A checkpoint v2 (TRN-20): the weights with the optimizer
                    // and the scheduler of this epoch, so the end-of-run
                    // restore puts back all three.
                    resume_best_val_loss_ = best_val_loss;
                    resume_best_val_measure_ = best_val_measure;
                    resume_epochs_without_improvement_ = 0;
                    if (!SaveBestCheckpoint(epoch, val_loss_now)) {
                        kept = false;
                        // Not recorded: the best stays the one on disk, and a
                        // later epoch is compared with it, so the end of the
                        // run restores the best that was really kept.
                        best_val_loss = recorded_best_val_loss;
                        resume_best_val_loss_ = recorded_best_val_loss;
                        best_val_measure = recorded_best_val_measure;
                        resume_best_val_measure_ = recorded_best_val_measure;
                        resume_best_measure_table_ = recorded_best_measure_table;
                    } else {
                        TrainingTraceCollector::Instance()
                            .RecordCheckpointSaved(
                                epoch,
                                PathText(run_folder_ / best_record_->folder),
                                validation_has_loss ? current.val_loss : 0.0f,
                                validation_has_loss ? current.val_accuracy : kNoAccuracy,
                                true);
                        spdlog::info(
                            "TrainingExecutor: Best validation checkpoint saved at epoch {} ({})",
                            epoch,
                            chosen_by(validation_score, val_measured));
                    }
                }
                // Publish the same best epoch that can be restored after the run.
                if (kept) {
                    UpdateMetrics([&](TrainingMetrics& m) {
                        if (judge) {
                            m.best_val_measure = val_measured;
                            m.best_measure_epoch = epoch;
                            m.best_measure_table = resume_best_measure_table_;
                        } else {
                            m.best_loss_epoch = epoch;
                        }
                    });
                }
            } else {
                if (epochs_without_improvement < (std::numeric_limits<int>::max)())
                    ++epochs_without_improvement;
                if (judge) {
                    spdlog::info("TrainingExecutor: No validation improvement for {} epoch(s) (best val {}={})",
                                 epochs_without_improvement, MeasureMidName(*judge), FineMeasureText(*judge, best_val_measure.value_or(0.0f)));
                } else {
                    spdlog::info("TrainingExecutor: No validation improvement for {} epoch(s) (best val_loss={:.4f})",
                                 epochs_without_improvement, best_val_loss);
                }
                if (early_stopping_patience > 0 && !cut_short &&
                    epochs_without_improvement >= early_stopping_patience) {
                    spdlog::info("TrainingExecutor: Early stopping after {} non-improving epoch(s) (patience={})",
                                 epochs_without_improvement, early_stopping_patience);
                    terminal_status = "early_stopped";
                    terminal_reason = "validation_" + (judge ? judge->key : std::string("loss")) + "_plateau_patience_" +
                                      std::to_string(early_stopping_patience);
                    UpdateMetrics([&](TrainingMetrics& m) {
                        m.terminal_status = terminal_status;
                        m.terminal_reason = terminal_reason;
                        m.status_message =
                            "Early stopping: validation " + (judge ? MeasureMidName(*judge) : std::string("loss")) + " plateaued";
                    });
                    stop_after_epoch = true;
                }
            }
            if (judge) {
                const TrainingRunLive best = GetLiveMetrics();
                if (best.best_val_measure)
                    spdlog::info("Best so far: epoch {}, val_{}={}", best.best_measure_epoch, judge->key,
                                 MeasureText(*judge, *best.best_val_measure));
            }
        }
        const bool limit_ends_run = limit != RunLimit::None && !stop_after_epoch;
        if (limit_ends_run) {
            terminal_status = "completed";
            terminal_reason = RunLimitCode(limit, config_.loader);
            stop_after_epoch = true;
        }

        // An early stop makes this the last epoch for "after the last epoch".
        // The dashboard reads the executor's metrics inside this callback.
        // Publish after selection, including rollback if the checkpoint write failed.
        if (epoch_cb) {
            epoch_cb(epoch, current.train_loss, current.train_accuracy,
                     validation_has_loss ? current.val_loss : std::numeric_limits<float>::quiet_NaN(),
                     validation_has_loss ? current.val_accuracy : kNoAccuracy,
                     epoch_time);
        }

        if (generation_preview_ &&
            ShouldRunPreviewAfterEpoch(config_.generation_preview, epoch, stop_after_epoch ? epoch : epochs)) {
            GenerationPreviewPoint point;
            point.kind = "epoch";
            point.epoch = epoch;
            point.total_epochs = epochs;
            point.step = OptimizerSteps();
            if (validation_has_loss) point.validation_loss = current.val_loss;
            if (!RunGenerationPreview(point)) {
                // A stop during the preview: the epoch is whole, so a stop
                // with a checkpoint keeps it as the epoch's end would.
                keep_epoch_end_checkpoint();
                break;
            }
        }

        if (layer_snapshot_schedule_ || !studio_graph_.empty()) {
            TrainingEpochRecord record;
            record.epoch = epoch;
            record.log_line = std::move(epoch_message);
            record.train_loss = train_score.loss;
            record.train_metric = train_score.value;
            record.train_rmse = train_score.rmse;
            record.train_no_pairs = train_score.no_pairs;
            record.train_detail = train_score.detail;
            if (current.data_wait_share >= 0.0f) record.data_wait = current.data_wait_share;
            if (validation_has_loss) {
                record.val_loss = validation_score.loss;
                record.val_metric = validation_score.value;
                record.val_rmse = validation_score.rmse;
                record.val_no_pairs = validation_score.no_pairs;
                record.val_detail = validation_score.detail;
            }
            snapshot_run_record_.epochs.push_back(std::move(record));
            const bool final_epoch = epoch == epochs || stop_after_epoch;
            const bool snapshot_due = layer_snapshot_schedule_ &&
                (final_epoch || epoch % std::max(1, layer_snapshot_schedule_->every_epochs) == 0);
            if (snapshot_due) TakeLayerSnapshot(epoch, training_run_id);
            // Publish a complete curve beside each snapshot. Between snapshots
            // keep the points in memory. The final flush also covers cancellation.
            if ((snapshot_due || final_epoch) && (!layer_snapshot_schedule_ || layer_snapshot_schedule_->save)) {
                snapshot_run_record_.scores = training_trace.Scores();
                std::string error;
                if (!SaveTrainingRunRecord(snapshot_run_record_, &error))
                    spdlog::warn("TrainingExecutor: could not save the recorded curve: {}", error);
            }
        }

        // Notify plugin hooks: epoch end
        {
            cyxwiz::plugin::TrainingContext ctx;
            ctx.current_epoch = epoch;
            ctx.total_epochs = epochs;
            ctx.train_loss = current.train_loss;
            ctx.train_accuracy = current.train_accuracy;
            ctx.val_loss = val_loss_now;
            ctx.val_accuracy = validation_has_loss
                ? current.val_accuracy
                : kNoAccuracy;
            ctx.learning_rate = optimizer_
                ? static_cast<float>(optimizer_->GetLearningRate())
                : config_.learning_rate;
            cyxwiz::plugin::PluginTrainingHookManager::Instance().NotifyEpochEnd(ctx);
        }

        if (stop_after_epoch) {
            // A larger limit goes on from here; one reached inside the epoch
            // left its checkpoint where the training pass ended.
            if (limit_ends_run && whole_epoch) keep_epoch_end_checkpoint();
            break;
        }

        // Resume checkpoint at the epoch boundary (TOFIX118 P4e).
        keep_epoch_end_checkpoint();

        // Reset batchers for next epoch
        {
            if (active_sequence_batcher) {
                // The next epoch begins with its own seed (BeginEpoch).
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
                // The Train batcher's next epoch begins with its own seed
                // (BeginEpoch, at the epoch's start).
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
    if (round_run_ && round_run_->on_done) round_run_->on_done(*model_);

    TrainingMetrics final_metrics = GetMetrics();

    // Mark complete. A range test that has its curve completed (TOFIX242
    // 2.2e, TRN-23: it ended as a stop, "cancelled / user_cancelled").
    // A Stop that comes while the last epoch ends (its preview, its checkpoint)
    // is a Stop, whatever ended the epochs: what follows a run is left out.
    if (const bool stopped = stop_requested_.load(); stopped || terminal_status.empty()) {
        terminal_status = stopped ? "cancelled" : "completed";
        terminal_reason = stopped            ? "user_cancelled"
                          : range_test_done_ ? "range_test_finished"
                                             : "completed_all_epochs";
    }
    const std::string limit_words = RunLimitWords(terminal_reason);
    if (!limit_words.empty()) {
        // An optimizer node's schedule has run out with the steps (CheckResumePlan).
        const bool goes_on = resume_enabled_ && (run_plan_.schedule_over_epochs.empty() ||
                                                 terminal_reason == RunLimitCode(RunLimit::Minutes, config_.loader));
        spdlog::info("TrainingExecutor: the run is complete at optimizer step {}: {}{}", OptimizerSteps(), limit_words,
                     goes_on ? ". To train on, raise it and resume the run" : "");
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
        } else if (range_test_) {
            m.status_message = "Learning rate range test finished";
        } else if (!limit_words.empty()) {
            m.status_message = "Training complete: " + limit_words;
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

    // The best restore and the held-out test follow a training run; a stop
    // skips them, and a range test (which trains a throwaway copy) by intent.
    const bool after_training = !stop_requested_.load() && !range_test_;
    if (save_best_checkpoint && best_record_) {
        final_metrics.best_checkpoint = PathText(run_folder_ / best_record_->folder);
        UpdateMetrics([&](TrainingMetrics& m) { m.best_checkpoint = final_metrics.best_checkpoint; });
    }
    // The best is restored whole (TRN-20): the weights, the optimizer's
    // moments and steps, and the scheduler, as saved at the best epoch.
    if (after_training && save_best_checkpoint && best_record_) {
        const std::string best_checkpoint = final_metrics.best_checkpoint;
        std::string best_error;
        const auto best = OpenCheckpoint(best_checkpoint, best_error);
        TrainingCheckpointState best_state;
        if (!best || !best->LoadTrainingState(*model_, *optimizer_, best_state, best_error)) {
            spdlog::warn("TrainingExecutor: the best checkpoint {} could not be restored ({}); the final weights are "
                         "the last epoch's", best_checkpoint, best_error);
        } else {
            const CheckpointMetadata restored_record = best->Record();
            const CheckpointMetadata* restored = &restored_record;
            {
                if (scheduler_controller_ && best_state.scheduler) {
                    std::string scheduler_error;
                    if (!scheduler_controller_->Restore(
                            *best_state.scheduler,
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
                final_metrics.restored_checkpoint_val_loss = restored->val_loss;
                final_metrics.restored_checkpoint_val_accuracy = restored->val_accuracy;
                final_metrics.active_model_provenance =
                    "restored_best_checkpoint";
                UpdateMetrics([&](TrainingMetrics& m) {
                    m.checkpoint_used = best_checkpoint;
                    m.restored_checkpoint_epoch = restored->epoch;
                    m.restored_checkpoint_step = restored->global_step;
                    m.restored_checkpoint_val_loss = restored->val_loss;
                    m.restored_checkpoint_val_accuracy = restored->val_accuracy;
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
                    restored->val_accuracy, best_val_measure, restored->global_step);
                spdlog::info("TrainingExecutor: Restored best checkpoint from epoch {} ({})", restored->epoch,
                             chosen_by(training_trace.Scores().restored, best_val_measure));
            }
        }
    }

    const int evaluated_epoch = final_metrics.restored_checkpoint_epoch > 0
        ? final_metrics.restored_checkpoint_epoch : final_metrics.last_executed_epoch;
    // The test pass, marked while it runs
    const auto evaluate_test = [this](TrainingPassBatches& test_batches) {
        const PassMark testing([this](TrainingRunPass pass) { UpdateMetrics([pass](TrainingMetrics& m) { m.pass = pass; }); },
                               TrainingRunPass::Test);
        return Evaluate(test_batches);
    };
    // A test that a stop cut short is not the Test part's: the run has none.
    const auto test_ended = [this] {
        if (!ShouldStop()) return true;
        spdlog::info("TrainingExecutor: the held-out test did not run to its end; the run has no test metrics");
        return false;
    };
    if (after_training && active_sequence_batcher) {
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
            TrainingPassBatches test_batches(*active_sequence_batcher, *label_policy_);
            const auto test_evaluation = evaluate_test(test_batches);
            if (test_ended()) {
                UpdateMetrics([&test_evaluation](TrainingMetrics& m) {
                    m.test_loss = test_evaluation.loss;
                    m.test_accuracy = test_evaluation.accuracy;
                    m.test_token_accuracy = test_evaluation.accuracy;
                    m.test_entity_f1 = test_evaluation.entity_f1;
                    m.test_token_count = test_evaluation.token_count;
                    m.test_margin = static_cast<float>(test_evaluation.margins.MeanMargin());
                    m.test_reward_accuracy = static_cast<float>(test_evaluation.margins.RewardAccuracy());
                    m.has_test_metrics = true;
                });
                final_metrics.test_loss = test_evaluation.loss;
                final_metrics.test_accuracy = test_evaluation.accuracy;
                final_metrics.test_token_accuracy = test_evaluation.accuracy;
                final_metrics.test_entity_f1 = test_evaluation.entity_f1;
                final_metrics.test_token_count = test_evaluation.token_count;
                final_metrics.test_margin = static_cast<float>(test_evaluation.margins.MeanMargin());
                final_metrics.test_reward_accuracy = static_cast<float>(test_evaluation.margins.RewardAccuracy());
                final_metrics.has_test_metrics = true;
                auto test_score = ReportScore(metric_kind, evaluated_epoch, test_evaluation.loss, test_evaluation.accuracy,
                    0.f, 0.f, no_measure);
                test_score.samples = num_test_samples;
                training_trace.RecordHeldOutTestMetrics(test_score, final_metrics.active_model_provenance,
                                                        final_metrics.checkpoint_used);
                spdlog::info(
                    "TrainingExecutor: Held-out Sequence test metrics "
                    "test_loss={:.4f}, token_acc={:.2f}%{} "
                    "({} samples, {} tokens)",
                    test_evaluation.loss,
                    test_evaluation.accuracy * 100.0f,
                    preference_reference_
                        ? fmt::format(", margin={:.4f}, reward_acc={:.2f}%", test_evaluation.margins.MeanMargin(),
                                      test_evaluation.margins.RewardAccuracy() * 100.0)
                    : config_.sequence_batch.create_causal_lm_targets
                        ? std::string()
                        : fmt::format(", entity_f1={:.2f}%", test_evaluation.entity_f1 * 100.0f),
                    active_sequence_batcher->GetNumSamples(),
                    test_evaluation.token_count);
            }
        } else if (active_sequence_batcher->HasPhase(BatcherPhase::Test)) {
            spdlog::warn(
                "TrainingExecutor: configured Sequence test split produced "
                "0 held-out samples; test metrics were skipped");
        }
    } else if (after_training && active_test_ibatcher && num_test_samples > 0) {
        // num_test_samples: counted in the test phase (a batcher's count
        // follows its phase; out of it, a wired test set reads 0).
        model_->SetTraining(false);
        ObjectiveEvaluationMetrics test_evaluation;
        if (held_out_classes) {
            test_evaluation.loss = std::numeric_limits<float>::quiet_NaN();
        } else {
            active_test_ibatcher->SetPhase(test_batcher_phase);
            try {
                TrainingPassBatches test_batches(*active_test_ibatcher, config_);
                test_evaluation = evaluate_test(test_batches);
            } catch (MissingValuesError& e) {
                if (supplied_role_input(config_.dataset_roles.test)) e.SetSuppliedRole("Test");
                throw;
            }
            active_test_ibatcher->SetPhase(train_batcher_phase);
        }
        RunMeasureValue test_measure = test_evaluation.measure.value_or(RunMeasureValue{});
        if ((config_.pair_metrics || config_.retrieval_metrics) && metric_eval_test && !ShouldStop()) {
            const PassMark testing(
                [this](TrainingRunPass pass) { UpdateMetrics([pass](TrainingMetrics& m) { m.pass = pass; }); },
                TrainingRunPass::Test);
            const MetricEvaluation evaluation =
                EvaluateRowMetrics(*metric_eval_test, test_batcher_phase, train_batcher_phase, kPairScoreSteps);
            if (!ShouldStop()) {
                spdlog::info("Held-out test: {}", DescribeMetricEvaluation(evaluation));
                if (rows_judge) test_measure = MeasureValueOf(evaluation, config_);
                const std::optional<PairScores> scores = PairScoresOf(evaluation, config_);
                UpdateMetrics([&](TrainingMetrics& m) {
                    m.test_pair_metrics = evaluation.pair;
                    m.test_retrieval_metrics = evaluation.retrieval;
                    m.test_pair_scores = scores;
                });
                // Kept with the model they are of: its threshold is what a later
                // comparison of two recordings reads.
                if (scores && !final_metrics.checkpoint_used.empty()) {
                    if (const std::string error = WriteCheckpointPairScores(final_metrics.checkpoint_used, *scores);
                        !error.empty())
                        spdlog::warn("TrainingExecutor: the test's threshold and scores were not kept with the best "
                                     "checkpoint: {}", error);
                }
            }
        }
        if (test_ended()) {
            UpdateMetrics([&](TrainingMetrics& m) {
                m.test_loss = test_evaluation.loss;
                m.test_accuracy = test_evaluation.accuracy;
                m.test_mae = test_evaluation.mae;
                m.test_rmse = test_evaluation.rmse;
                m.test_measure = test_measure;
                m.has_test_metrics = true;
            });
            final_metrics.test_measure = test_measure;
            final_metrics.test_loss = test_evaluation.loss;
            final_metrics.test_accuracy = test_evaluation.accuracy;
            final_metrics.test_mae = test_evaluation.mae;
            final_metrics.test_rmse = test_evaluation.rmse;
            final_metrics.has_test_metrics = true;
            const std::string test_beside =
                measure && !test_measure.text.empty()
                    ? ", test_" + measure->key + "=" + test_measure.text +
                          (measure->has_train_value ? std::string() : test_measure.log_extra)
                    : std::string();
            if (held_out_classes) {
                TrainingTraceCollector::Instance().RecordRuntimeEvent("HeldOutTest", MeasureHeaderWords(*measure, test_measure));
                spdlog::info("TrainingExecutor: Held-out test metrics test_{}={} ({} samples)", measure->key,
                             test_measure.value ? test_measure.text
                                                : measure->none_log + (test_measure.note.empty() ? "" : " (" + test_measure.note + ")"),
                             num_test_samples);
            } else {
                auto test_score = ReportScore(metric_kind, evaluated_epoch, test_evaluation.loss, test_evaluation.accuracy,
                    test_evaluation.mae, test_evaluation.rmse, &test_measure);
                test_score.samples = num_test_samples;
                training_trace.RecordHeldOutTestMetrics(test_score, final_metrics.active_model_provenance,
                                                        final_metrics.checkpoint_used);
                if (measured_only) {
                    spdlog::info("TrainingExecutor: Held-out test metrics test_loss={:.4f}{} ({} samples)",
                                 test_evaluation.loss, test_beside, num_test_samples);
                } else if (regression_metrics) {
                    spdlog::info(
                        "TrainingExecutor: Held-out test metrics test_loss={:.4f}, "
                        "test_mae={:.4f}, test_rmse={:.4f}{} ({} samples)",
                        test_evaluation.loss, test_evaluation.mae,
                        test_evaluation.rmse, test_beside,
                        num_test_samples);
                } else {
                    spdlog::info("TrainingExecutor: Held-out test metrics test_loss={:.4f}, test_acc={:.2f}%{} ({} samples)",
                                 test_evaluation.loss, test_evaluation.accuracy * 100.0f, test_beside,
                                 num_test_samples);
                }
            }
        }
    } else if (after_training && active_test_ibatcher) {
        spdlog::warn("TrainingExecutor: configured test split produced 0 held-out samples; "
                     "test metrics were skipped");
    }

    // Embedding Output (TOFIX140 A5): the trained encoder's embeddings of the
    // chosen partition, written to a Parquet file. Not after a range test: its
    // model trained at rising rates and is thrown away (TOFIX242 push review).
    if (config_.embedding_output && after_training) {
        std::vector<EmbeddingExportPart> parts;
        const std::string& partition = config_.embedding_output_partition;
        if (partition == "all" || partition == "train")
            parts.push_back({"train", metric_eval_train, train_batcher_phase, config_.metric_sampling == MetricSampling::None});
        if ((partition == "all" || partition == "validation") && num_val_samples > 0)
            parts.push_back({"validation", metric_eval_val, val_batcher_phase});
        if ((partition == "all" || partition == "test") && num_test_samples > 0)
            parts.push_back({"test", metric_eval_test, test_batcher_phase});
        try {
            model_->SetTraining(false);
            const size_t rows = WriteEmbeddingsParquet(
                parts, [this](const Batch& batch) { return ForwardEmbeddings(*model_, config_, batch); },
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

    // Post-training facts arrive after the final curve point and must survive reopening the run.
    if (!snapshot_run_record_.epochs.empty() && (!layer_snapshot_schedule_ || layer_snapshot_schedule_->save)) {
        snapshot_run_record_.scores = training_trace.Scores();
        snapshot_run_record_.ended = terminal_reason;
        std::string error;
        if (!SaveTrainingRunRecord(snapshot_run_record_, &error))
            spdlog::warn("TrainingExecutor: could not save the final training record: {}", error);
    }

    if (stop_requested_.load()) {
        CrashRunRecorder::Instance().MarkCancelled();
        TrainingTraceCollector::Instance().FinishRun("cancelled");
    } else if (terminal_status == "early_stopped") {
        CrashRunRecorder::Instance().MarkEarlyStopped(terminal_reason);
        TrainingTraceCollector::Instance().FinishRun("early_stopped");
    } else {
        CrashRunRecorder::Instance().MarkCompleted(terminal_reason);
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

MetricEvaluation TrainingExecutor::EvaluateRowMetrics(IBatcher& rows, BatcherPhase phase, BatcherPhase training_phase,
                                                      size_t score_steps) {
    if (!model_) throw std::runtime_error("TrainingExecutor::EvaluateRowMetrics: the model is not built");
    MetricEvaluationSpec spec = MetricEvaluationSpecFor(config_);
    spec.score_bins = score_steps;
    rows.SetPhase(phase);
    MetricEvaluation evaluation = EvaluateMetricLearning(
        rows, [this](const Batch& batch) { return ForwardEmbeddings(*model_, config_, batch); }, spec,
        [this] { return ShouldStop(); });
    rows.SetPhase(training_phase);
    return evaluation;
}

std::string TrainingExecutor::SetAngularMargins(std::optional<int> epoch) {
    std::string words;
    for (size_t i = 0; objective_ && i < objective_->Count(); ++i) {
        auto* loss = dynamic_cast<AngularMarginLoss*>(&objective_->LossAt(i));
        if (!loss) continue;
        const AngularMarginSettings settings = ResolveAngularMargin(objective_->ViewOf(i).loss_params);
        const float margin = epoch ? AngularMarginInEpoch(settings, *epoch) : settings.margin;
        loss->SetMargin(margin);
        words += (words.empty() ? "" : " / ") + fmt::format("{:.2f}", margin);
    }
    return words;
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
    bool force_step,
    bool report,
    std::map<std::string, Tensor>* gradients) {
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
    auto grads = gradients ? std::move(*gradients) : model_->GetGradients();
    if (grads.empty()) {
        return false;
    }
    if (report) health_sample_pending_ = true;
    if (studio_live_ && studio_live_->pending_update_ && config_.grad_accum_steps > 1)
        update_history::ObserveBatch(studio_live_->pending_update_, batch_num,
            loss_->GetReduction() == Reduction::Mean, gradient_weight, device_gradient_weight, grads);

    const int grad_accum_steps =
        training_contract::ClampGradientAccumulationSteps(
            config_.grad_accum_steps);
    const bool steps_now = force_step || gradient_accumulated_batches_ + 1 >= grad_accum_steps;
    if (device_gradient_weight) {
        if (device_gradient_weight->NumElements() != 1 || device_gradient_weight->GetDataType() != DataType::Float32)
            throw std::runtime_error("TrainingExecutor: gradient accumulation requires one Float32 device weight");
    } else if (!std::isfinite(gradient_weight) || gradient_weight < 0.0f) {
        throw std::runtime_error("TrainingExecutor: gradient accumulation weight must be finite and non-negative");
    }
    // (A Mean batch weighing 0 on the host counted nothing: the window steps it as zeros, as before.)
    const bool counted = loss_->GetReduction() != Reduction::Mean || device_gradient_weight != nullptr ||
                         gradient_weight > 0.0f;
    if (gradient_accumulated_batches_ == 0 && steps_now && counted) {
        // A window of one batch (TOFIX242 2.2b, TRN-09): the step's gradients
        // are the backward's as they are. Weighing them by the batch's loss
        // denominator and dividing again was two more passes over every
        // gradient, and (g * w) / w is not g in the last bits.
        record_accumulation();
        StepWith(std::move(grads), epoch, batch_num, total_batches, batch_loss, current_acc, report);
        return true;
    }

    const bool mean_reduction = loss_->GetReduction() == Reduction::Mean;
    if (mean_reduction && gradient_accumulation_device_weight_initialized_ && !device_gradient_weight)
        throw std::runtime_error("TrainingExecutor: missing device denominator in a gradient window");
    // Validate the entire incoming set before changing a partial window.
    size_t matched = 0;
    for (const auto& [name, grad] : grads) {
        if (grad.GetDataType() != DataType::Float32) {
            throw std::runtime_error(
                "TrainingExecutor: gradient accumulation requires Float32 gradients for '" +
                name + "'");
        }

        const auto found = gradient_accumulator_.find(name);
        if (found == gradient_accumulator_.end()) continue;
        ++matched;
        if (found->second.Shape() != grad.Shape()) {
            throw std::runtime_error(
                "TrainingExecutor: gradient accumulation shape mismatch for '" +
                name + "'");
        }

    }

    std::optional<DeviceGradientWeights> weights;
    std::optional<HostGradientWeights> host;
    if (mean_reduction && device_gradient_weight) {
        const auto* ce = dynamic_cast<const CrossEntropyLoss*>(loss_.get());
        const Tensor* previous = gradient_accumulation_device_weight_initialized_
            ? &gradient_accumulation_device_weight_ : nullptr;
        std::optional<Tensor> prior_count;
        if (gradient_accumulated_batches_ > 0 && !previous) {
            // A batch whose IDs are device-only follows host-counted CE.
            // Move the one accumulated count to the device, once per window.
            if (!ce || !ce->GetClassWeights().empty() || ce->GetLabelSmoothing() != 0.f)
                throw std::runtime_error("TrainingExecutor: inconsistent gradient window denominator");
            prior_count.emplace(Tensor::FromSemanticArray(af::constant(gradient_accumulation_weight_, 1, f32), {1}));
            previous = &*prior_count;
        }
        weights = NextGradientWeights(*device_gradient_weight, previous, ce && !ce->GetClassWeights().empty());
    } else if (mean_reduction) {
        host = training_detail::NextHostGradientWeights(gradient_weight, gradient_accumulation_weight_);
    }
    // A parameter skipped by this batch still shares its denominator.
    if (matched != gradient_accumulator_.size() && (weights || (host && host->previous != 1.f))) {
        for (auto& [name, value] : gradient_accumulator_) {
            if (grads.count(name) || value.NumElements() == 0) continue;
            const auto old = tensor_math_utils::ElementwiseArray(value);
            value = EvaluatedGradient(weights ? weights->ScalePrevious(old) : old * host->previous, value);
        }
    }
    for (auto& [name, grad] : grads) {
        auto [position, inserted] = gradient_accumulator_.try_emplace(name);
        Tensor& accumulated = position->second;
        accumulated = AddGradient(std::move(grad), inserted ? nullptr : &accumulated,
                                  host ? &*host : nullptr, weights ? &*weights : nullptr);
    }
    ++gradient_accumulated_batches_;
    if (weights) {
        gradient_accumulation_device_weight_ = std::move(weights->total);
        gradient_accumulation_device_weight_initialized_ = true;
    } else if (host) {
        gradient_accumulation_weight_ = host->total;
    }
    if (!steps_now) {
        record_accumulation();
        // A reported batch shows the last step's norm
        if (report) PublishGradNorm();
        return false;
    }
    std::map<std::string, Tensor> averaged_grads = AverageGradientWindow();
    record_accumulation();
    StepWith(std::move(averaged_grads), epoch, batch_num, total_batches, batch_loss, current_acc, report);
    return true;
}

std::map<std::string, Tensor> TrainingExecutor::AverageGradientWindow() const {
    std::map<std::string, Tensor> averaged_grads;
    for (const auto& [name, accumulated] : gradient_accumulator_) {
        averaged_grads.emplace(name, GradientForStep(accumulated));
    }
    return averaged_grads;
}

void TrainingExecutor::StepGradientWindow(int epoch, int batch_num, int total_batches,
                                          float batch_loss, float current_acc, bool report) {
    StepWith(AverageGradientWindow(), epoch, batch_num, total_batches, batch_loss, current_acc, report);
}

void TrainingExecutor::StepWith(std::map<std::string, Tensor> gradients, int epoch, int batch_num,
                                int total_batches, float batch_loss, float current_acc, bool report) {
    CrashRunRecorder::Instance().MarkStage(
        TrainingTraceStage::UpdateParameters, epoch, batch_num,
        total_batches, batch_loss, current_acc);

    const auto optimizer_start = std::chrono::steady_clock::now();
    if (scheduler_controller_ &&
        scheduler_controller_->GetCompletedOptimizerSteps() == (std::numeric_limits<int>::max)())
        throw std::overflow_error("Training scheduler optimizer step count overflow");
    OptimizerStepSettings step_settings;
    step_settings.regularization_l1 = config_.regularization_l1;
    step_settings.regularization_l2 = config_.regularization_l2;
    step_settings.grad_clip_norm = config_.grad_clip_norm;
    // The health's gradient norms on the report cadence, not a pass over
    // every weight gradient each step (TOFIX242 2.2b, TRN-09)
    if (health_ && health_sample_pending_) {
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
        health_sample_pending_ = false;
    }
    // A plain Adam steps every tensor, with the clip, in one provider launch
    // while the run's provider takes it (optimizer_step.h)
    if (config_.optimizer_type == gui::NodeType::Adam) step_settings.joint_adam = &joint_adam_;
    if (studio_live_ && studio_live_->pending_update_)
        update_history::Before(studio_live_->pending_update_, *model_, module_provenance_, *optimizer_,
                               gradients, step_settings, batch_num, std::max(1, gradient_accumulated_batches_));
    GradientNorm norm = ApplyOptimizerStep(*model_, *optimizer_, gradients, step_settings);
    if (studio_live_ && studio_live_->pending_update_)
        update_history::After(std::move(studio_live_->pending_update_), *model_, *optimizer_, gradients, norm,
                              step_settings.joint_adam && step_settings.joint_adam->together);
    // Keep the raw norm (including NaN and infinity) on the device until a
    // reported batch needs it. CPU clipping already computed the host scalar.
    if (step_settings.grad_clip_norm > 0.0f) {
        pending_grad_norm_ = std::move(norm.device);
        if (!pending_grad_norm_) UpdateMetrics([host = norm.host](TrainingMetrics& m) { m.grad_norm = host; });
    }
    if (report) PublishGradNorm();
    TrainingProfileStageFence();
    const auto optimizer_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - optimizer_start).count();

    TraceBatchStage(report, TrainingTraceStage::UpdateParameters, epoch, batch_num,
                    total_batches, batch_loss, current_acc, optimizer_ms);

    UpdateMetrics([](TrainingMetrics& m) {
        if (m.optimizer_step_count == (std::numeric_limits<int>::max)())
            throw std::overflow_error("Training optimizer step count overflow");
        ++m.optimizer_step_count;
    });
    ++round_steps_;
    // Batches cut by length: later epochs can have more of them than the first,
    // which the schedule was laid by. Past its end its last rate stays.
    const bool schedule_over = graph_schedule_steps_ > 0 && scheduler_controller_ &&
                               scheduler_controller_->GetCompletedOptimizerSteps() >= graph_schedule_steps_;
    if (scheduler_controller_ && !schedule_over) {
        ApplySchedulerAdvance(
            scheduler_controller_->OnOptimizerStep());
    }
    if (range_test_) {
        const bool done = range_test_->Record(range_batch_loss_);
        const double next = range_test_->CurrentLearningRate();
        UpdateMetrics([this, next](TrainingMetrics& m) {
            // Append-only: the points the test added (the whole list was
            // copied every step)
            const auto& points = range_test_->Points();
            if (points.size() < m.range_points.size()) m.range_points.clear();
            m.range_points.insert(m.range_points.end(),
                                  points.begin() + static_cast<std::ptrdiff_t>(m.range_points.size()), points.end());
            m.range_stop_reason = range_test_->StopReason();
            m.learning_rate = next;
        });
        // The test has its curve: the run's own end, not a stop asked for
        if (done) range_test_done_ = true;
        else optimizer_->SetLearningRate(next);
    }

    ClearGradientWindow();
}

void TrainingExecutor::ClearGradientWindow() {
    gradient_accumulator_.clear();
    gradient_accumulated_batches_ = 0;
    gradient_accumulation_weight_ = 0.0;
    gradient_accumulation_device_weight_ = Tensor();
    gradient_accumulation_device_weight_initialized_ = false;
}

bool TrainingExecutor::CloseGradientWindow(int epoch, int batch_num, int total_batches,
                                           float batch_loss, float current_acc) {
    if (gradient_accumulated_batches_ == 0) return true;
    if (EndsUnfinished() && !FinishesWindow()) {
        // The run ends here: a part window is not a step it took
        ClearGradientWindow();
        return false;
    }
    // The pass ended on a batch not marked last (a wrapper skipped the source's
    // last batch, or trailing empty units): its window is still this epoch's.
    spdlog::debug("TrainingExecutor: epoch {} ended with {} batch(es) of gradients pending; stepping them",
                  epoch, gradient_accumulated_batches_);
    StepGradientWindow(epoch, batch_num, total_batches, batch_loss, current_acc, true);  // the pass end reports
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
        std::optional<Tensor> spatial;
        if (!schedule.named_sample && UsesSpatialSequentialInput(config_))
            spatial = SpatialBatchFromRows(schedule.features, config_.input_shape);
        const Tensor& input = spatial ? *spatial : schedule.features;
        const auto capture_start = std::chrono::steady_clock::now();
        LayerCaptureOptions options = schedule.options;
        options.images_batch_first = !spatial;  // TOFIX207
        options.input_channels = config_.image_channels;
        options.loss_weight = objective_->At(0).weight;
        // One backward here is one loss's: with several the step's gradients
        // are not these, so none are kept.
        if (objective_->Count() > 1) {
            options.gradients = false;
            std::erase_if(options.selection.stars, [](const auto& p) { return p.key.role == "gradient"; });
            if (!options.activations && !options.parameters) return;
        }
        std::shared_ptr<LayerCapture> capture;
        // Rows that are their own answer are a whole sample too.
        Batch own;
        const Batch* sample = schedule.named_sample.get();
        if (!sample && AnswerShapeOf(config_, 0) != AnswerShape::None) {
            own.data = schedule.features;
            own.size = own.data.Shape().front();
            sample = &own;
        }
        if (sample) {
            Tensor storage;
            auto step = TrainingPassBatches::SampleStep(*sample, config_, storage);
            capture = CaptureStep(*model_, *loss_, config_, step, options, module_provenance_);
        } else {
            capture = CaptureStep(*model_, *loss_, input, schedule.labels, options, module_provenance_);
        }
        capture->evaluation_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - capture_start).count();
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
                // Retention counts runs. A later epoch in this run does not
                // consume another slot or need another scan of the store.
                bool first_save;
                {
                    std::lock_guard lock(layer_snapshots_mutex_);
                    first_save = std::none_of(layer_snapshots_.begin(), layer_snapshots_.end(),
                                              [](const auto& s) { return !s.run_id.empty(); });
                }
                if (first_save) PruneLayerCaptures(schedule.keep_runs, options.selection.project, run_id);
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
        best_record_) {
        current_weights = model_->GetParameters();
        std::string best_error;
        const auto best = OpenCheckpoint(run_folder_ / best_record_->folder, best_error);
        if (best && best->LoadModel(*model_, best_error)) {
            point.weights = "best";
        } else {
            spdlog::warn("Generation preview at {}: the best checkpoint could not be loaded ({}); using the current "
                         "weights", where, best_error);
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
    optimizer_->SetNoDecayParameters(std::move(excluded));
}

void TrainingExecutor::EnableResumeCheckpoints(RunIdentity identity, int keep, int every_optimizer_steps) {
    resume_enabled_ = true;
    resume_identity_ = std::move(identity);
    resume_keep_ = std::max(1, keep);
    resume_every_steps_ = std::max(0, every_optimizer_steps);
}

PreparationManifest TrainingExecutor::CheckpointPreparation() const {
    PreparationManifest preparation;
    preparation.label_policy = label_policy_;
    preparation.role_transform = train_role_transform_;
    preparation.audio = RunAudioPreparation(config_);
    preparation.fitted_steps = config_.fitted_steps;
    preparation.data_split = RecordedDataSplit(config_);
    return preparation;
}

CheckpointDataSplit RecordedDataSplit(const TrainingConfiguration& config) {
    CheckpointDataSplit split;
    split.known = true;
    split.train = config.train_ratio;
    split.val = config.val_ratio;
    split.test = config.test_ratio;
    // With a group column the split was not by class: the record says what
    // the split did.
    split.group_column = config.dataset_roles.policy.group_column;
    split.whole_classes = config.dataset_roles.policy.whole_classes;
    split.stratified = config.stratified && split.group_column.empty() && !split.whole_classes;
    split.seed = config.split_seed;
    split.shuffle = config.dataset_roles.policy.shuffle;
    split.excluded_files = config.excluded_files;
    return split;
}

void TrainingExecutor::FillRunPlan(int epochs, int batch_size) {
    run_plan_.epochs = epochs;
    run_plan_.batch_size = batch_size;
    run_plan_.grad_accum_steps = training_contract::ClampGradientAccumulationSteps(config_.grad_accum_steps);
    run_plan_.validation_freq = std::max(1, config_.validation_freq);
    run_plan_.patience = std::max(0, config_.early_stopping_patience);
    run_plan_.strict = config_.strict_execution;
    // The optimizer as built (no step taken yet): its own name and settings.
    OptimizerState fresh;
    std::string error;
    if (optimizer_ && optimizer_->ExportState(fresh, error)) {
        run_plan_.optimizer = fresh.optimizer_type;
        run_plan_.optimizer_hyperparameters = fresh.hyperparameters;
    }
    run_plan_.learning_rate = config_.learning_rate;
    // DPO uses cross-entropy for token metrics. Persist the pair objective
    // so resume checks and the run record describe the update actually made.
    run_plan_.loss = config_.loss_type == gui::NodeType::PreferencePairLoss
                         ? "PreferencePairLoss"
                         : (loss_ ? loss_->GetName() : std::string());
    run_plan_.loss_parameters = config_.loss_params;
    // A graph with several losses (TOFIX251 251.15): every loss by its node,
    // so a resume names a change to any (`loss` above is the first's).
    run_plan_.losses.clear();
    if (objective_ && objective_->Count() > 1) {
        for (size_t i = 0; i < objective_->Count(); ++i) {
            const CompiledLoss& loss = objective_->At(i);
            run_plan_.losses.push_back({loss.node_id, loss.label, objective_->LossAt(i).GetName(), loss.params,
                                        static_cast<double>(loss.weight)});
        }
    }
    // The optimizer node's schedule is laid over the epochs when the first
    // epoch attaches it (AttachGraphScheduleIfPending).
    run_plan_.schedule_over_epochs = graph_schedule_pending_ ? config_.lr_schedule : std::string();
    run_plan_.stop_after_steps = config_.loader.stop_after_steps;
    run_plan_.stop_after_minutes = config_.loader.stop_after_minutes;
    run_plan_.validation_batch_size = config_.loader.validation_batch_size;
}

double TrainingExecutor::TrainedSeconds() {
    if (studio_live_) run_clock_.Exclude(std::exchange(studio_live_->held_seconds_, 0.0));
    return run_clock_.Seconds();
}

RunLimit TrainingExecutor::ReachedLimit() {
    const LoaderSettings& loader = config_.loader;
    if ((loader.stop_after_steps <= 0 && loader.stop_after_minutes <= 0) || round_run_ || range_test_) return RunLimit::None;
    return ReachedRunLimit(loader, loader.stop_after_steps > 0 ? OptimizerSteps() : 0,
                           loader.stop_after_minutes > 0 ? TrainedSeconds() : 0.0);
}

TrainingCheckpointState TrainingExecutor::CheckpointStateNow(int completed_epoch,
                                                            const std::optional<TrainingEpochProgress>& in_epoch) {
    TrainingCheckpointState state;
    TrainingResumeRuntime& runtime = state.runtime;
    runtime.plan = run_plan_;
    runtime.completed_epoch = completed_epoch;
    runtime.best_val_loss_set = std::isfinite(resume_best_val_loss_);
    runtime.best_val_loss = resume_best_val_loss_;
    runtime.best_val_measure = resume_best_val_measure_;
    runtime.best_measure_table = resume_best_measure_table_;
    runtime.epochs_without_improvement = resume_epochs_without_improvement_;
    runtime.model_seed = resume_model_seed_;
    runtime.dataloader_seed = config_.dataloader_seed;
    runtime.data_order_exact = data_order_exact_;
    runtime.training_seconds = TrainedSeconds();
    {
        // Copy only the fields the checkpoint owns, once under the metrics lock.
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        runtime.optimizer_step_count = metrics_.optimizer_step_count;
        runtime.scheduler_step_count = metrics_.scheduler_step_count;
        runtime.model_seed_drawn = metrics_.randomness.model_seed_drawn;
        runtime.dataloader_seed_drawn = metrics_.randomness.dataloader_seed_drawn;
        runtime.initialized_from = metrics_.initialized_from;
        runtime.loss_history = metrics_.loss_history;
        runtime.accuracy_history = metrics_.accuracy_history;
        runtime.mae_history = metrics_.mae_history;
        runtime.rmse_history = metrics_.rmse_history;
        runtime.validated_epochs = metrics_.validated_epochs;
        runtime.val_loss_history = metrics_.val_loss_history;
        runtime.val_accuracy_history = metrics_.val_accuracy_history;
        runtime.loss_histories = metrics_.loss_histories;
        runtime.val_mae_history = metrics_.val_mae_history;
        runtime.val_rmse_history = metrics_.val_rmse_history;
        runtime.learning_rate_history = metrics_.learning_rate_history;
        runtime.margin_history = metrics_.margin_history;
        runtime.reward_accuracy_history = metrics_.reward_accuracy_history;
        runtime.val_margin_history = metrics_.val_margin_history;
        runtime.val_reward_accuracy_history = metrics_.val_reward_accuracy_history;
        if (metrics_.measure) runtime.measure = metrics_.measure->key;
        runtime.measure_history = metrics_.measure_history;
        runtime.val_measure_history = metrics_.val_measure_history;
        for (const LearnedNumber& number : metrics_.learned) runtime.learned_histories[number.key] = number.history;
    }
    if (compute_path_now_) runtime.compute_path_json = compute_path_now_();
    runtime.in_epoch = in_epoch;
    runtime.best = best_record_;
    if (scheduler_controller_) {
        TrainingSchedulerResumeState scheduler_state;
        std::string scheduler_error;
        if (!scheduler_controller_->ExportResumeState(scheduler_state, scheduler_error))
            throw std::runtime_error("TrainingExecutor: the scheduler's state could not be exported for a "
                                     "checkpoint: " + scheduler_error);
        state.scheduler = std::move(scheduler_state);
    }
    RunIdentity& identity = state.identity;
    identity = resume_identity_;
    if (identity.loss_type.empty() && loss_) identity.loss_type = run_plan_.loss;
    // A graph with several losses (TOFIX251 251.15): the manifest names them all.
    if (resume_identity_.loss_type.empty() && objective_ && objective_->Count() > 1) {
        identity.loss_type.clear();
        for (size_t i = 0; i < objective_->Count(); ++i)
            identity.loss_type += (i == 0 ? "" : " + ") + objective_->LossAt(i).GetName();
    }
    if (identity.optimizer_type.empty()) identity.optimizer_type = run_plan_.optimizer;  // its own name (K5)
    if (identity.partition_fingerprint.empty())
        identity.partition_fingerprint = config_.dataset_roles.manifest.manifest_fingerprint;
    state.preparation = CheckpointPreparation();
    state.tokenizer = CheckpointTokenizerFromConfig(config_);
    return state;
}

bool TrainingExecutor::SaveBestCheckpoint(int epoch, float val_loss) {
    const std::string name = TrainingBestCheckpointName(epoch);
    const auto directory = run_folder_ / name;
    std::string save_error;
    TrainingCheckpointState state;
    try {
        state = CheckpointStateNow(epoch, std::nullopt);
    } catch (const std::exception& e) {
        save_error = e.what();
    }
    state.runtime.best.reset();  // it is the best
    std::string digest;
    if (!save_error.empty() ||
        !SaveTrainingCheckpoint(directory, CheckpointKind::Best, *model_, *optimizer_, state, save_error) ||
        !Sha256File(directory / "manifest.json", digest, save_error)) {
        // Loud: the run trains on, but the end restores the best kept before
        // this one (or the last weights), not this epoch's.
        const std::string kept = best_record_ ? "the best stays epoch " + std::to_string(best_record_->epoch)
                                              : std::string("no best is kept yet");
        spdlog::error("TrainingExecutor: the best checkpoint of epoch {} was not saved ({}): {}; {}", epoch,
                      PathText(directory), save_error, kept);
        TrainingTraceCollector::Instance().RecordRuntimeWarning(
            "BestCheckpoint.Failed", "epoch " + std::to_string(epoch) + ": " + save_error + "; " + kept);
        return false;
    }
    best_record_ = TrainingBestRecord{name, state.identity.run_id + "-" + name, digest, epoch, val_loss};
    // The older best goes unless a kept resume checkpoint names it; without
    // resume checkpoints, every resume checkpoint already there stays.
    PruneRunCheckpoints(run_folder_, resume_enabled_ ? resume_keep_ : std::numeric_limits<int>::max());
    return true;
}

bool TrainingExecutor::SaveResumeCheckpoint(int completed_epoch, const std::optional<TrainingEpochProgress>& in_epoch,
                                            bool by_clock) {
    // The clock counts from the end of a save, one that failed too
    struct Clock {
        std::chrono::steady_clock::time_point& last;
        ~Clock() { last = std::chrono::steady_clock::now(); }
    } clock{last_resume_save_};
    if (!in_epoch && completed_epoch == (std::numeric_limits<int>::max)()) {
        spdlog::warn("TrainingExecutor: reached the last representable epoch, no further resume is possible");
        return false;
    }
    const auto directory = run_folder_ / (in_epoch ? TrainingResumeCheckpointName(in_epoch->epoch, in_epoch->next_batch)
                                                    : TrainingResumeCheckpointName(completed_epoch + 1, 0));
    // Kept already at this batch: a stop that came while the last one was
    // being written. It is the stop's now: the clock does not replace it.
    if (in_epoch && PathText(directory) == GetMetrics().last_resume_checkpoint) {
        clock_checkpoint_.clear();
        return true;
    }
    std::string save_error;
    TrainingCheckpointState state;
    try {
        state = CheckpointStateNow(completed_epoch, in_epoch);
    } catch (const std::exception& e) {
        save_error = e.what();
    }
    if (!save_error.empty() ||
        !SaveTrainingCheckpoint(directory, CheckpointKind::Resume, *model_, *optimizer_, state, save_error)) {
        spdlog::warn("TrainingExecutor: resume checkpoint {} not saved: {}", PathText(directory), save_error);
        TrainingTraceCollector::Instance().RecordRuntimeEvent("ResumeCheckpoint.Failed", save_error);
        return false;
    }
    if (!clock_checkpoint_.empty() && clock_checkpoint_ != directory) {
        std::error_code ignored;
        std::filesystem::remove_all(clock_checkpoint_, ignored);
    }
    clock_checkpoint_ = by_clock ? directory : std::filesystem::path();
    PruneRunCheckpoints(run_folder_, resume_keep_ + (by_clock ? 1 : 0));  // on top of the epoch ends
    UpdateMetrics([&](TrainingMetrics& m) { m.last_resume_checkpoint = PathText(directory); });
    TrainingTraceCollector::Instance().RecordRuntimeEvent("ResumeCheckpoint.Saved", PathText(directory));
    if (resume_checkpoint_callback_) {
        resume_checkpoint_callback_(directory, in_epoch ? in_epoch->epoch : completed_epoch,
                                    in_epoch ? in_epoch->next_batch : 0);
    }
    return true;
}

void TrainingExecutor::SetResumeFrom(std::filesystem::path checkpoint) {
    resume_from_ = std::move(checkpoint);
}

TrainingSchedulerSpec OptimizerNodeScheduleSpec(const TrainingConfiguration& config, long long total_updates) {
    if (total_updates <= 0 || total_updates > (std::numeric_limits<int>::max)())
        throw std::out_of_range("lr_schedule requires a positive step count in the supported int range");
    if (!std::isfinite(config.warmup_ratio) || config.warmup_ratio < 0.0f || config.warmup_ratio >= 1.0f)
        throw std::invalid_argument("lr_schedule requires warmup_ratio in [0, 1)");
    if (config.lr_schedule == "one_cycle") {
        // torch.optim.lr_scheduler.OneCycleLR (cos, two phases, cycle_momentum off): from
        // learning_rate / 25 up to learning_rate over warmup_ratio of the updates, then
        // down to learning_rate / 250,000.
        OneCycleLRSchedulerSpec cycle;
        cycle.max_lr = config.learning_rate;
        cycle.total_steps = static_cast<int>(total_updates);
        cycle.pct_start = config.warmup_ratio;
        return cycle;
    }
    WarmupDecayLRSchedulerSpec spec;
    spec.peak_lr = config.learning_rate;
    spec.total_steps = static_cast<int>(total_updates);
    spec.warmup_steps = static_cast<int>(std::llround(config.warmup_ratio * static_cast<double>(total_updates)));
    spec.decay = config.lr_schedule == "warmup_linear" ? "linear"
               : config.lr_schedule == "warmup_constant" ? "constant" : "cosine";
    spec.min_lr_ratio = config.min_lr_ratio;
    return spec;
}

void TrainingExecutor::AttachGraphScheduleIfPending(size_t batches_per_epoch) {
    if (!graph_schedule_pending_) return;
    graph_schedule_pending_ = false;
    const int accumulation = training_contract::ClampGradientAccumulationSteps(config_.grad_accum_steps);
    const long long per_epoch = (static_cast<long long>(batches_per_epoch) + accumulation - 1) / accumulation;
    long long total = std::max<long long>(1, per_epoch * std::max(1, training_epochs_));
    // A run that stops after so many steps ends its schedule with them.
    if (config_.loader.stop_after_steps > 0 && !round_run_) total = std::min<long long>(total, config_.loader.stop_after_steps);
    std::string error;
    const auto resume_state = std::exchange(graph_schedule_resume_, std::nullopt);
    // Cut by length, this epoch can have another number of batches than the
    // run's first: a resumed run keeps the schedule its checkpoint was laid by.
    if (resume_state && config_.loader.batch_by == LoaderSettings::CountBy::Length) {
        const auto& saved = resume_state->scheduler_state.hyperparameters;
        if (const auto steps = saved.find("total_steps"); steps != saved.end()) total = static_cast<long long>(steps->second);
    }
    const TrainingSchedulerSpec spec = OptimizerNodeScheduleSpec(config_, total);
    graph_schedule_steps_ = static_cast<int>(total);
    scheduler_controller_ = std::make_unique<TrainingSchedulerController>(spec);
    if (!scheduler_controller_->Attach(*optimizer_, resume_state, error)) {
        scheduler_controller_.reset();
        throw std::runtime_error("TrainingExecutor: lr_schedule could not be attached: " + error);
    }
    const double first_lr = scheduler_controller_->GetScheduler()->GetLR();
    if (const auto* cycle = std::get_if<OneCycleLRSchedulerSpec>(&spec)) {
        spdlog::info("TrainingExecutor: lr_schedule=one_cycle max_lr={:.6g} rise={:.3g} of {} updates first_lr={:.6g}",
                     cycle->max_lr, cycle->pct_start, cycle->total_steps, first_lr);
    } else if (const auto* decay = std::get_if<WarmupDecayLRSchedulerSpec>(&spec)) {
        spdlog::info("TrainingExecutor: lr_schedule={} peak_lr={:.6g} warmup_steps={} total_updates={} "
                     "min_lr_ratio={:.3g} first_lr={:.6g}",
                     config_.lr_schedule, decay->peak_lr, decay->warmup_steps, decay->total_steps,
                     decay->min_lr_ratio, first_lr);
    }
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
        if (metrics.scheduler_step_count == (std::numeric_limits<int>::max)())
            throw std::overflow_error("Training scheduler step count overflow");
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
    stop_now_.store(true);
    RequestStop();
}

void TrainingExecutor::StopWithCheckpoint() {
    checkpoint_on_stop_.store(true);
    RequestStop();
}

void TrainingExecutor::RequestStop() {
    stop_requested_.store(true);
    if (studio_live_) studio_live_->Release(false);
    is_paused_.store(false);  // Unpause so thread can exit
}

void TrainingExecutor::Pause() {
    is_paused_.store(true);
    UpdateMetrics([](TrainingMetrics& m) {
        m.is_paused = true;
        m.status_message = "Training paused";
    });
}

void TrainingExecutor::Resume() {
    if (studio_live_ && studio_live_->Read().paused) studio_live_->Release(false);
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

TrainingRunLive TrainingExecutor::GetLiveMetrics() const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return static_cast<const TrainingRunLive&>(metrics_);
}

namespace {
template <typename T>
std::vector<T> EntriesSince(const std::vector<T>& series, size_t from) {
    return from < series.size() ? std::vector<T>(series.begin() + static_cast<std::ptrdiff_t>(from), series.end())
                                : std::vector<T>{};
}
}  // namespace

std::vector<EpochHealth> TrainingExecutor::HealthEpochsSince(size_t from) const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return EntriesSince(metrics_.health.epochs, from);
}

std::vector<LearningRateRangePoint> TrainingExecutor::RangePointsSince(size_t from) const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return EntriesSince(metrics_.range_points, from);
}

std::vector<double> TrainingExecutor::LearningRatesSince(size_t from) const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return EntriesSince(metrics_.learning_rate_history, from);
}

int TrainingExecutor::OptimizerSteps() const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return metrics_.optimizer_step_count;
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
    if (!is_paused_.load()) return !stop_requested_.load();
    // Only deterministic, stateless evaluation paths. The next batch is reseeded.
    const bool sample_ok = studio_live_ && layer_snapshot_schedule_ && !gradient_accumulated_batches_ &&
        resume_model_seed_ >= 0 && model_->AsSequentialModel() &&
        std::all_of(config_.layers.begin(), config_.layers.end(), [](const auto& layer) {
            using T = gui::NodeType;
            switch (layer.type) {
                case T::Dense: case T::Conv2D: case T::MaxPool2D: case T::AvgPool2D:
                case T::Flatten: case T::ReLU: case T::Sigmoid: case T::Softmax: case T::Tanh: return true;
                default: return false;
            }
        });
    if (studio_live_) studio_live_->Boundary(true, sample_ok);
    const auto paused_at = run_clock_.Now();
    while (is_paused_.load() && !stop_requested_.load()) {
        if (sample_ok && studio_live_->TakeRequest()) {
            const int epoch = GetLiveMetrics().current_epoch, update = OptimizerSteps();
            std::string error;
            try {
                const auto& sample = layer_snapshot_schedule_->features;
                auto previous = model_->ExchangeForwardObserver([&](size_t i, const Tensor& in, const Tensor& out, float) {
                    studio_live_->Sample(i, in, out, epoch, update);
                });
                struct Restore {
                    IExecutableModel& model;
                    IExecutableModel::LayerForwardObserver prior;
                    ~Restore() { model.SetLayerForwardObserver(std::move(prior)); model.SetTraining(true); }
                } restore{*model_, std::move(previous)};
                model_->SetTraining(false);
                model_->Forward(UsesSpatialSequentialInput(config_) ? SpatialBatchFromRows(sample, config_.input_shape) : sample);
            } catch (const std::exception& e) { error = e.what(); }
            studio_live_->FinishSample(error);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (studio_live_) studio_live_->Boundary(false, false);
    run_clock_.Exclude(std::chrono::duration<double>(run_clock_.Now() - paused_at).count());
    return !stop_requested_.load();
}

// =============================================================================
// The pass loops (TOFIX242 2.2c): one training epoch and one evaluation for
// every kind of batch. Rows and sequences had a loop each (and an evaluation
// each), already different (TRN-21): the per-batch reseed, the plugin hook's
// loss, the stop / mid-epoch checkpoints and the timings were each one's own.
// =============================================================================

namespace {

bool PluginBatchHooksListen() {
    return cyxwiz::plugin::PluginTrainingHookManager::Instance().GetHookCount() > 0;
}

}  // namespace

Tensor TrainingExecutor::StepForward(const TrainingStepInput& step) {
    if (!model_) throw std::runtime_error("TrainingExecutor::StepForward: the model is not built");
    last_predictions_ = ForwardStep(*model_, config_, step);
    return last_predictions_;
}

void TrainingExecutor::StepBackward(const std::vector<Tensor>& predictions, const TrainingStepInput& step) {
    if (!model_ || !objective_) throw std::runtime_error("TrainingExecutor::StepBackward: the model or loss is not built");
    objective_->Backward(*model_, predictions, step);
}

size_t TrainingExecutor::RunTrainingEpoch(TrainingPassBatches& batches, int epoch, BatchCallback batch_cb,
                                          PreferenceScoreCache* scores) {
    // The epoch's loss and metrics summed on the device (TOFIX242 2.2a): no
    // batch waits for the device; they are read on a report batch, and after
    // the loop when its last batch was not one (a pass that ended on an
    // unmarked batch, 2.1c).
    // Every loss's sums (TOFIX251 251.15): the epoch's loss is their total;
    // accuracy, MAE and RMSE are the first loss's (`metrics`).
    if (!objective_) throw std::runtime_error("TrainingExecutor: the loss is not built");
    UpdateMetrics([margin = SetAngularMargins(epoch)](TrainingMetrics& m) { m.angular_margin = margin; });
    ObjectivePass pass(*objective_, batchers_.sequence_labels, batches.Sequences());
    PassMetrics& metrics = pass.First();
    // A preference run's margins, read with the loss
    PreferenceMarginAccumulator pair_margins;
    PreferenceMarginTotals margin_totals;
    int batch_num = 0;
    size_t sample_count = 0;  // the epoch's (a resumed epoch's continue the checkpoint's)
    size_t pass_samples = 0;  // this pass's
    float current_loss = 0.0f;
    float current_acc = metrics.Accuracy();  // 0 before the first batch, or none at all
    std::vector<ReportWindow> report_windows(pass.Count());  // one per loss
    double fetch_total_ms = 0.0;
    double fetch_max_ms = 0.0;
    double wait_total_ms = 0.0;  // of the fetches, what the loop stood waiting (a queued batch: nothing)
    LoaderSample made;           // how the last batch was made
    bool last_batch_reported = false;
    int last_checked_batch = 0;
    PreferenceMarginSummary logged_pair;
    const auto read_epoch_sums = [&]() {
        pass.Read("TrainingExecutor::ReadAccumulatedLoss", "TrainingExecutor::ReadAccumulatedAccuracy");
        current_loss = pass.Total();
        current_acc = metrics.Accuracy();
        if (preference_reference_) {
            auto* latest = ShouldLogTrainingBatch(config_, batch_num) ? &logged_pair : nullptr;
            margin_totals = pair_margins.Read("TrainingExecutor::ReadPreferenceMargins", latest);
        }
    };
    // A NaN or infinite loss fails the run (TOFIX223 0.6) where the sums are
    // read: on the report cadence and at the pass's end (owner decision Q6,
    // 2026-11-27), naming the batches since the last check. A learning rate
    // range test ends on a non-finite loss itself (its Record, after the
    // step): that is its result, not a failure.
    // With several losses the one that became so is named (TOFIX251 251.15).
    const auto check_finite = [&]() {
        const std::string non_finite = range_test_ ? std::string() : pass.NonFiniteWords("the training loss");
        if (!non_finite.empty()) {
            const int from = last_checked_batch + 1;
            throw std::runtime_error(
                non_finite + " in epoch " +
                std::to_string(epoch) + ", " +
                (from == batch_num ? "batch " + std::to_string(batch_num)
                                   : "batches " + std::to_string(from) + "-" + std::to_string(batch_num)) +
                " (a learning rate too high, or NaN / infinite values in the data)");
        }
        last_checked_batch = batch_num;
    };
    // The epoch so far, for a resume checkpoint saved inside it. The loss is
    // checked first: a non-finite one fails the run here, before a checkpoint
    // (or a generation preview) holds the weights it made.
    const auto progress_read = [&]() {
        TrainingEpochProgress progress;
        progress.epoch = epoch;
        progress.next_batch = batch_num;
        progress.totals = metrics.totals;
        // The other losses' sums (TOFIX251 251.15).
        for (size_t i = 1; i < pass.Count(); ++i) progress.loss_totals.push_back(pass.Part(i).totals);
        if (pass.Gain()) {
            const SoundGain::Totals gain = pass.Gain()->Read("TrainingExecutor::ReadTrainGain");
            progress.gain_totals.assign(gain.begin(), gain.end());
        }
        progress.sample_count = sample_count;
        progress.metrics = metrics.tags;
        progress.margins = margin_totals;
        return progress;
    };
    const auto progress_now = [&]() {
        read_epoch_sums();
        check_finite();
        return progress_read();
    };
    const auto publish = [&](TrainingMetrics& m) {
        m.train_loss = current_loss;
        // Each loss's own, with several (read with the total).
        m.train_loss_parts.clear();
        if (pass.Count() > 1)
            for (size_t i = 0; i < pass.Count(); ++i) m.train_loss_parts.push_back(pass.Loss(i));
        m.train_accuracy = current_acc;
        if (metrics.Sequences()) {
            m.train_token_accuracy = current_acc;
            m.train_entity_f1 = metrics.EntityF1();
            m.train_token_count = metrics.tags.total_tokens;
            if (preference_reference_) {
                m.train_margin = static_cast<float>(margin_totals.MeanMargin());
                m.train_reward_accuracy = static_cast<float>(margin_totals.RewardAccuracy());
            }
        } else {
            m.train_mae = metrics.Mae();
            m.train_rmse = metrics.Rmse();
        }
    };

    const size_t total_batches = batches.NumBatches();
    if (total_batches > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("Training batch count exceeds the checkpoint and progress counter range");
    const int total = static_cast<int>(total_batches);
    AttachGraphScheduleIfPending(total_batches);
    UpdateMetrics([total](TrainingMetrics& m) {
        m.total_batches = total;
        m.current_batch = 0;
    });

    // Wall-clock start for the periodic progress log (training is not silent
    // between the first batch and the epoch's end).
    const auto epoch_start_time = std::chrono::steady_clock::now();
    // The epoch began in Train (BeginEpoch with its seed, TOFIX242 2.1a): its
    // order comes from (run seed, epoch) alone. Resumed inside this epoch
    // (TOFIX118 P4e-2; every kind of data, TOFIX242 2.6e): same order, so
    // skip what the checkpoint already trained (a skip reads what a batch
    // draws) and continue its running sums, whole.
    trained_epoch_.reset();
    if (pending_epoch_resume_ && pending_epoch_resume_->epoch == epoch) {
        const auto resume_point = *pending_epoch_resume_;
        pending_epoch_resume_.reset();
        if (resume_point.next_batch < 0 || static_cast<size_t>(resume_point.next_batch) > total_batches) {
            throw std::runtime_error("the checkpoint was taken after batch " + std::to_string(resume_point.next_batch) +
                                     " of epoch " + std::to_string(epoch) + ", but this epoch has " +
                                     std::to_string(total_batches) + " batches");
        }
        // Preserve the existing checkpoint if replay is interrupted. No
        // optimizer step has run and trained_epoch_ remains empty.
        if (!batches.Skip(static_cast<size_t>(resume_point.next_batch), [this] { return ShouldStop(); })) return 0;
        if (resume_point.next_batch < total && batches.Complete())
            throw std::runtime_error("No data remains after restoring the saved batch position");
        batch_num = resume_point.next_batch;
        last_checked_batch = batch_num;
        // Every loss's sums (TOFIX251 251.15): the plan check matched the
        // losses, so a checkpoint without them is not this run's.
        if (resume_point.loss_totals.size() + 1 != pass.Count()) {
            throw std::runtime_error("the checkpoint holds the sums of " +
                                     std::to_string(resume_point.loss_totals.size() + 1) + " losses; this run trains " +
                                     std::to_string(pass.Count()));
        }
        SoundGain::Totals gain{};
        if (resume_point.gain_totals.size() != (pass.Gain() ? gain.size() : 0))
            throw std::runtime_error("the checkpoint holds the SI-SDR gain's sums of another kind of run");
        std::copy(resume_point.gain_totals.begin(), resume_point.gain_totals.end(), gain.begin());
        if (pass.Gain()) pass.Gain()->Restore(gain);
        metrics.Restore(resume_point.totals, resume_point.metrics);
        for (size_t i = 1; i < pass.Count(); ++i) pass.Part(i).Restore(resume_point.loss_totals[i - 1], {});
        pair_margins.Restore(resume_point.margins);
        margin_totals = resume_point.margins;
        sample_count = static_cast<size_t>(resume_point.sample_count);
    }
    const int run_model_seed = GetLiveMetrics().randomness.model_seed;

    if (studio_live_) studio_live_->pending_update_.reset();
    TrainingStepInput step;
    bool stopped = false;  // the pass ended before its last batch
    const double trained_at_start = TrainedSeconds();
    while (!batches.Complete()) {
        // A stop between batches, or one that ends a pause (WaitWhilePaused
        // returns false): the same stop, so a paused run stopped with a
        // checkpoint keeps the batch it paused on. One that keeps a checkpoint
        // first closes the window it landed in (FinishesWindow).
        if ((ShouldStop() || !WaitWhilePaused()) && !FinishesWindow()) {
            // Keep the work done so far in this epoch (TOFIX118 gap 6): only
            // on a completed optimizer step, like the periodic checkpoint.
            if (checkpoint_on_stop_.load() && resume_enabled_ && batch_num > 0) {
                if (gradient_accumulated_batches_ == 0) {
                    SaveResumeCheckpoint(epoch - 1, progress_now());
                } else {
                    // A plain Stop (or a round's budget) cut the window short:
                    // the batches since the last step are not in the weights
                    // yet, no checkpoint can hold this batch, and the run says
                    // so.
                    const std::string newest = GetMetrics().last_resume_checkpoint;
                    const std::string message =
                        "stopped inside a gradient-accumulation window (" +
                        std::to_string(gradient_accumulated_batches_) + " batch(es) since the last optimizer " +
                        "step): no checkpoint at epoch " + std::to_string(epoch) + " batch " +
                        std::to_string(batch_num) + "; a resumed run continues from the newest resume checkpoint" +
                        (newest.empty() ? std::string(" (none yet)")
                                        : ", " + PathText(PathFromText(newest).filename()));
                    spdlog::warn("TrainingExecutor: {}", message);
                    TrainingTraceCollector::Instance().RecordRuntimeWarning("ResumeCheckpoint.Skipped", message);
                }
            }
            stopped = true;
            break;
        }
        // Stop after (steps, minutes) ends the pass on a completed optimizer
        // step. The checkpoint comes before the run's closing validation, so
        // a run resumed with a larger limit goes on as if it had not ended.
        if (batch_num > 0 && gradient_accumulated_batches_ == 0 && ReachedLimit() != RunLimit::None) {
            if (resume_enabled_ && pass_samples > 0) {
                SaveResumeCheckpoint(epoch - 1, progress_now());
                last_batch_reported = true;  // the sums are read
            }
            stopped = true;
            break;
        }

        // Each batch draws from (seed, epoch, batch), every kind of data
        // (owner decision Q5): its dropout and noise do not depend on what
        // drew before it, and a batch replayed after a mid-epoch resume draws
        // the same numbers.
        if (run_model_seed >= 0) {
            SeedCurrentArrayFireRandomEngine(
                TrainingStepSeed(static_cast<std::uint64_t>(run_model_seed), epoch, batch_num + 1));
        }

        CrashRunRecorder::Instance().MarkStage(TrainingTraceStage::GetNextBatch, epoch, batch_num + 1, total);
        const bool trace_batch = batch_num == 0 && studio_live_ && studio_live_->record_history &&
            epoch >= 1 && epoch <= backward_history::kEpochs && !preference_reference_ &&
            !studio_graph_.empty() && (!layer_snapshot_schedule_ || layer_snapshot_schedule_->save);
        if (trace_batch) batches.TracePrefix(1);
        const auto fetch_start = std::chrono::steady_clock::now();
        if (!batches.Next(step)) break;
        TrainingProfileStageFence();
        const double fetch_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fetch_start).count();
        const bool should_report = ShouldReportTrainingBatch(config_, batch_num + 1, total, step.last);
        auto loader = step.batch ? step.batch->loader : LoaderSample{};
        loader.node = config_.pin_memory_transfer.node_id;
        loader.requested = config_.loader_workers_requested < 0 ? config_.num_workers : config_.loader_workers_requested;
        loader.prefetch = config_.prefetch_factor;
        TraceBatchStage(should_report, TrainingTraceStage::GetNextBatch, epoch, batch_num + 1, total, 0.0f, kNoAccuracy,
                        static_cast<float>(fetch_ms), "ok", &loader);
        ++batch_num;
        sample_count += step.size;
        pass_samples += step.size;
        round_samples_ += step.size;
        fetch_total_ms += fetch_ms;
        fetch_max_ms = std::max(fetch_max_ms, fetch_ms);
        wait_total_ms += loader.wait_ms >= 0.0f ? loader.wait_ms : fetch_ms;
        made = loader;
        NotifyPluginBatch(true, epoch, batch_num, total, 0.0f, IsAccuracy(current_acc) ? 0.0f : kNoAccuracy);

        // The step, its error named once with the batch (TOFIX251 251.13,
        // the named error): "Batch 3 of epoch 1 (<its parts' shapes>): ...".
        // Preference Loss (DPO): the pair step runs its three policy forwards
        // and both backwards at once (its timing is the Forward stage's); the
        // loss is the pairs' mean and the token metrics read the chosen window.
        std::optional<PreferenceStepResult> pair_step;
        std::optional<float> own_loss;
        LossAggregationWeightValue loss_weight;
        float metrics_ms = 0.0f;
        auto metrics_start = std::chrono::steady_clock::now();
        try {
            CrashRunRecorder::Instance().MarkStage(TrainingTraceStage::Forward, epoch, batch_num, total);
            const auto forward_start = std::chrono::steady_clock::now();
            Tensor predictions;
            // Install before forward so a fused dense chain cannot hide a backward call.
            StudioRecording history_graph;
            std::optional<backward_history::Recorder> history;
            std::optional<backward_history::Pass> sparse_sample;
            if (trace_batch && step.batch) {
                backward_history::Pass record;
                record.run = snapshot_run_record_.run_id;
                record.epoch = epoch;
                record.batch = batch_num;
                record.update = OptimizerSteps();
                record.accumulation = gradient_accumulated_batches_;
                record.window = training_contract::ClampGradientAccumulationSteps(config_.grad_accum_steps);
                record.dataset = resume_identity_.dataset_fingerprint;
                record.partition = snapshot_run_record_.trace.membership.empty()
                    ? resume_identity_.partition_fingerprint : "roles-v1:" + snapshot_run_record_.trace.membership;
                record.device = GetLiveMetrics().randomness.execution_device;
                if (step.batch->row_ids.size() <= 65536) record.rows = step.batch->row_ids;
                const auto& receipt=step.batch->trace;
                if (receipt && !record.rows.empty() && receipt->rows==record.rows) {
                    if (receipt->origin.first_draw==0) record.origin=receipt->origin;
                    record.transforms=std::move(receipt->steps);
                }
                if (step.batch->HasSparseFeatures()) {
                    // Keep the row receipt without installing unsupported sparse pin hooks.
                    if (record.origin.reader==backward_history::ReaderKind::Sparse)
                        sparse_sample.emplace(std::move(record));
                } else {
                    history_graph = StudioRecording::Decode(studio_graph_);
                    auto& pending = studio_live_->pending_update_;
                    if (studio_live_->record_updates && !record.run.empty() && !record.accumulation) {
                        pending = std::make_shared<update_history::Step>();
                        pending->run = record.run;
                        pending->epoch = epoch;
                        pending->revision = history_graph.revision;
                        pending->batch = batch_num;
                        pending->total_batches = total;
                        pending->before_step = record.update;
                    }
                    history.emplace(*model_, module_provenance_, *objective_, history_graph, std::move(record),
                                    pending.get());
                }
            }
            // Install after the recorder and before breakpoints so all observers chain.
            auto health_scope = studio_live_ && studio_live_->health_session
                ? studio_live_->health_session->Observe(*model_, step, epoch, batch_num,
                    UsesSpatialSequentialInput(config_), bool(preference_reference_)) : nullptr;
            // Preserve existing instrumentation through the entire observed step.
            struct ReverseScope {
                IExecutableModel* model = nullptr;
                IExecutableModel::LayerBackwardObserver prior;
                ~ReverseScope() {
                    if (model) model->SetLayerBackwardObserver(std::move(prior));
                }
            } reverse;
            std::optional<LivePinScope> pins;
            if (studio_live_ && studio_live_->Armed()) {
                if (preference_reference_)
                    studio_live_->Unsupported("Live watches are unavailable for preference pairs.");
                else if (step.batch && step.batch->HasSparseFeatures())
                    studio_live_->Unsupported("Sparse CSR bypasses pin callbacks. Gradient coverage is unknown.");
                else {
                    studio_live_->BeginBatch(OptimizerSteps(), step.size, UsesSpatialSequentialInput(config_),
                                             epoch, batch_num);
                    if (studio_live_->PinMode()) pins.emplace(*model_, *studio_live_, epoch, batch_num);
                }
            }
            if (studio_live_ && studio_live_->Watching(true) && !preference_reference_) {
                reverse.model = model_.get();
                reverse.prior = model_->ExchangeBackwardObserver({});
                model_->SetLayerBackwardObserver([&](size_t i, const Tensor& gradient) {
                    if (reverse.prior) reverse.prior(i, gradient);
                    if (!pins && !ShouldStop()) studio_live_->ObserveBackward(i, gradient, epoch, batch_num);
                });
            }
            if (preference_reference_) {
                const auto reseed_chosen = [&] {
                    SeedCurrentArrayFireRandomEngine(
                        TrainingStepSeed(static_cast<std::uint64_t>(run_model_seed), epoch, batch_num));
                };
                pair_step = RunPreferenceBatch(*model_, *preference_reference_, *step.batch, preference_beta_,
                                               static_cast<int>(step.ignore_index), true,
                                               run_model_seed >= 0 ? std::function<void()>(reseed_chosen)
                                                                   : std::function<void()>(), scores);
                // The node's Weight, as a loss's own backward takes it.
                if (const float weight = objective_->At(0).weight; weight != 1.0f)
                    for (auto& [name, gradient] : pair_step->gradients) gradient = gradient * weight;
                predictions = last_predictions_ = pair_step->chosen_logits;
                pair_margins.Add(pair_step->margins);
            } else if (studio_live_ && studio_live_->Watching(false)) {
                // The observer lives only for this training forward. Restore it before
                // backward, validation or a scheduled evaluation capture can start.
                struct Restore {
                    IExecutableModel& model;
                    IExecutableModel::LayerForwardObserver prior;
                    ~Restore() { model.SetLayerForwardObserver(std::move(prior)); }
                } restore{*model_, model_->ExchangeForwardObserver({})};
                model_->SetLayerForwardObserver([&](size_t i, const Tensor& in, const Tensor& out, float ms) {
                    if (restore.prior) restore.prior(i, in, out, ms);
                    if (!ShouldStop() && (!pins || !pins->GraphForward()))
                        studio_live_->Observe(i, in, out, epoch, batch_num);
                });
                predictions = StepForward(step);
                studio_live_->EndPass();
                if (ShouldStop() && !StopKeepsBatch()) {
                    --batch_num;
                    sample_count -= step.size;
                    pass_samples -= step.size;
                    stopped = true;
                    break;
                }
            } else {
                predictions = StepForward(step);
            }
            if (!preference_reference_) {
                // A loss target the model makes (a Monotonic Alignment's
                // Durations, TOFIX251 251.16a), read after the forward.
                batches.ReadMadeTargets(*model_, step);
            }
            TrainingProfileStageFence();
            const auto forward_ms =
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - forward_start).count();
            TraceBatchStage(should_report, TrainingTraceStage::Forward, epoch, batch_num, total, 0.0f, kNoAccuracy,
                            forward_ms);
            if (epoch == 1 && batch_num == 1 && step.Rows()) {
                if (ShouldMaterializeFirstBatchDebugSamples(config_)) LogFirstBatchSample(*step.batch, predictions);
                else RecordSkippedFirstBatchDebugSampleDump();
            }

            CrashRunRecorder::Instance().MarkStage(TrainingTraceStage::ComputeLoss, epoch, batch_num, total);
            const auto loss_start = std::chrono::steady_clock::now();
            // Every loss's prediction (the model's heads) and loss on the device.
            const std::vector<Tensor> heads = objective_->Predictions(*model_, std::move(predictions));
            if (history && step.Rows() && step.targets && heads.size() == 1 &&
                config_.loss_type == gui::NodeType::CrossEntropyLoss)
                history->CaptureRows(*step.targets, heads.front());
            std::optional<backward_history::LossCapture> loss_capture;
            if (history && step.Rows() && !pair_step) loss_capture.emplace(*history);
            const std::vector<Tensor> batch_losses =
                pair_step ? std::vector<Tensor>{pair_step->loss} : pass.Forward(heads, step);
            loss_capture.reset();
            // The batch's own loss (the total): the range test reads every
            // batch's (the run is short); a plugin's OnBatchEnd gets it (the
            // plugin API's promise), read only while a plugin listens.
            if (range_test_ || PluginBatchHooksListen()) {
                const ScopedArrayFireHostSyncAttribution own_loss_attribution(
                    ArrayFireHostSyncCategory::LossScalarReadback,
                    range_test_ ? "TrainingExecutor::RangeTestBatchLoss" : "TrainingExecutor::PluginBatchLoss");
                own_loss = pass.BatchTotal(batch_losses).ReadData<float>()[0];
                if (range_test_) range_batch_loss_ = *own_loss;
            }
            TraceBatchStage(should_report, TrainingTraceStage::ComputeLoss, epoch, batch_num, total, current_loss,
                            kNoAccuracy, 0.0f, "device_resident");
            TrainingProfileStageFence();
            TrainingTraceCollector::Instance().RecordStageTiming(
                TrainingTraceStage::ComputeLoss, std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - loss_start).count());
            const auto backward = [&] {
                CrashRunRecorder::Instance().MarkStage(TrainingTraceStage::Backward, epoch, batch_num, total, current_loss);
                const auto start = std::chrono::steady_clock::now();
                if (!pair_step) StepBackward(heads, step);
                TrainingProfileStageFence();
                const auto ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
                TraceBatchStage(should_report, TrainingTraceStage::Backward, epoch, batch_num, total, current_loss, kNoAccuracy,
                                ms);
            };
            // A stopped reverse pass must never enter the metric sums, optimizer
            // window or resume cursor. Keep normal training's original order.
            if (reverse.model) {
                backward();
                studio_live_->EndPass(true);
                if (ShouldStop() && !StopKeepsBatch()) {
                    --batch_num;
                    sample_count -= step.size;
                    pass_samples -= step.size;
                    stopped = true;
                    break;
                }
            }
            metrics_start = std::chrono::steady_clock::now();
            // The batch's loss and metric sums, and below the report interval's
            // reads: the batch's metric work (timing only).
            if (pair_step) {
                // A pair batch weighs its pairs (the loss is their mean).
                loss_weight = LossAggregationWeightValue{static_cast<float>(pair_step->pairs), nullptr};
                metrics.AddLoss(pair_step->loss, loss_weight);
                metrics.Add(step, heads.front(), should_report);
            } else {
                loss_weight = pass.Add(batch_losses, heads, step, should_report);
            }
            // A step of several losses goes to the optimizer as it is: their
            // gradient accumulation is refused at Compile (ruling Q7).
            if (pass.Count() > 1) loss_weight = LossAggregationWeightValue{};
            TrainingProfileStageFence();
            metrics_ms =
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - metrics_start).count();

            if (!reverse.model) backward();
            if (history && !ShouldStop()) history->Finish();
            if (sparse_sample && !ShouldStop()) try {
                backward_history::Save(*sparse_sample);
            } catch (const std::exception& ex) {
                spdlog::warn("Could not save sparse sample history: {}",ex.what());
            }
        } catch (...) {
            RethrowNamingBatch("Batch " + std::to_string(batch_num) + " of epoch " + std::to_string(epoch), *step.batch);
        }

        metrics_start = std::chrono::steady_clock::now();
        last_batch_reported = should_report;
        if (should_report) {
            read_epoch_sums();
            if (ReportWindow::Ends(epoch, batch_num)) {
                // Each loss's window, times its weight: the total's window.
                float window_loss = 0.0f;
                std::vector<float> window_parts;  // each loss's own, with several
                for (size_t i = 0; i < pass.Count(); ++i) {
                    const float part = report_windows[i].Loss(objective_->LossAt(i).GetReduction(), pass.Loss(i),
                                                              pass.Part(i).totals.weight_sum);
                    if (pass.Count() > 1) window_parts.push_back(part);
                    const float weight = objective_->At(i).weight;
                    const float weighted = weight == 1.0f ? part : weight * part;
                    window_loss = i == 0 ? weighted : window_loss + weighted;
                }
                const float window_acc = report_windows.front().Accuracy(metrics.Correct(), metrics.Total(), current_acc);
                const bool regression = metrics.Regression();
                UpdateMetrics([window_loss, window_acc, regression, &window_parts](TrainingMetrics& m) {
                    m.report_loss = window_loss;
                    m.report_loss_parts = std::move(window_parts);
                    if (!regression) m.report_accuracy = window_acc;
                });
            }
            // Before the optimizer step: a non-finite loss is not stepped
            check_finite();
        }
        // Token tagging's accuracy is counted on the host after every batch
        if (metrics.Tagging()) current_acc = metrics.Accuracy();
        metrics_ms +=
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - metrics_start).count();
        TrainingTraceCollector::Instance().RecordStageTiming(TrainingTraceStage::Metrics, metrics_ms);

        // Stay on the device once a window has seen device-only labels.
        const bool reuse_count = loss_weight.known_on_host && !gradient_accumulation_device_weight_initialized_;
        AccumulateGradientsAndMaybeStep(epoch, batch_num, total, current_loss, current_acc, loss_weight.host,
                                        reuse_count ? nullptr : loss_weight.device,
                                        step.last || RoundBudgetReached(), should_report,
                                        pair_step ? &pair_step->gradients : nullptr);

        UpdateMetrics([&](TrainingMetrics& m) {
            m.current_batch = batch_num;
            m.samples_trained += static_cast<int64_t>(step.size);
            publish(m);
        });

        // Periodic progress log: batch 1, then every log interval
        if (ShouldLogTrainingBatch(config_, batch_num)) {
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - epoch_start_time)
                                        .count();
            const float elapsed_s = elapsed_ms / 1000.0f;
            const float rate = elapsed_ms > 0 ? (batch_num * 1000.0f / static_cast<float>(elapsed_ms)) : 0.0f;
            if (metrics.Sequences()) {
                const auto snapshot = GetLiveMetrics();
                // Entity F1 is a token-tagging metric; a language model has no entities.
                std::string entity_f1 =
                    metrics.Tagging() ? fmt::format(" entity_f1={:.2f}%", metrics.EntityF1() * 100.0f) : std::string();
                // Positive means the chosen response gained ground relative to the reference.
                if (pair_step) {
                    entity_f1 += fmt::format(" margin={:.4f} reward_acc={:.2f}%", logged_pair.mean_margin,
                                             logged_pair.reward_accuracy * 100.0f);
                }
                spdlog::info("Epoch {} [{}/{}] seq_loss={:.4f} token_acc={:.2f}%{} ({:.1f}s, {:.1f} batches/s) lr={:.3g}{}",
                             epoch, batch_num, total_batches, current_loss, current_acc * 100.0f, entity_f1,
                             elapsed_s, rate,
                             snapshot.learning_rate > 0.0 ? snapshot.learning_rate
                                                          : static_cast<double>(config_.learning_rate),
                             config_.grad_clip_norm > 0.0f ? fmt::format(" grad_norm={:.3g}", snapshot.grad_norm)
                                                           : std::string());
            } else if (metrics.TimeToEvent()) {
                spdlog::info("Epoch {} [{}/{}] loss={:.4f} C-index pending until epoch end ({:.1f}s, {:.1f} batches/s)",
                             epoch, batch_num, total_batches, current_loss, elapsed_s, rate);
            } else if (metrics.Regression()) {
                spdlog::info("Epoch {} [{}/{}] loss={:.4f} mae={:.4f} rmse={:.4f} ({:.1f}s, {:.1f} batches/s)", epoch,
                             batch_num, total_batches, current_loss, metrics.Mae(), metrics.Rmse(), elapsed_s, rate);
            } else if (!IsAccuracy(current_acc)) {
                // A measure is the epoch's; there is no accuracy.
                spdlog::info("Epoch {} [{}/{}] loss={:.4f} ({:.1f}s, {:.1f} batches/s)", epoch, batch_num, total_batches,
                             current_loss, elapsed_s, rate);
            } else {
                spdlog::info("Epoch {} [{}/{}] loss={:.4f} acc={:.2f}% ({:.1f}s, {:.1f} batches/s)", epoch, batch_num,
                             total_batches, current_loss, current_acc * 100.0f, elapsed_s, rate);
            }
        }

        NotifyPluginBatch(false, epoch, batch_num, total, own_loss.value_or(current_loss), current_acc);
        if (batch_cb) {
            CrashRunRecorder::Instance().MarkStage(TrainingTraceStage::BatchCallback, epoch, batch_num, total,
                                                   current_loss, current_acc);
            TraceBatchStage(should_report, TrainingTraceStage::BatchCallback, epoch, batch_num, total, current_loss,
                            current_acc);
            // The epoch's running loss with its running accuracy
            const auto callback_start = std::chrono::steady_clock::now();
            batch_cb(epoch, batch_num, total, current_loss, current_acc);
            TrainingTraceCollector::Instance().RecordStageTiming(
                TrainingTraceStage::BatchCallback,
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - callback_start).count());
        }

        // Mid-epoch resume checkpoint: every N optimizer steps (TOFIX118
        // P4e-2) or once the clock's interval has passed, only on a completed
        // step (no accumulated gradients pending), not on the epoch's last
        // batch (the epoch-end checkpoint covers it).
        if (resume_enabled_ && gradient_accumulated_batches_ == 0 && !step.last && !ShouldStop()) {
            const int steps = OptimizerSteps();
            const bool by_steps = resume_every_steps_ > 0 && steps > 0 && steps % resume_every_steps_ == 0;
            const bool by_clock = resume_every_time_.count() > 0 &&
                                  std::chrono::steady_clock::now() - last_resume_save_ >= resume_every_time_;
            if ((by_steps || by_clock) && steps != last_mid_epoch_checkpoint_step_) {
                last_mid_epoch_checkpoint_step_ = steps;
                SaveResumeCheckpoint(epoch - 1, progress_now(), !by_steps);
            }
        }

        // Generation previews every N optimizer steps (TOFIX159), on a
        // completed step; the epoch's last batch is covered by the epoch end.
        if (generation_preview_ && gradient_accumulated_batches_ == 0 && !step.last && !ShouldStop()) {
            const long long steps = OptimizerSteps();
            if (steps != last_generation_preview_step_ &&
                ShouldRunPreviewAfterStep(config_.generation_preview, steps)) {
                last_generation_preview_step_ = steps;
                GenerationPreviewPoint point;
                point.kind = "step";
                point.epoch = epoch - 1;
                point.total_epochs = run_plan_.epochs;
                point.step = steps;
                RunGenerationPreview(point);
            }
        }
    }
    if (batch_num > 0 && !last_batch_reported) {
        read_epoch_sums();
        check_finite();
    }
    // The epoch's own measure, read once (run_measure.h). A time-to-event
    // epoch's C-index (TOFIX269 269.1): its rows checked as they were batched
    // (a bad time or event, a log risk that is not finite fails the run).
    // Whether the Train part holds an event was checked before the first
    // batch: the rows after a resume may hold none.
    std::optional<RunMeasureValue> train_measure;
    if (batch_num > 0)
        train_measure = ReadPassMeasure(pass, config_, batches.Batcher(), "TrainingExecutor::ReadTrainMeasure",
                                        "the training rows");
    // A window still open when a stop came is dropped (CloseGradientWindow):
    // the epoch is then not whole. A round's budget steps it instead.
    const bool window_dropped = !CloseGradientWindow(epoch, batch_num, total, current_loss, current_acc);
    // The epoch trained to its end (its sums read above or on its last
    // batch): what a stop that comes before its validation ends keeps (Train).
    if (!stopped && !window_dropped && batch_num > 0) trained_epoch_ = progress_read();

    const double pass_ms = 1000.0 * (TrainedSeconds() - trained_at_start);
    const float wait_share =
        pass_samples > 0 && pass_ms > 0.0 ? static_cast<float>(std::min(1.0, wait_total_ms / pass_ms)) : -1.0f;
    UpdateMetrics([&](TrainingMetrics& m) {
        publish(m);
        m.data_wait_share = wait_share;
        m.last_batch_made = made;
        if (train_measure) m.train_measure = std::move(*train_measure);
    });
    if (batch_num > 0) {
        spdlog::info("Loader timing epoch {}: batches={}, samples={}, avg_fetch={:.2f} ms, max_fetch={:.2f} ms, "
                     "waited={:.0f}% of the pass", epoch, batch_num, sample_count,
                     fetch_total_ms / static_cast<double>(batch_num), fetch_max_ms, 100.0f * std::max(0.0f, wait_share));
    }
    CrashRunRecorder::Instance().MarkStage(TrainingTraceStage::EpochComplete, epoch, batch_num, total, current_loss,
                                           current_acc);
    TrainingTraceCollector::Instance().RecordStage(TrainingTraceStage::EpochComplete, epoch, batch_num, total,
                                                   current_loss, current_acc);
    return pass_samples;
}

ObjectiveEvaluationMetrics TrainingExecutor::Evaluate(TrainingPassBatches& batches, int validation_epoch) {
    // The pass's loss and metrics summed on the device, read once at its end
    // (TOFIX242 2.2a); one pass for every kind of data (2.2c).
    if (!objective_) throw std::runtime_error("TrainingExecutor: the loss is not built");
    SetAngularMargins(std::nullopt);  // the whole margin, so every epoch's validation asks the same
    ObjectivePass pass(*objective_, batchers_.sequence_labels, batches.Sequences());
    PassMetrics& metrics = pass.First();
    PreferenceMarginAccumulator pair_margins;
    ObjectiveEvaluationMetrics evaluation;
    double fetch_total_ms = 0.0;
    double fetch_max_ms = 0.0;

    batches.Reset();
    std::unique_ptr<backward_history::Validation> trace;
    if (validation_epoch>0 && validation_epoch<=backward_history::kEpochs &&
        studio_live_ && studio_live_->record_history && !preference_reference_ && !batches.Sequences() &&
        !studio_graph_.empty() && (!layer_snapshot_schedule_ || layer_snapshot_schedule_->save) &&
        objective_->Count()<=16) {
        trace = std::make_unique<backward_history::Validation>();
        trace->run=snapshot_run_record_.run_id;
        trace->epoch=validation_epoch;
    }
    batches.TracePrefix(trace ? backward_history::kValidationRows : 0);
    TrainingStepInput step;
    while (!batches.Complete()) {
        if (ShouldStop()) break;
        const auto fetch_start = std::chrono::steady_clock::now();
        if (!batches.Next(step)) break;
        const double fetch_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fetch_start).count();
        ++evaluation.batches;
        fetch_total_ms += fetch_ms;
        fetch_max_ms = std::max(fetch_max_ms, fetch_ms);

        // Forward pass only (no backprop): the step Run Test takes too
        // (TOFIX242 2.3e). Its error named once with the batch (TOFIX251
        // 251.13), after the epoch whose model it evaluates.
        try {
            if (preference_reference_) {
                // A pair batch's loss is the DPO loss over its pairs (no
                // gradients); its token metrics read the chosen window.
                PreferenceStepResult pairs = RunPreferenceBatch(*model_, *preference_reference_, *step.batch,
                                                                preference_beta_, static_cast<int>(step.ignore_index),
                                                                false);
                metrics.AddLoss(pairs.loss, LossAggregationWeightValue{static_cast<float>(pairs.pairs), nullptr});
                metrics.Add(step, pairs.chosen_logits, true);
                pair_margins.Add(pairs.margins);
                last_predictions_ = std::move(pairs.chosen_logits);
            } else {
                if (trace && trace->processed<backward_history::kValidationRows &&
                    (!step.batch || step.batch->HasSparseFeatures() || !step.Rows() || step.size>4096 ||
                     step.batch->row_ids.size()!=step.size)) trace.reset();
                if (trace && trace->processed<backward_history::kValidationRows) {
                    backward_history::Pass observed;
                    observed.rows=step.batch->row_ids;
                    std::optional<backward_history::LossCapture> tap;
                    tap.emplace(*objective_,observed);
                    auto heads=EvaluateHeads(*model_,config_,batches,step,pass);
                    tap.reset();
                    trace->Append(*objective_,step,heads,observed);
                    last_predictions_=std::move(heads.front());
                } else {
                    last_predictions_=EvaluateStep(*model_,config_,batches,step,pass);
                }
                if (trace) {
                    trace->processed+=step.size;
                    ++trace->batches;
                }
            }
        } catch (...) {
            RethrowNamingBatch("Batch " + std::to_string(evaluation.batches) + " of the evaluation after epoch " +
                                   std::to_string(GetLiveMetrics().current_epoch),
                               *step.batch);
        }
    }
    if (evaluation.batches == 0) return evaluation;

    pass.Read("TrainingExecutor::ReadValidationLoss", "TrainingExecutor::ReadValidationAccuracy");
    if (const std::string non_finite = pass.NonFiniteWords("the evaluation loss"); !non_finite.empty()) {
        // Early stopping and the best model cannot use a NaN or infinite loss (TOFIX223 0.6).
        throw std::runtime_error(non_finite + " (NaN / infinite values in the evaluation data, or a diverged model)");
    }
    // The total: early stopping and the best checkpoint follow it (design section 17).
    evaluation.loss = pass.Total();
    if (trace && !ShouldStop() && batches.Complete()) trace->Finish(*objective_,pass);
    if (pass.Count() > 1)
        for (size_t i = 0; i < pass.Count(); ++i) evaluation.losses.push_back(pass.Loss(i));
    evaluation.accuracy = metrics.Accuracy();
    evaluation.mae = metrics.Mae();
    evaluation.rmse = metrics.Rmse();
    evaluation.entity_f1 = metrics.EntityF1();
    evaluation.token_count = metrics.tags.total_tokens;
    if (preference_reference_) evaluation.margins = pair_margins.Read("TrainingExecutor::ReadValidationMargins");
    // A pass that was cut short is left out by who asked for it, and a mean
    // recall compares every row with every other.
    if (!ShouldStop())
        evaluation.measure = ReadPassMeasure(pass, config_, batches.Batcher(), "TrainingExecutor::ReadValidationMeasure",
                                             "the evaluated rows");
    spdlog::info("Loader timing evaluation: batches={}, avg_fetch={:.2f} ms, max_fetch={:.2f} ms", evaluation.batches,
                 fetch_total_ms / static_cast<double>(evaluation.batches), fetch_max_ms);
    return evaluation;
}

bool TrainingExecutor::NoValidation() {
    // An empty validation part (a ratio split that rounds to zero) is no
    // validation: reporting its loss as 0 would make epoch 1 the "best"
    // checkpoint and restore it at the end.
    if (!empty_validation_reported_) {
        empty_validation_reported_ = true;
        spdlog::warn("TrainingExecutor: the validation partition is empty; this run has no validation "
                     "metrics (check the Data Split ratios against the number of rows or documents)");
        TrainingTraceCollector::Instance().RecordRuntimeWarning("TrainingExecutor.Validation",
                                                                "validation partition is empty");
    }
    return false;
}

bool TrainingExecutor::RunValidation(TrainingPassBatches& batches) {
    const auto evaluation = [&] {
        const PassMark validating(
            [this](TrainingRunPass pass) { UpdateMetrics([pass](TrainingMetrics& m) { m.pass = pass; }); },
            TrainingRunPass::Validation);
        return Evaluate(batches,GetLiveMetrics().current_epoch);
    }();
    if (ShouldStop()) return false;  // cut short: the run ends with the epoch before
    const bool sequences = batches.Sequences();
    if (evaluation.batches == 0 || (sequences && evaluation.token_count == 0)) return NoValidation();
    UpdateMetrics([&evaluation, sequences](TrainingMetrics& m) {
        m.val_loss = evaluation.loss;
        m.val_loss_parts = evaluation.losses;
        m.val_accuracy = evaluation.accuracy;
        m.has_validation_metrics = true;
        if (sequences) {
            m.val_token_accuracy = evaluation.accuracy;
            m.val_entity_f1 = evaluation.entity_f1;
            m.val_token_count = evaluation.token_count;
            m.val_margin = static_cast<float>(evaluation.margins.MeanMargin());
            m.val_reward_accuracy = static_cast<float>(evaluation.margins.RewardAccuracy());
        } else {
            m.val_mae = evaluation.mae;
            m.val_rmse = evaluation.rmse;
        }
        if (evaluation.measure) m.val_measure = *evaluation.measure;
    });
    return true;
}

void TrainingExecutor::LogFirstBatchSample(const Batch& batch, const Tensor& predictions) {
    const ScopedArrayFireHostSyncAttribution debug_sync_attribution(
        ArrayFireHostSyncCategory::DebugSampleDump,
        "TrainingExecutor::FirstArrowBatchDebugSampleDump");
    // A source with named parts leaves data and labels empty (TOFIX251
    // 251.13): one line per part, with its rows' lengths when it is padded.
    if (batch.HasFields()) {
        for (const BatchField& field : batch.fields) {
            std::string lengths;
            if (field.HasLengths() && TensorHasValues(field.lengths)) {
                const int32_t* rows = field.lengths.ReadData<int32_t>();
                const auto [shortest, longest] = std::minmax_element(rows, rows + field.lengths.NumElements());
                lengths = fmt::format(", lengths {}-{}", *shortest, *longest);
            }
            spdlog::debug("First batch: part {} {}{}", field.name, TensorText(field.values), lengths);
        }
        spdlog::debug("First batch: Predictions shape: {}", TensorShapeText(predictions.Shape()));
        return;
    }
    if (batch.HasSparseFeatures()) {
        const auto& sparse = *batch.sparse_features;
        const double cells = static_cast<double>(sparse.rows) *
                             static_cast<double>(sparse.columns);
        const double density = cells > 0.0
            ? static_cast<double>(sparse.values.size()) / cells
            : 0.0;
        spdlog::debug(
            "First batch: Sparse CSR input rows={}, features={}, "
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
            spdlog::debug(
                "First batch: Input data range: [{:.4f}, {:.4f}]",
                min_input,
                max_input);
        }
    }

    // Debug labels
    const auto& label_shape = batch.labels.Shape();
    std::string shape_str;
    for (auto d : label_shape) shape_str += std::to_string(d) + " ";
    spdlog::debug("First batch: Label shape: [{}], output_size={}", shape_str, config_.output_size);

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
        spdlog::debug("First batch: First label values: {}", label_str);
    } else if (config_.target.origin != TargetOrigin::Input) {
        spdlog::error("First batch: the labels tensor is empty or invalid");
    }

    // Debug predictions
    const auto& pred_shape = predictions.Shape();
    std::string pred_shape_str;
    for (auto d : pred_shape) pred_shape_str += std::to_string(d) + " ";
    spdlog::debug("First batch: Predictions shape: [{}]", pred_shape_str);
}

} // namespace cyxwiz
