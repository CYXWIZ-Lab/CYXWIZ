#include "training_progress_estimate.h"
#include <chrono>
#include <condition_variable>
#include "training_manager.h"
#include "preference_step.h"
#include "resume_run_presentation.h"
#include "training_recipe.h"
#include "studio_live_debug.h"
#include "debug_run_paths.h"
#include "studio_replay_scope.h"
#include "studio_restart.h"
#include "arrow_dataset.h"
#include "text_token_metadata.h"
#include "parquet_backed_dataset.h"
#include "data_budget.h"
#include <map>
#include "materialization_cache.h"
#include "replay_digest.h"
#include "sparse_feature_dataset.h"
#include <arrow/api.h>
#include "execution_device_context.h"
#include "checkpoint_payload_io.h"
#include <nlohmann/json.hpp>
#include <cstring>
#include <fstream>
#include "../plugin/registries/plugin_training_hook_manager.h"
#include "noise_removal.h"
#include "normalize_from_training.h"
#include "table_feature_order.h"
#include "sequence_arrow_batcher.h"
#include "classification_decision.h"
#include "model_builder.h"

#include <cstdint>
#include <ctime>
#include "crash_run_recorder.h"
#include "training_report_window.h"
#include "training_trace_collector.h"
#include "training_activity.h"
#include "training_run_comparison.h"
#include "worker_defaults.h"
#include "validated_epochs.h"
#include "../gui/panels/training_plot_panel.h"
#include <spdlog/spdlog.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <optional>
#include <chrono>
#include <filesystem>

namespace cyxwiz {

namespace {

// The Dashboard's losses of a graph with several (TOFIX251 251.15): each
// one's label, weight and what it averages over; none with one loss.
std::vector<TrainingPlotPanel::RunLoss> DashboardLosses(const TrainingConfiguration& config) {
    std::vector<TrainingPlotPanel::RunLoss> out;
    const std::vector<CompiledLoss> losses = RunLosses(config);
    if (losses.size() < 2) return out;
    for (const CompiledLoss& loss : losses) {
        TrainingPlotPanel::RunLoss shown;
        shown.label = loss.label;
        shown.weight = loss.weight;
        // A padded target is read by each row's length (the loss refuses it
        // otherwise): the audio's frames, or a text part's tokens.
        if (loss.target_padded)
            shown.scope = loss.target_part == "audio"      ? training_dashboard::LossScope::RealFrames
                          : loss.target_part == kCleanPart ? training_dashboard::LossScope::OwnSamples
                                                           : training_dashboard::LossScope::RealTokens;
        out.push_back(std::move(shown));
    }
    return out;
}
std::optional<ProcessDeviceSelection> CurrentThreadModelDevice() {
    if (const auto* device = Device::GetCurrentDevice()) {
        return ProcessDeviceSelection{device->GetType(), device->GetDeviceId()};
    }
    return std::nullopt;
}


std::string BuildTrainingTaskTerminalMessage(
    const TrainingMetrics& metrics) {
    std::string message;
    if (metrics.terminal_status == "early_stopped") {
        message = "Early stopped";
    } else if (metrics.terminal_status == "cancelled") {
        message = "Cancelled";
    } else if (metrics.terminal_status == "failed") {
        message = "Failed";
    } else {
        message = "Completed";
    }

    message += " after " + std::to_string(metrics.last_executed_epoch) +
        "/" + std::to_string(metrics.total_epochs) + " executed epochs";
    if (const std::string limit = RunLimitWords(metrics.terminal_reason); !limit.empty()) {
        message += ": " + limit;
    } else if (!metrics.terminal_reason.empty()) {
        message += ": " + metrics.terminal_reason;
    }
    if (metrics.restored_checkpoint_epoch > 0) {
        message += "; active model restored from checkpoint epoch " +
            std::to_string(metrics.restored_checkpoint_epoch);
        if (metrics.restored_checkpoint_step > 0) {
            message += " step " +
                std::to_string(metrics.restored_checkpoint_step);
        }
    } else if (!metrics.active_model_provenance.empty()) {
        message += "; active model provenance=" +
            metrics.active_model_provenance;
    }
    return message;
}

} // namespace

// The task worker may start after another run has replaced cached_metrics_.
// Keep the terminal outcome per run. GUI readers use the latest callback
// counters even between the worker's sampled progress and trace reports.
struct TrainingManager::ProgressTask final : AsyncTask {
    explicit ProgressTask(const std::string& name) : AsyncTask(name) {}

    std::condition_variable ready;
    bool done = false;
    std::string status;
    std::string message;
    std::optional<double> remaining;
    const std::chrono::steady_clock::time_point launched = std::chrono::steady_clock::now();

    static TrainingTaskProgress ReadLocked(const TrainingMetrics& run) {
        return {run.current_epoch, run.total_epochs, run.current_batch,
                run.total_batches, run.train_loss, run.waiting_for_gpu};
    }

    static float Fraction(const TrainingTaskProgress& p) {
        return static_cast<float>(TrainingFractionComplete(
            p.current_epoch, p.current_batch, p.total_batches, p.total_epochs));
    }

    TaskInfo GetInfo() const override {
        auto info = AsyncTask::GetInfo();
        if (info.state != TaskState::Running && info.state != TaskState::Pending) return info;
        auto& mgr = TrainingManager::Instance();
        TrainingTaskProgress current;
        std::optional<double> eta;
        {
            std::lock_guard<std::mutex> lock(mgr.metrics_mutex_);
            if (done || mgr.GetCurrentTaskId() != GetId()) return info;
            current = ReadLocked(mgr.cached_metrics_);
            eta = remaining;
        }
        // The tracker may be queued behind another worker while the
        // independent training thread is already executing batches.
        info.state = TaskState::Running;
        info.start_time = launched;
        info.progress = std::max(info.progress, Fraction(current));
        info.status_message = current.Message(eta);
        return info;
    }

    void Execute() override {
        auto& mgr = TrainingManager::Instance();
        TrainingEtaEstimator eta;
        std::string last_report;
        float last_progress = -1.0f;
        std::unique_lock<std::mutex> lock(mgr.metrics_mutex_);
        while (!done) {
            const auto current = ReadLocked(mgr.cached_metrics_);
            lock.unlock();
            const double now = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - launched).count();
            eta.Observe(now, current.current_epoch, current.current_batch,
                        current.total_batches, current.total_epochs);
            const auto estimate = eta.RemainingSeconds();
            const float progress = Fraction(current);
            auto report = current.Message(estimate);
            // Pauses, GPU waits and long batches need no duplicate trace writes.
            if (progress != last_progress || report != last_report) {
                ReportProgress(progress, report);
                last_progress = progress;
                last_report = std::move(report);
            }
            lock.lock();
            remaining = estimate;
            ready.wait_for(lock, std::chrono::milliseconds(100), [&] { return done; });
        }
        lock.unlock();
        if (status == "early_stopped") MarkCompleted(message, "early_stopped");
        else if (status == "cancelled") MarkCancelled(message);
        else if (status == "failed") MarkFailed(message);
        else MarkCompleted(message, "completed");
    }
};

std::optional<TrainedRun> TrainedRunOf(const ActiveModelInfo& info) {
    // A run that read no class label has no policy; its role transform says that
    // the checkpoint keeps a run.
    const bool kept = info.origin == ActiveModelOrigin::TrainedInSession ||
                      (info.origin == ActiveModelOrigin::LoadedCheckpoint && (info.label_policy || info.trained_role_transform));
    if (!kept || !info.evaluation_config) return std::nullopt;
    return TrainedRun{*info.evaluation_config, info.label_policy};
}

TrainingManager& TrainingManager::Instance() {
    static TrainingManager instance;
    return instance;
}

TrainingManager::~TrainingManager() {
    StopTraining();
    if (training_thread_ && training_thread_->joinable()) {
        training_thread_->join();
    }
}

TrainingMetrics TrainingManager::GetCurrentMetrics() const {
    TrainingMetrics metrics;
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        metrics = cached_metrics_;
    }
    // While a run trains, the series the executor keeps (TOFIX242 2.2d): this
    // record had none of them until the run ended.
    if (is_training_.load()) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_executor_) {
            metrics.health.epochs = current_executor_->HealthEpochsSince(0);
            metrics.range_points = current_executor_->RangePointsSince(0);
            metrics.learning_rate_history = current_executor_->LearningRatesSince(0);
        }
    }
    return metrics;
}

TrainingRunLive TrainingManager::GetLiveMetrics() const {
    TrainingRunLive live;
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        live = static_cast<const TrainingRunLive&>(cached_metrics_);
    }
    // While a run trains, what only the executor knows between its callbacks:
    // the pass it is in, the rows it has trained and the latest Dashboard
    // point. The canvas shows them; this record had none until the run ended.
    if (is_training_.load()) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_executor_) {
            const TrainingRunLive run = current_executor_->GetLiveMetrics();
            live.pass = run.pass;
            live.samples_trained = run.samples_trained;
            live.report_loss = run.report_loss;
            live.report_accuracy = run.report_accuracy;
            live.train_mae = run.train_mae;
        }
    }
    return live;
}

std::vector<EpochHealth> TrainingManager::HealthEpochsSince(size_t from) const {
    if (!is_training_.load()) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    return current_executor_ ? current_executor_->HealthEpochsSince(from) : std::vector<EpochHealth>{};
}

std::vector<LearningRateRangePoint> TrainingManager::RangePointsSince(size_t from) const {
    if (!is_training_.load()) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    return current_executor_ ? current_executor_->RangePointsSince(from) : std::vector<LearningRateRangePoint>{};
}

std::string TrainingManager::WaitingForGpu() const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return cached_metrics_.waiting_for_gpu;
}

struct TrainingManager::ReplayRecipe {
    std::string run;
    TrainingRecipe recipe;
    TrainingConfiguration config;
    RunIdentity identity;
    ProcessDeviceSelection device;
    std::string original_files;
};

bool TrainingManager::StartTrainingCommon(
    const TrainingRecipe& recipe,
    TrainingConfiguration config,
    int epochs,
    int batch_size,
    std::weak_ptr<TrainingPlotPanel> plot_panel,
    std::function<void(bool)> node_editor_callback)
{
    // Caller has already verified !is_training_.load() and acquired
    // mutex_.
    TrainingActivity activity;
    if (!activity) {
        spdlog::warn("TrainingManager: an RL run, replay or memory estimate is active");
        return false;
    }
    const std::string& task_name = recipe.task_name;
    const std::string& start_msg = recipe.start_message;
    replay_recipe_.reset();
    stop_requested_.store(false);
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        cached_metrics_ = StartMetrics(config);
        cached_metrics_.total_epochs = epochs;
        cached_metrics_.is_training = true;
    }
    // The snapshots asked for this start go with it to the training thread,
    // which enables them on the run it makes.
    std::optional<TrainingExecutor::LayerSnapshotSchedule> layer_snapshots;
    std::optional<RunCheckpointPlan> run_checkpoints;
    {
        std::lock_guard<std::mutex> lock(next_layer_snapshots_mutex_);
        layer_snapshots = std::move(next_layer_snapshots_);
        next_layer_snapshots_.reset();
        run_checkpoints = std::move(next_run_checkpoints_);
        next_run_checkpoints_.reset();
    }
    stop_with_checkpoint_requested_.store(false);
    run_keeps_checkpoints_.store(run_checkpoints && run_checkpoints->keep > 0);
    // The compiled configuration says the run's kind; making the run only
    // finishes data-dependent fields (input size, workers, feature shape).
    const bool sequence_mode = config.sequence_batch.enabled;
    const bool regression_mode = UsesRegressionMetrics(config);

    if (node_editor_callback) {
        node_editor_callback(true);
    }

    if (auto panel = plot_panel.lock()) {
        panel->Clear();
        // The run's own measure (run_measure.h): no accuracy from the start
        // when the run counts none; the measure's cards and curves arrive with the
        // first epoch.
        const std::shared_ptr<const RunMeasure> measure = RunMeasureOf(config);
        panel->ShowAccuracyPlot(HasAccuracy(config));
        panel->ShowCustomMetrics(sequence_mode || regression_mode || measure);
        if (measure) {
            training_dashboard::RunFacts::Measure facts;
            facts.what = measure;
            panel->SetMeasureFacts(std::move(facts));
        }
        panel->SetTrainingState(true, 0, epochs, 0.0f, 0.0f);
        panel->SetVisible(true);
    }

    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto run_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    auto& trace = TrainingTraceCollector::Instance();
    if (!trace.IsRunning()) {
        trace_started_ns_ = trace.StartRun("train-" + std::to_string(run_ms));
    } else {
        trace_started_ns_ = trace.RunStartedNs();
        trace.RecordRuntimeEvent("TrainingSetup", "Training manager attached to existing preparation trace");
    }
    TrainingTraceEvent setup;
    setup.task_name = task_name;
    setup.task_stage = setup.stage = "TrainingSetup";
    setup.metric_scope = "task";
    setup.training_task = true;
    setup.status = "running";
    setup.message = start_msg;
    trace.RecordTaskEvent(std::move(setup), trace_started_ns_);

    // Tasks-panel progress tracker. Poll loop reads TrainingManager
    // state — the actual training work lives in TrainingThreadFunc.
    spdlog::info("TrainingManager: submitting task '{}'", task_name);
    auto tracker = std::make_shared<ProgressTask>(task_name);
    tracker->AttachTrainingTrace(trace_started_ns_);
    // Pending tasks are skipped on cancellation, but the training thread runs
    // independently. Forward cancellation even if no worker has polled yet.
    tracker->SetCancellationCallback([this, id = tracker->GetId()] {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_task_id_.load() != id || stop_requested_.exchange(true)) return;
        if (current_executor_) current_executor_->Stop();
    });
    current_task_id_.store(tracker->GetId());
    is_training_.store(true);
    AsyncTaskManager::Instance().Submit(tracker);
    spdlog::info("TrainingManager: task '{}' submitted with id {}",
                 task_name, current_task_id_.load());

    if (on_training_start_) {
        on_training_start_(start_msg);
    }

    // Join any still-running prior training thread before replacing
    // it. Done here (inside the mutex) so two concurrent starts can't
    // race over training_thread_.
    if (training_thread_ && training_thread_->joinable()) {
        spdlog::info("TrainingManager: joining previous training thread before starting '{}'",
                     task_name);
        training_thread_->join();
    }

    spdlog::info("TrainingManager: creating training thread for '{}'", task_name);
    training_thread_ = std::make_unique<std::thread>(
        [this, activity = std::move(activity), tracker, recipe, config = std::move(config),
         snapshots = std::move(layer_snapshots), checkpoints = std::move(run_checkpoints),
         epochs, batch_size, plot_panel, callback = std::move(node_editor_callback)]() mutable {
            TrainingThreadFunc(std::move(tracker), std::move(recipe), std::move(config),
                               std::move(snapshots), std::move(checkpoints), epochs, batch_size,
                               plot_panel, std::move(callback));
        });

    spdlog::info("TrainingManager: Started {} ({} epochs, batch_size={})",
                 task_name, epochs, batch_size);
    return true;
}

bool TrainingManager::StartTrainingRecipe(
    const TrainingRecipe& recipe,
    TrainingConfiguration config,
    int epochs,
    int batch_size,
    std::weak_ptr<TrainingPlotPanel> plot_panel,
    std::function<void(bool)> node_editor_callback)
{
    if (!recipe) {
        spdlog::error("TrainingManager: Cannot start training - {}", recipe.error);
        return false;
    }
    if (is_training_.load()) {
        spdlog::warn("TrainingManager: Cannot start training - already training");
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (IsTrainingActive()) return false;

    // The recipe is made on the training thread (TOFIX242 2.3d): building the
    // batchers of a large Parquet, audio or resolved set no longer blocks the
    // caller (the UI thread).
    return StartTrainingCommon(recipe, std::move(config), epochs, batch_size, plot_panel,
                               std::move(node_editor_callback));
}

std::shared_ptr<IExecutableModel> TrainingManager::GetActiveModel() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_trained_model_;
}

std::shared_ptr<SequentialModel> TrainingManager::GetActiveSequentialModel() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!last_trained_model_ || !last_trained_model_->AsSequentialModel()) return nullptr;
    return std::shared_ptr<SequentialModel>(last_trained_model_, last_trained_model_->AsSequentialModel());
}

ActiveModelSnapshot TrainingManager::GetActiveModelSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {last_trained_model_, active_model_info_, last_optimizer_, last_metrics_};
}

ActiveModelInfo TrainingManager::GetActiveModelInfo() const {
    return *GetActiveModelSnapshot().info;
}

bool TrainingManager::HasTrainedModel() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_trained_model_ != nullptr;
}

CheckpointModel BuildModelFromCheckpoint(const TrainingConfiguration& config,
                                         std::shared_ptr<ArrowDataset> dataset,
                                         const std::string& checkpoint_path,
                                         const std::function<bool()>& cancel_requested) {
    CheckpointModel result;

    // Build the model on the selected device, as training does; this runs
    // on a task worker, which otherwise starts on ArrayFire's default
    // backend (oneAPI on an Intel-only machine, not the selected route).
    if (const auto selected = Device::GetProcessDevice()) {
        const auto activation =
            Device(selected->type, selected->device_id).ActivateExact(false);
        if (!activation.success) {
            result.error_message = fmt::format(
                "Cannot load checkpoint on selected device (type={}, id={}): {}. "
                "Select an available device and retry; no fallback was attempted.",
                static_cast<int>(selected->type), selected->device_id, activation.message);
            spdlog::error("TrainingManager: {}", result.error_message);
            return result;
        }
    }

    const auto was_cancelled = [&cancel_requested]() {
        return cancel_requested && cancel_requested();
    };
    if (was_cancelled()) {
        result.error_message = "Checkpoint loading was cancelled.";
        return result;
    }
    if (!config.is_valid) {
        result.error_message =
            "The active graph must compile before loading a checkpoint.";
        return result;
    }
    // One reader (TOFIX242 2.6c): a checkpoint folder of either format, or a
    // training-run folder (its best).
    const auto checkpoint = OpenChosenCheckpoint(checkpoint_path, result.error_message);
    if (!checkpoint) return result;

    // Generic for any causal-LM sequence graph: compiling a graph does not
    // produce the frozen token vocabulary. A checkpoint keeps the tokenizer
    // it was trained with (TOFIX159): use it. An older checkpoint rebuilds it
    // as training did, from the sequence batcher of the prepared dataset
    // (token-window metadata), so Run Test can verify that test data uses the
    // model's vocabulary.
    result.prepared = config;
    const CheckpointTokenizer& stored = checkpoint->Tokenizer();
    if (!stored.empty() && config.sequence_batch.enabled) {
        ApplyCheckpointTokenizer(stored, result.prepared);
        result.tokenizer_from_checkpoint = true;
    }
    if (!PrepareSequenceEvaluationVocabulary(result.prepared, dataset, result.error_message)) {
        return result;
    }

    // The recordings must become the features the weights were trained on; the
    // checkpoint's own record is what a later Run Test compares with.
    const auto& preparation = checkpoint->Preparation();
    if (const std::string refusal = CheckpointAudioRefusal(preparation.audio, config); !refusal.empty()) {
        result.error_message = "This checkpoint cannot be used with this graph: " + refusal + ".";
        return result;
    }
    if (preparation.audio) {
        result.prepared.audio_preprocessing.spec = preparation.audio->spec;
        // A whole-clip set's length is its longest recording, this set's.
        if (preparation.audio->clip != "whole")
            result.prepared.audio_preprocessing.clip_samples = preparation.audio->clip_samples;
    }
    // What the run fitted on its Train rows: Run Test scales by the model's.
    try {
        CheckedTableFeatureOrder(preparation.fitted_steps);
    } catch (const std::invalid_argument& e) {
        result.error_message = e.what();
        return result;
    }
    result.prepared.fitted_steps = preparation.fitted_steps;
    // Normalize's values measured on the Train part (TOFIX253 Part B), one of
    // those steps: Run Test uses them, never values measured again.
    if (const FittedStep* step = FindFittedStep(preparation.fitted_steps, kNormalizeTrainingStatistics)) {
        std::string error;
        if (!RestoreNormalization(*step, result.prepared.preprocessing, &error)) {
            result.error_message = "The checkpoint's Normalize values cannot be read: " + error;
            return result;
        }
    }

    // The graph's own model: a layer stack, or a graph with branches
    // (TOFIX157; its layers alone were tested as a stack before).
    auto built = BuildExecutableFromConfig(result.prepared, preparation.label_policy.get());
    if (!built.ok() || !built.model) {
        result.error_message = built.error_message.empty()
            ? "The active graph could not build a model for this checkpoint."
            : built.error_message;
        return result;
    }

    if (was_cancelled()) {
        result.error_message = "Checkpoint loading was cancelled.";
        return result;
    }

    if (!checkpoint->LoadModel(*built.model, result.error_message)) return result;
    if (result.prepared.loss_type == gui::NodeType::PreferencePairLoss)
        PreferenceReferenceIdentity::FromPlan(checkpoint->Runtime().plan).AttachForTesting(result.prepared);
    const CheckpointMetadata& record = checkpoint->Record();
    // Format 1.0 names its tokenizer in metadata.json; v2's identity is the
    // stored tokenizer itself.
    if (checkpoint->Summary().format == 1 && !stored.empty() && !record.tokenizer_sha256.empty() &&
        stored.Sha256() != record.tokenizer_sha256) {
        result.error_message = "The checkpoint's stored tokenizer is not the one its metadata names.";
        return result;
    }
    result.model = std::move(built.model);
    result.resolved_checkpoint_path = checkpoint->Path().string();
    result.metadata = record;
    result.format = checkpoint->Summary().format;
    result.label_policy = preparation.label_policy;
    result.role_transform = preparation.role_transform;
    return result;
}

CheckpointEvaluationLoadResult TrainingManager::LoadCheckpointForEvaluation(
    const TrainingConfiguration& config,
    std::shared_ptr<ArrowDataset> dataset,
    const std::string& checkpoint_path,
    const std::string& graph_fingerprint,
    std::function<bool()> cancel_requested,
    std::shared_ptr<const ModelExportGraph> export_graph) {
    CheckpointEvaluationLoadResult result;
    const auto was_cancelled = [&cancel_requested]() {
        return cancel_requested && cancel_requested();
    };
    if (IsTrainingActive()) {
        result.error_message =
            "Cannot load a checkpoint while training is active.";
        return result;
    }
    auto built = BuildModelFromCheckpoint(config, dataset, checkpoint_path, cancel_requested);
    if (!built.model) {
        result.error_message = built.error_message;
        return result;
    }
    const std::filesystem::path resolved(built.resolved_checkpoint_path);
    const auto* metadata = &built.metadata;

    if (was_cancelled()) {
        result.error_message =
            "Checkpoint loading was cancelled; the active model was not replaced.";
        return result;
    }

    std::shared_ptr<IExecutableModel> loaded_model(std::move(built.model));
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (was_cancelled()) {
            result.error_message =
                "Checkpoint loading was cancelled; the active model was not replaced.";
            return result;
        }
        if (IsTrainingActive()) {
            result.error_message =
                "Training started while the checkpoint was loading; the "
                "active model was not replaced.";
            return result;
        }

        auto metrics = std::make_shared<TrainingMetrics>();
        metrics->current_epoch = metadata->epoch;
        metrics->current_batch = metadata->global_step;
        metrics->train_loss = metadata->train_loss;
        metrics->train_accuracy = metadata->train_accuracy;
        metrics->train_mae = metadata->train_mae;
        metrics->train_rmse = metadata->train_rmse;
        metrics->val_loss = metadata->val_loss;
        metrics->val_accuracy = metadata->val_accuracy;
        metrics->val_mae = metadata->val_mae;
        metrics->val_rmse = metadata->val_rmse;
        metrics->loss_history = metadata->loss_history;
        metrics->accuracy_history = metadata->accuracy_history;
        metrics->mae_history = metadata->mae_history;
        metrics->rmse_history = metadata->rmse_history;
        metrics->val_loss_history = metadata->val_loss_history;
        metrics->val_accuracy_history = metadata->val_accuracy_history;
        metrics->val_mae_history = metadata->val_mae_history;
        metrics->val_rmse_history = metadata->val_rmse_history;
        // What judged the run and the epoch it chose, for the training history
        // of an exported model.
        if (const auto measure = RunMeasureByKey(metadata->measure))
            metrics->measure = std::make_shared<const RunMeasure>(*measure);
        metrics->measure_history = metadata->measure_history;
        metrics->val_measure_history = metadata->val_measure_history;
        metrics->best_val_measure = metadata->best_val_measure;
        if (metrics->measure && metrics->measure->judges_run) metrics->best_measure_epoch = metadata->best_epoch;
        else metrics->best_loss_epoch = metadata->best_epoch;
        metrics->has_validation_metrics =
            !metadata->val_loss_history.empty() ||
            !metadata->val_accuracy_history.empty() ||
            !metadata->val_mae_history.empty() ||
            !metadata->val_rmse_history.empty() ||
            metadata->val_loss != 0.0f || metadata->val_accuracy > 0.0f ||
            metadata->val_mae != 0.0f || metadata->val_rmse != 0.0f;
        metrics->checkpoint_used = resolved.string();

        auto info = std::make_shared<ActiveModelInfo>();
        info->origin = ActiveModelOrigin::LoadedCheckpoint;
        info->serial = ++model_serial_;
        // The model was built on this thread's active backend.
        info->model_device = CurrentThreadModelDevice();
        info->checkpoint_path = resolved.string();
        info->graph_fingerprint = graph_fingerprint;
        info->export_graph = std::move(export_graph);
        info->effective_dataset_name = config.dataset_name;
        info->effective_label_column =
            config.dataset_roles.train.label_column.empty()
                ? config.target.primary_column
                : config.dataset_roles.train.label_column;
        info->checkpoint_metadata = *metadata;
        info->evaluation_config = std::move(built.prepared);
        // The trained run's classes and class weights (checkpoint v2's
        // preparation.json); format 1.0 kept none: Run Test rebuilds them
        // from the training data's Train rows (owner Q17).
        info->label_policy = built.label_policy;
        info->trained_role_transform = std::move(built.role_transform);
        if (built.format == 1)
            spdlog::info("TrainingManager: the checkpoint is of format 1.0 and keeps no label policy; Run Test "
                         "rebuilds the classes and class weights from the training data's Train rows");
        // The threshold / calibration kept with this checkpoint (TOFIX129 D11).
        info->evaluation_config->decision = ModelDecision{};
        if (!metadata->decision_json.empty() &&
            !ModelDecisionFromJson(metadata->decision_json, info->evaluation_config->decision))
            spdlog::warn("TrainingManager: the checkpoint's kept decision could not be read; testing without it");
        // The Data Split the checkpoint trained with, when it recorded one:
        // Run Test reads the test part from it, not from today's graph.
        if (metadata->split.known) {
            auto& trained = *info->evaluation_config;
            trained.train_ratio = metadata->split.train;
            trained.val_ratio = metadata->split.val;
            trained.test_ratio = metadata->split.test;
            trained.stratified = metadata->split.stratified;
            trained.split_seed = metadata->split.seed;
            trained.dataset_roles.policy.shuffle = metadata->split.shuffle;
            trained.excluded_files = metadata->split.excluded_files;
            // The groups it kept whole (none in checkpoints before them): the
            // audio recipe's Run Test refuses a Data Input that keeps others.
            trained.dataset_roles.policy.group_column = metadata->split.group_column;
            trained.dataset_roles.policy.whole_classes = metadata->split.whole_classes;
        }
        last_trained_model_ = std::move(loaded_model);
        last_optimizer_.reset();
        last_metrics_ = std::move(metrics);
        active_model_info_ = std::move(info);
    }

    result.success = true;
    result.resolved_checkpoint_path = resolved.string();
    result.metadata = std::move(built.metadata);
    spdlog::info(
        "TrainingManager: Loaded checkpoint '{}' for evaluation (epoch={}{})",
        result.resolved_checkpoint_path,
        result.metadata.epoch,
        // 0: the run had no validation loss.
        result.metadata.val_loss != 0.0f ? fmt::format(", val_loss={:.4f}", result.metadata.val_loss) : std::string());
    return result;
}

namespace {

// What the Dashboard shows of the run's own measure so far.
training_dashboard::RunFacts::Measure MeasureFactsOf(const TrainingMetrics& run) {
    training_dashboard::RunFacts::Measure facts;
    facts.what = run.measure;
    for (size_t i = 0; i < run.measure_history.size(); ++i) {
        facts.train.x.push_back(static_cast<double>(i + 1));
        facts.train.y.push_back(run.measure_history[i]);
    }
    const size_t validations = run.val_measure_history.size();
    for (size_t i = 0; i < validations; ++i) {
        facts.val.x.push_back(static_cast<double>(ValidatedEpochOf(run.validated_epochs, validations, i)));
        facts.val.y.push_back(run.val_measure_history[i]);
    }
    facts.latest_train = run.train_measure;
    facts.latest_val = run.val_measure;
    facts.best_epoch = run.best_measure_epoch;
    facts.best_table = run.best_measure_table;
    if (run.best_val_measure) facts.best = static_cast<double>(*run.best_val_measure);
    facts.learned = run.learned;
    return facts;
}

}  // namespace

// Record positive evidence separately from the stamp fields used by ordinary
// Resume. Never follow a path read from a checkpoint to find the original data.
std::string IdentifyReplayInputs(RunIdentity& identity, const TrainingRecipe& recipe,
                                 const std::function<bool()>& cancelled) try {
    if (recipe.replay_inputs.empty() || identity.dataset_manifest_json.empty())
        return "Replay needs bound local readers.";
    auto files = nlohmann::json::parse(identity.dataset_manifest_json);
    if (!files.is_object() || files.size() != recipe.replay_inputs.size())
        return "Each local source must have one unambiguous reader.";
    ReplayDigest reader(cancelled);
    std::map<std::string,std::string> paths;
    std::string sha, error;
    for (const auto& input : recipe.replay_inputs) {
        reader.Check();
        const bool prepared = input.sparse || input.kind == "sequence";
        std::string name = files.size() == 1 && input.name.empty() ? files.begin().key() : input.name;
        // A prepared train result can have a generated name. Resolve it only
        // after accounting for every named validation and test input.
        if (prepared && input.role == "train" && !files.contains(name)) {
            name.clear();
            for (auto it = files.begin(); it != files.end(); ++it) {
                const auto& key = it.key();
                const bool held = std::any_of(recipe.replay_inputs.begin(), recipe.replay_inputs.end(),
                    [&](const auto& other) { return other.role != "train" && other.name == key; });
                if (held) continue;
                if (!name.empty()) return "More than one source could be the training input.";
                name = key;
            }
        }
        if (!files.contains(name) || paths.contains(name) ||
            bool(input.table) + bool(input.stream) + bool(input.sparse) + bool(input.media) != 1)
            return "A reader is missing, repeated or bound to a different source.";
        auto& entry = files.at(name);
        const auto path = entry.at("path").get<std::string>();
        if (!std::filesystem::path(path).is_absolute()) return "The local source path is incomplete.";
        paths.emplace(name, path);
        if (input.media) {
            std::string folder;
            sha.clear();
            const auto why = input.media(path, cancelled, sha, folder);
            if (!why.empty()) return why;
            if (sha.empty() || folder.empty()) return "A media folder has no content identity.";
            entry["folder_fingerprint"] = folder;
        } else {
            if (!std::filesystem::is_regular_file(path)) return "The local input file is missing.";
            sha = reader.File(path);
        }
        if (!input.kind.empty()) entry["replay_reader"] = input.kind + "-v1";
        entry["replay_sha256"] = sha;
        if (files.size() > 1 || input.stream || !input.kind.empty()) {
            entry["replay_role"] = input.role;
            entry["replay_label"] = input.label;
        }
        if (input.media) continue;
        if (input.sparse) {
            const auto& csr = *input.sparse;
            if (!csr.GetLabels()) return "Sparse labels are unavailable.";
            ReplayDigest hash(cancelled);
            hash.Add(std::to_string(csr.GetNumRows()));
            hash.Add(std::to_string(csr.GetNumFeatures()));
            hash.Array(csr.GetRowOffsets());
            hash.Array(csr.GetColumnIndices());
            hash.Array(csr.GetValues());
            hash.Strings(csr.GetFeatureNames());
            hash.Array(csr.GetPartition());
            hash.Strings(csr.GetClassNames());
            hash.Add(csr.GetLabelName());
            hash.Add(csr.GetLabels()->type()->ToString());
            const auto labels = arrow::Table::Make(arrow::schema({arrow::field("labels", csr.GetLabels()->type())}),
                std::vector{std::const_pointer_cast<arrow::ChunkedArray>(csr.GetLabels())});
            hash.Add(ComputeTableContentFingerprint(labels));
            entry["replay_csr"] = hash.Finish();
            continue;
        }
        if (input.kind == "sequence") {
            if (recipe.replay_sequence.empty()) return "Token reader settings are unavailable.";
            ReplayDigest hash(cancelled);
            hash.Add(recipe.replay_sequence);
            const auto schema = input.table ? input.table->GetSchema() : input.stream->GetSchema();
            if (!schema) return "Token reader schema is unavailable.";
            hash.Add(SchemaForTrainingIdentity(*schema));
            entry["replay_windows"] = hash.Finish();
        }
        if (input.table) {
            entry["replay_table"]=ComputeTableContentFingerprint(input.table->GetArrowTable());
            entry["replay_schema"]=ComputeSchemaFingerprint(input.table->GetSchema());
        } else {
            // The file actually read can be a converted cache, distinct from Data Input.
            const auto& stream=*input.stream;
            const std::filesystem::path physical(stream.GetFilePath());
            if (!physical.is_absolute() || !std::filesystem::is_regular_file(physical))
                return "The prepared Parquet file is unavailable.";
            const auto stamp=DataFilesManifestJson({{"stream",physical.string()}});
            if (physical != std::filesystem::path(path)) sha = reader.File(physical);
            if (stamp!=DataFilesManifestJson({{"stream",physical.string()}}))
                return "The prepared Parquet file changed during verification.";
            entry["replay_parquet_sha256"]=sha;
            entry["replay_groups"]=stream.GetNumRowGroups();
            entry["replay_rows"]=stream.GetNumRows();
            entry["replay_budget"]=DataBudgetBytes();
            entry["replay_schema"]=ComputeSchemaFingerprint(stream.GetSchema());
        }
    }
    reader.Check();
    if (DataFilesManifestJson(paths) != identity.dataset_manifest_json)
        return "The local input changed while checking it.";
    const auto manifest = files.dump(2);
    Sha256Hasher hash;
    if (!hash.Update(manifest,error) || !hash.Finish(sha,error)) return error;
    identity.dataset_manifest_json = manifest;
    identity.dataset_fingerprint = sha;
    return {};
} catch (const std::exception& e) {
    return std::string("Input verification stopped. ") + e.what();
}

namespace {
// Look only at corresponding float tensors at the *same* optimizer step.
// Shape, metadata, scheduler and integer changes have no comparable float cell.
void FirstReplayDifference(const std::filesystem::path& target, const CheckpointManifestV2& expected,
                           const std::filesystem::path& computed, const CheckpointManifestV2& actual,
                           CheckpointPayloadKind kind, const std::function<bool()>& stop, ReplayDifference& out) {
    if (kind != CheckpointPayloadKind::ModelParameters && kind != CheckpointPayloadKind::OptimizerState) return;
    CheckpointPreview left,right;
    std::string error;
    if (!ReadCheckpointPreview(target,expected,left,error) || !ReadCheckpointPreview(computed,actual,right,error) ||
        left.step != right.step) return;
    const auto open = [kind](const auto& folder, const auto& manifest) {
        for (const auto& part : manifest.payloads)
            if (part.kind == kind && IsSafeCheckpointPayloadPath(part.relative_path))
                return std::ifstream(folder/part.relative_path,std::ios::binary);
        return std::ifstream{};
    };
    auto a = open(target,expected), b = open(computed,actual);
    const bool model = kind == CheckpointPayloadKind::ModelParameters;
    const auto& other = model ? right.model : right.state;
    for (const auto& [name,slice] : model ? left.model : left.state) {
        const auto found = other.find(name);
        if (slice.values.empty() || found == other.end() || found->second.values.empty() ||
            found->second.shape != slice.shape) continue;
        a.seekg(slice.data_offset);
        b.seekg(found->second.data_offset);
        float x[1024], y[1024];
        for (size_t start = 0; start < slice.elements; start += 1024) {
            if (stop()) return;
            const size_t count = std::min<size_t>(1024,slice.elements-start);
            if (!a.read(reinterpret_cast<char*>(x),count*sizeof(float)) ||
                !b.read(reinterpret_cast<char*>(y),count*sizeof(float))) return;
            for (size_t i = 0; i < count; ++i) {
                if (!std::memcmp(x+i,y+i,sizeof(float))) continue;
                const auto slash = name.find('/');
                out.parameter = model ? name : name.substr(slash+1);
                out.role = model ? "Parameter" : name.substr(0,slash);
                out.shape = slice.shape;
                out.offset = start+i;
                out.expected = x[i];
                out.actual = y[i];
                out.step = left.step;
                return;
            }
        }
    }
}

std::string RestartRefusal(const std::string& run, const CheckpointView& start,
                           const CheckpointView& end, const StudioRestart& inputs, const std::function<bool()>& cancelled) {
    if (!inputs.error.empty()) return inputs.error;
    const auto& config = inputs.config;
    if (!inputs.recipe || inputs.recipe.replay_inputs.empty() || config.embedding_output || config.generation_preview.enabled ||
        config.learning_rate_range.enabled || config.HasFields() ||
        config.sequence_batch.enabled != !inputs.recipe.replay_sequence.empty())
        return "Restart requires bound local readers without external training outputs.";
    const auto& a = start.Runtime();
    const auto& b = end.Runtime();
    if (!std::in_range<int>(a.model_seed) || !std::in_range<int>(a.dataloader_seed))
        return "Recorded seeds exceed the training configuration range.";
    if (run.empty() || start.Summary().run_id != run || end.Summary().run_id != run ||
        start.Summary().kind != CheckpointKind::Resume || !start.Summary().can_resume ||
        !start.Summary().not_exact.empty() || !end.Summary().not_exact.empty() ||
        a.in_epoch || b.in_epoch || a.optimizer_step_count >= b.optimizer_step_count ||
        a.completed_epoch >= b.completed_epoch || !a.data_order_exact || !b.data_order_exact ||
        a.model_seed < 0 || a.dataloader_seed < 0 || a.model_seed != b.model_seed ||
        a.dataloader_seed != b.dataloader_seed || config.epochs != a.plan.epochs || config.batch_size != a.plan.batch_size)
        return "Resume cursor, batch schedule, seeds or exact data order unavailable.";
    auto local = inputs.identity;
    const auto& old = start.Identity();
    if (old.graph_fingerprint.empty() || local.graph_fingerprint != old.graph_fingerprint ||
        old.graph_fingerprint != end.Identity().graph_fingerprint || old.graph_json.empty() ||
        old.graph_json != end.Identity().graph_json || local.graph_json != old.graph_json)
        return "The open graph or saved graph changed.";
    if (old.dataset_manifest_json.find("\"replay_sha256\"") == std::string::npos)
        return "Legacy recording. The data file has no saved byte digest.";
    std::string error;
    if (!start.MatchesReplayEnvironment(end,error)) return error.empty() ? "Runtime mismatch." : error;
    if (a.best) {
        const std::filesystem::path name = a.best->folder;
        if (name != name.filename() || name.string().rfind("best-",0) != 0) return "Invalid Best reference.";
        std::string digest;
        if (!Sha256File(start.Path().parent_path()/name/"manifest.json",digest,error) ||
            digest != a.best->manifest_sha256) return "The linked Best manifest is missing or changed.";
        const auto best = OpenCheckpoint(start.Path().parent_path()/name,error);
        if (!best || best->Summary().kind != CheckpointKind::Best || best->Summary().run_id != run)
            return "Missing or invalid linked Best. " + error;
    }
    Device::ActivateProcessDeviceOnThisThread();
    const auto device = ArrayFireBackendNameForContext(static_cast<int>(af::getActiveBackend())) +
                        ":" + std::to_string(af::getDevice());
    if (a.plan.execution_device != device) return "Select the recorded device " + a.plan.execution_device + ".";
    if (auto why = IdentifyReplayInputs(local,inputs.recipe,cancelled); !why.empty()) return why;
    if (local.dataset_fingerprint != old.dataset_fingerprint ||
        local.dataset_manifest_json != old.dataset_manifest_json ||
        old.dataset_manifest_json != end.Identity().dataset_manifest_json ||
        old.dataset_fingerprint != end.Identity().dataset_fingerprint) {
        const auto was = nlohmann::json::parse(old.dataset_manifest_json, nullptr, false);
        const auto now = nlohmann::json::parse(local.dataset_manifest_json);
        for (const auto& [key, entry] : now.items()) {
            if (!was.contains(key)) return "The source or its role changed.";
            const auto& recorded = was.at(key);
            if (!recorded.is_object()) return "Missing reader evidence.";
            for (std::string field : {"replay_reader", "replay_role", "replay_label", "replay_windows",
                                      "replay_csr", "replay_groups", "replay_budget", "replay_sha256"})
                if (entry.contains(field) && (!recorded.contains(field) || recorded.at(field) != entry.at(field))) {
                    if (field == "replay_windows") return "Token reader settings or vocabulary changed.";
                    if (field == "replay_csr") return "Sparse values, vocabulary, labels or split changed.";
                    if (field == "replay_sha256") return "The source content or media order changed.";
                    return "The reader, role or Parquet layout changed.";
                }
        }
        return "The local file, prepared rows or schema changed.";
    }
    return {};
}
} // namespace

std::string CheckStudioRestart(const std::string& run, const std::filesystem::path& from,
                               const std::filesystem::path& target, const StudioRestart& inputs, const std::function<bool()>& cancelled) {
    std::string error;
    const auto start = OpenCheckpoint(from,error);
    if (!start) return error;
    const auto end = OpenCheckpoint(target,error);
    if (!end) return error;
    return RestartRefusal(run,*start,*end,inputs,cancelled);
}

bool TrainingManager::CanReplay(const std::string& run) const {
    std::lock_guard lock(mutex_);
    return !IsTrainingActive() && replay_recipe_ && replay_recipe_->run == run;
}

std::string TrainingManager::VerifyReplay(const std::string& run, const std::filesystem::path& from,
                                          const std::filesystem::path& target, const std::function<bool()>& cancelled,
                                          const StudioRestart* restart, ReplayDifference* difference) {
    if (difference) *difference = {};
    TrainingActivity verification_activity(TrainingActivity::Kind::Replay);
    if (!verification_activity) return "Replay requires an idle training runtime.";
    namespace fs = std::filesystem;
    std::shared_ptr<const ReplayRecipe> source;
    {
        std::lock_guard lock(mutex_);
        if (IsTrainingActive() || (!restart && (!replay_recipe_ || replay_recipe_->run != run)))
            return "Replay requires the latest finished local training recipe.";
        if (!restart) source = replay_recipe_;
        stop_requested_ = false;
        replaying_ = true;
    }
    struct Done {
        std::atomic<bool>& active;
        ~Done() { active = false; }
    } done{replaying_};
    const auto stop = [&] { return stop_requested_.load() || (cancelled && cancelled()); };
    if (plugin::PluginTrainingHookManager::Instance().GetHookCount())
        return "Replay unavailable while training plug-ins are attached.";
    Device::ActivateProcessDeviceOnThisThread();
    const auto device = CurrentThreadModelDevice();
    if (!device || (source && (device->type != source->device.type || device->device_id != source->device.device_id)))
        return "Select the original training device before replay.";
    std::string error;
    const auto start = OpenCheckpoint(from, error);
    if (!start) return error;
    const auto end = OpenCheckpoint(target, error);
    if (!end) return error;
    if (restart) {
        const auto why = RestartRefusal(run,*start,*end,*restart,stop);
        if (!why.empty()) return "Read only. " + why;
        auto identity = start->Identity();
        identity.partition_fingerprint.clear(); // require the rebuilt batcher to produce its own
        source = std::make_shared<ReplayRecipe>(ReplayRecipe{run,restart->recipe,restart->config,identity,*device,
                                                          restart->identity.dataset_manifest_json});
    }
    const auto recheck = [&]() -> std::string {
        if (std::none_of(source->recipe.replay_inputs.begin(), source->recipe.replay_inputs.end(),
                         [](const auto& input) { return input.stream || !input.kind.empty(); })) return {};
        // A retained reader can still reference files that changed under it.
        RunIdentity current;
        current.dataset_manifest_json=source->original_files;
        if (auto why=IdentifyReplayInputs(current,source->recipe,stop); !why.empty()) return "Read only. "+why;
        if (current.dataset_manifest_json!=source->identity.dataset_manifest_json ||
            current.dataset_manifest_json!=start->Identity().dataset_manifest_json ||
            current.dataset_manifest_json!=end->Identity().dataset_manifest_json)
            return "Read only. Streamed input bytes or reader settings changed.";
        return {};
    };
    if (!restart) {
        if (const auto why = recheck(); !why.empty()) return why;
    }
    const auto& a = start->Runtime();
    const auto& b = end->Runtime();
    if (start->Summary().run_id != run || end->Summary().run_id != run ||
        start->Summary().kind != CheckpointKind::Resume || !start->Summary().can_resume ||
        a.in_epoch || b.in_epoch || a.optimizer_step_count >= b.optimizer_step_count ||
        a.completed_epoch >= b.completed_epoch || !a.data_order_exact || !b.data_order_exact ||
        a.model_seed < 0 || a.model_seed != b.model_seed || a.dataloader_seed != b.dataloader_seed ||
        a.plan.execution_device != b.plan.execution_device || a.plan.epochs != b.plan.epochs ||
        source->identity.graph_fingerprint.empty() || start->Identity().graph_fingerprint != source->identity.graph_fingerprint)
        return "No compatible earlier Resume checkpoint with exact data order and seeds.";
    const auto plan = CheckResumePlan(start->Identity(), a.plan, end->Identity(), b.plan);
    if (!plan.refusal.empty()) return plan.refusal;
    if (!plan.not_exact.empty()) return plan.not_exact;
    if (stop()) return "Replay cancelled.";
    // SetResumeFrom uses the source's parent as its writable timeline. Copy only
    // verified inventory files into a newly owned directory, never the source run.
    const auto root = GetDebugRunRoot();
    if (!root.is_absolute()) return "No private debug folder is available.";
    const fs::path dir = root / ("verify-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return "Could not allocate a separate replay folder.";
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    StudioReplayScope verification(dir);
    const auto stage = [&](const fs::path& path) {
        const auto manifest = LoadCheckpointManifestV2(path, error);
        if (!manifest || manifest->run_id != run || path.filename().empty()) return false;
        const auto copy = dir / path.filename();
        fs::create_directory(copy);
        for (const auto& part : manifest->payloads) {
            if (!IsSafeCheckpointPayloadPath(part.relative_path) || stop()) return false;
            fs::create_directories((copy / part.relative_path).parent_path());
            fs::copy_file(path / part.relative_path, copy / part.relative_path);
        }
        fs::copy_file(path / "manifest.json", copy / "manifest.json");
        return OpenCheckpoint(copy, error).has_value();
    };
    if (!stage(from)) return stop() ? "Replay cancelled." : "Could not verify the staged source. " + error;
    if (a.best) {
        const fs::path name = a.best->folder;
        if (name != name.filename() || name.string().rfind("best-", 0) != 0 ||
            !stage(from.parent_path()/name)) return "The earlier Resume point needs its verified Best checkpoint.";
    }
    auto config = source->config;
    if (restart) {
        // RestartRefusal checked both recorded seeds before narrowing.
        config.model_seed = static_cast<int>(a.model_seed);
        config.dataloader_seed = static_cast<int>(a.dataloader_seed);
    }
    config.initialize_from_checkpoint.clear();
    config.initialize_from_weights_file.clear();
    config.checkpoint_dir = dir.string();
    auto worker = source->recipe.make(config, a.plan.batch_size, error);
    if (!worker) return "Cannot reconstruct the batchers. " + error;
    worker->SetGpuWaitHooks({{}, stop});
    worker->EnableResumeCheckpoints(source->identity, 2);
    worker->SetResumeFrom(dir/from.filename());
    fs::path computed;
    worker->SetResumeCheckpointCallback([&](const fs::path& path, int epoch, int batch) {
        if (epoch == b.completed_epoch && !batch) { computed = path; worker->Stop(); }
    });
    worker->Train(a.plan.epochs, a.plan.batch_size, [&](int, int, int, float, float) {
        if (stop()) worker->Stop();
    });
    if (stop()) return "Replay cancelled.";
    if (computed.empty()) return "Replay did not reach the target. " + worker->GetMetrics().terminal_reason;
    const auto replay = OpenCheckpoint(computed, error);
    if (!replay) return error;
    if (replay->Identity().partition_fingerprint!=end->Identity().partition_fingerprint)
        return "Replay diverged in the rebuilt dataset partition.";
    if (restart && !replay->MatchesReplayEnvironment(*end,error))
        return "Replay diverged. " + error;
    const auto actual = LoadCheckpointManifestV2(computed, error);
    const auto expected = LoadCheckpointManifestV2(target, error);
    if (!expected || !actual) return error;
    const auto digest = [](const auto& manifest, CheckpointPayloadKind kind) {
        for (const auto& part : manifest.payloads) if (part.kind == kind) return part.sha256;
        return std::string{};
    };
    const auto& r = replay->Runtime();
    if (r.completed_epoch != b.completed_epoch || r.optimizer_step_count != b.optimizer_step_count ||
        r.scheduler_step_count != b.scheduler_step_count || r.in_epoch || !r.data_order_exact ||
        r.model_seed != b.model_seed || r.dataloader_seed != b.dataloader_seed ||
        r.plan.execution_device != b.plan.execution_device) return "Replay diverged in the runtime cursor, device or data order.";
    for (const auto kind : {CheckpointPayloadKind::ModelParameters, CheckpointPayloadKind::OptimizerState,
                            CheckpointPayloadKind::SchedulerState}) {
        const auto saved = digest(*expected, kind);
        if (saved.empty() && (kind != CheckpointPayloadKind::SchedulerState ||
                              b.scheduler_step_count > 0 || !expected->scheduler_type.empty()))
            return "Unavailable. Missing recorded " + ToString(kind) + " payload.";
        if (digest(*actual, kind) != saved) {
            if (difference) FirstReplayDifference(target,*expected,computed,*actual,kind,stop,*difference);
            if (stop()) return "Replay cancelled.";
            return "Replay diverged in " + ToString(kind) + " at step " + std::to_string(b.optimizer_step_count);
        }
    }
    if (const auto why = recheck(); !why.empty()) return why;
    if (stop()) return "Replay cancelled.";
    const std::string parts = expected->scheduler_type.empty()
        ? "model, optimizer and cursor (no scheduler)" : "model, optimizer, scheduler and cursor";
    return "Replay matched " + parts + " at step " + std::to_string(b.optimizer_step_count);
}

void TrainingManager::StopTraining() {
    if (replaying_) { stop_requested_ = true; return; }
    RequestTrainingStop(false);
}

void TrainingManager::StopTrainingWithCheckpoint() {
    RequestTrainingStop(true);
}

void TrainingManager::RequestTrainingStop(bool keep_checkpoint) {
    if (!is_training_.load()) return;
    const auto id = current_task_id_.load();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!is_training_.load() || current_task_id_.load() != id) return;
        const bool keep = keep_checkpoint && run_keeps_checkpoints_.load();
        spdlog::info("TrainingManager: Stopping training (keep checkpoint: {})", keep);
        stop_with_checkpoint_requested_.store(keep);
        stop_requested_.store(true);
        if (current_executor_) {
            if (keep) current_executor_->StopWithCheckpoint();
            else current_executor_->Stop();
        }
    }
    // Cancel calls the tracker's interrupt synchronously. Use the original
    // id outside mutex_ even if another run starts in the meantime.
    if (id != 0) AsyncTaskManager::Instance().Cancel(id);
}

void TrainingManager::WaitForTrainingStop() {
    std::unique_ptr<std::thread> thread_to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (training_thread_ && training_thread_->joinable() &&
            training_thread_->get_id() != std::this_thread::get_id()) {
            thread_to_join = std::move(training_thread_);
        }
    }

    if (thread_to_join) {
        spdlog::info("TrainingManager: Waiting for training thread to stop...");
        thread_to_join->join();
        spdlog::info("TrainingManager: Training thread stopped");
    }
}

void TrainingManager::PauseTraining() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (current_executor_) {
        current_executor_->Pause();
    }
}

void TrainingManager::ResumeTraining() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (current_executor_) {
        current_executor_->Resume();
    }
}

bool TrainingManager::IsPaused() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (current_executor_) {
        return current_executor_->IsPaused();
    }
    return false;
}

void TrainingManager::TrainingThreadFunc(
    std::shared_ptr<ProgressTask> result,
    TrainingRecipe recipe,
    TrainingConfiguration config,
    std::optional<TrainingExecutor::LayerSnapshotSchedule> layer_snapshots,
    std::optional<RunCheckpointPlan> run_checkpoints,
    int epochs,
    int batch_size,
    std::weak_ptr<TrainingPlotPanel> plot_panel,
    std::function<void(bool)> node_editor_callback)
{
    spdlog::info("TrainingManager: Training thread started");
    std::string original_files;
    std::shared_ptr<RunIdentity> recorded;

    // Make the run here (TOFIX242 2.3d): its batchers are built on this
    // thread, on the device the caller's thread had selected (ArrayFire's
    // backend and device are per thread; Train still checks its own route).
    std::string make_error;
    if (!stop_requested_.load()) {
        std::unique_ptr<TrainingExecutor> made;
        try {
            Device::ActivateProcessDeviceOnThisThread();
            made = recipe.make(config, batch_size, make_error);
        } catch (const std::exception& e) {
            make_error = e.what();
        } catch (...) {
            make_error = "an unknown error while building the run";
        }
        if (!made && make_error.empty()) make_error = "the run could not be built";
        if (made && layer_snapshots) made->EnableLayerSnapshots(std::move(*layer_snapshots));
        // The run's identity and resume checkpoints (TOFIX242 2.6h): written
        // in its folder at epoch ends; a resume continues its checkpoint.
        if (made && run_checkpoints) {
            if (run_checkpoints->live && run_checkpoints->keep > 0 && run_checkpoints->resume_from.empty() &&
                !recipe.replay_inputs.empty() && !stop_requested_.load()) {
                original_files = run_checkpoints->identity.dataset_manifest_json;
                recorded = std::make_shared<RunIdentity>();
                made->SetPreparedReaderCheck([this, recorded, recipe](RunIdentity& identity) {
                    const auto why = IdentifyReplayInputs(identity, recipe, [this] { return stop_requested_.load(); });
                    if (!why.empty()) spdlog::info("Studio Debugger: restart replay unavailable. {}",why);
                    else *recorded = identity;
                });
            }
            made->SetStudioDebug(std::move(run_checkpoints->studio_graph), run_checkpoints->live);
            if (run_checkpoints->keep > 0) {
                made->EnableResumeCheckpoints(run_checkpoints->identity, run_checkpoints->keep);
                made->SetResumeCheckpointInterval(std::chrono::minutes(run_checkpoints->every_minutes));
            } else {
                made->SetRunIdentity(run_checkpoints->identity);
            }
            if (!run_checkpoints->resume_from.empty()) made->SetResumeFrom(run_checkpoints->resume_from);
        }
        if (made) make_error.clear();
        std::lock_guard<std::mutex> lock(mutex_);
        // A StopTraining while the run was made found no executor to stop:
        // hand it over here, under the lock StopTraining takes (TOFIX242
        // 2.6a, TRN-19), so Train ends the run as cancelled before epoch 1.
        if (made && stop_requested_.load()) {
            if (stop_with_checkpoint_requested_.load()) made->StopWithCheckpoint();
            else made->Stop();
        }
        current_executor_ = std::move(made);
    }

    // Track training start time for total duration
    auto training_start_time = std::chrono::steady_clock::now();

    TrainingExecutor* exec = nullptr;

    // A resumed run (TOFIX242 2.6h, Q-6h7): the epochs it had trained go back
    // onto the Dashboard at its first report, so the curves go on from where
    // it stopped.
    auto resumed_drawn = std::make_shared<bool>(false);
    auto draw_resumed_epochs = [this, plot_panel, &exec, resumed_drawn]() {
        if (*resumed_drawn || !exec) return;
        *resumed_drawn = true;
        const int resumed_after = exec->GetLiveMetrics().resumed_after_epoch;
        if (resumed_after <= 0) return;
        const TrainingMetrics run = exec->GetMetrics();
        if (auto panel = plot_panel.lock()) {
            panel->SetResumedRun(resumed_after, run.resume_exact, run.resume_not_exact_reason);
        }
        TrainingResumeRuntime restored;
        restored.completed_epoch = resumed_after;
        restored.validated_epochs = run.validated_epochs;
        restored.loss_history = run.loss_history;
        restored.accuracy_history = run.accuracy_history;
        restored.mae_history = run.mae_history;
        restored.rmse_history = run.rmse_history;
        restored.val_loss_history = run.val_loss_history;
        restored.val_accuracy_history = run.val_accuracy_history;
        restored.val_mae_history = run.val_mae_history;
        restored.val_rmse_history = run.val_rmse_history;
        restored.loss_histories = run.loss_histories;
        restored.margin_history = run.margin_history;
        restored.reward_accuracy_history = run.reward_accuracy_history;
        restored.val_margin_history = run.val_margin_history;
        restored.val_reward_accuracy_history = run.val_reward_accuracy_history;
        restored.measure_history = run.measure_history;
        restored.val_measure_history = run.val_measure_history;
        const auto epochs_done = ResumedEpochs(restored);
        const bool regression = UsesRegressionMetrics(exec->GetConfig());
        const std::shared_ptr<const RunMeasure> measure = run.measure;
        const bool measured_only = TrainMeasuredOnly(measure);
        {
            std::lock_guard<std::mutex> lock(metrics_mutex_);
            // One value an epoch, NaN where the pass had nothing to measure.
            cached_metrics_.measure_history = run.measure_history;
            cached_metrics_.val_measure_history = run.val_measure_history;
            for (const auto& e : epochs_done) {
                cached_metrics_.loss_history.push_back(static_cast<float>(e.train_loss));
                if (measured_only) {
                    // No accuracy, MAE or RMSE.
                } else if (regression) {
                    cached_metrics_.mae_history.push_back(static_cast<float>(e.train_mae));
                    cached_metrics_.rmse_history.push_back(static_cast<float>(e.train_rmse));
                } else {
                    cached_metrics_.accuracy_history.push_back(static_cast<float>(e.train_accuracy));
                }
                if (e.val_loss) cached_metrics_.val_loss_history.push_back(static_cast<float>(*e.val_loss));
            }
        }
        if (auto panel = plot_panel.lock()) {
            for (const auto& e : epochs_done) {
                panel->AddEpochLoss(e.epoch, e.train_loss,
                                    e.val_loss.value_or(std::numeric_limits<double>::quiet_NaN()));
                panel->AddEpochLossParts(e.epoch, e.train_losses, e.val_losses);
                if (measure && e.train_measure) panel->AddMeasurePoint(*measure, false, e.epoch, *e.train_measure);
                if (measure && e.val_measure) panel->AddMeasurePoint(*measure, true, e.epoch, *e.val_measure);
                if (measured_only) {
                    // No accuracy, MAE or RMSE.
                } else if (regression) {
                    panel->AddCustomMetric("Train MAE", e.epoch, e.train_mae);
                    panel->AddCustomMetric("Train RMSE", e.epoch, e.train_rmse);
                    if (e.val_loss) {
                        panel->AddCustomMetric("Val MAE", e.epoch, e.val_mae);
                        panel->AddCustomMetric("Val RMSE", e.epoch, e.val_rmse);
                    }
                } else if (e.train_accuracy >= 0.0) {
                    panel->AddEpochAccuracy(e.epoch, e.train_accuracy * 100.0,
                                            e.val_accuracy >= 0.0 ? e.val_accuracy * 100.0 : -1.0);
                }
                if (e.has_margin) {
                    panel->AddCustomMetric("Train Margin", e.epoch, e.train_margin);
                    panel->AddCustomMetric("Train Reward Accuracy", e.epoch, e.train_reward_accuracy * 100.0);
                }
                if (e.has_val_margin) {
                    panel->AddCustomMetric("Val Margin", e.epoch, e.val_margin);
                    panel->AddCustomMetric("Val Reward Accuracy", e.epoch, e.val_reward_accuracy * 100.0);
                }
            }
            if (measure) panel->SetMeasureFacts(MeasureFactsOf(run));
        }
        spdlog::info("TrainingManager: the resumed run's {} earlier epochs are back on the Dashboard", epochs_done.size());
    };

    // Set up callbacks
    auto epoch_callback = [this, plot_panel, epochs, &exec, draw_resumed_epochs](int epoch, float train_loss, float train_acc,
                                               float val_loss, float val_acc, float epoch_time) {
        draw_resumed_epochs();
        // Update cached metrics
        float samples_per_sec = 0.0f;
        TrainingRunLive seq_metrics;
        const bool sequence_mode =
            exec && exec->GetConfig().sequence_batch.enabled;
        const bool regression_mode =
            exec && UsesRegressionMetrics(exec->GetConfig());
        TrainingRunLive objective_metrics = exec
            ? exec->GetLiveMetrics()
            : TrainingRunLive{};
        const bool validated = EpochValidated(val_loss);
        // A run whose Validation classes are not in Train validates by its
        // measure, without a loss.
        const bool measure_validated = validated || (objective_metrics.last_validated_epoch == epoch &&
                                                     MeasuresHeldOutClasses(objective_metrics.measure));
        // The run's own measure (run_measure.h), and whether it stands in
        // place of accuracy, MAE and RMSE.
        const std::shared_ptr<const RunMeasure> measure = objective_metrics.measure;
        const bool measured_only = TrainMeasuredOnly(measure);
        {
            std::lock_guard<std::mutex> lock(metrics_mutex_);
            cached_metrics_.current_epoch = epoch;
            cached_metrics_.train_loss = train_loss;
            if (measure) {
                const auto measured = [](const RunMeasureValue& v) {
                    return v.value ? static_cast<float>(*v.value) : std::numeric_limits<float>::quiet_NaN();
                };
                cached_metrics_.measure = measure;
                cached_metrics_.train_measure = objective_metrics.train_measure;
                cached_metrics_.measure_history.push_back(measured(objective_metrics.train_measure));
                if (measure_validated) {
                    cached_metrics_.val_measure = objective_metrics.val_measure;
                    cached_metrics_.val_measure_history.push_back(measured(objective_metrics.val_measure));
                }
                cached_metrics_.best_val_measure = objective_metrics.best_val_measure;
                cached_metrics_.best_measure_epoch = objective_metrics.best_measure_epoch;
            }
            if (measured_only) {
                // No accuracy, MAE or RMSE.
            } else if (regression_mode) {
                cached_metrics_.train_mae = objective_metrics.train_mae;
                cached_metrics_.train_rmse = objective_metrics.train_rmse;
                cached_metrics_.mae_history.push_back(
                    objective_metrics.train_mae);
                cached_metrics_.rmse_history.push_back(
                    objective_metrics.train_rmse);
            } else {
                cached_metrics_.train_accuracy = train_acc;
                cached_metrics_.accuracy_history.push_back(train_acc);
            }
            cached_metrics_.epoch_time_seconds = epoch_time;
            cached_metrics_.loss_history.push_back(train_loss);
            if (validated) {
                cached_metrics_.val_loss = val_loss;
                cached_metrics_.val_loss_history.push_back(val_loss);
                cached_metrics_.has_validation_metrics = true;
            }
            if (val_acc >= 0.0f) {
                if (measured_only) {
                    // No accuracy, MAE or RMSE.
                } else if (regression_mode) {
                    cached_metrics_.val_mae = objective_metrics.val_mae;
                    cached_metrics_.val_rmse = objective_metrics.val_rmse;
                    cached_metrics_.val_mae_history.push_back(
                        objective_metrics.val_mae);
                    cached_metrics_.val_rmse_history.push_back(
                        objective_metrics.val_rmse);
                } else {
                    cached_metrics_.val_accuracy = val_acc;
                    cached_metrics_.val_accuracy_history.push_back(val_acc);
                }
                cached_metrics_.has_validation_metrics = true;
            }

            // The executor's rate over the training pass (TOFIX242 2.2e). The
            // cache's own was never set, so the Dashboard read 0 samples/s.
            cached_metrics_.samples_per_second = objective_metrics.samples_per_second;
            cached_metrics_.data_wait_share = objective_metrics.data_wait_share;
            samples_per_sec = objective_metrics.samples_per_second;
        }

        if (sequence_mode) {
            seq_metrics = exec->GetLiveMetrics();
            {
                std::lock_guard<std::mutex> lock(metrics_mutex_);
                cached_metrics_.train_token_accuracy = seq_metrics.train_token_accuracy;
                cached_metrics_.val_token_accuracy = seq_metrics.val_token_accuracy;
                cached_metrics_.train_entity_f1 = seq_metrics.train_entity_f1;
                cached_metrics_.val_entity_f1 = seq_metrics.val_entity_f1;
                cached_metrics_.preference_metrics = seq_metrics.preference_metrics;
                cached_metrics_.train_margin = seq_metrics.train_margin;
                cached_metrics_.val_margin = seq_metrics.val_margin;
                cached_metrics_.train_reward_accuracy = seq_metrics.train_reward_accuracy;
                cached_metrics_.val_reward_accuracy = seq_metrics.val_reward_accuracy;
                if (seq_metrics.preference_metrics) {
                    cached_metrics_.margin_history.push_back(seq_metrics.train_margin);
                    cached_metrics_.reward_accuracy_history.push_back(seq_metrics.train_reward_accuracy);
                    if (validated) {
                        cached_metrics_.val_margin_history.push_back(seq_metrics.val_margin);
                        cached_metrics_.val_reward_accuracy_history.push_back(seq_metrics.val_reward_accuracy);
                    }
                }
                cached_metrics_.train_token_count = seq_metrics.train_token_count;
                cached_metrics_.val_token_count = seq_metrics.val_token_count;
            }
        }

        // Update plot panel with metrics and training state
        if (auto panel = plot_panel.lock()) {
            CrashRunRecorder::Instance().MarkStage(
                TrainingTraceStage::UIPlotUpdate, epoch, 0, 0,
                train_loss, train_acc);
            panel->AddEpochLoss(epoch, static_cast<double>(train_loss), static_cast<double>(val_loss));
            // Each loss of several (TOFIX251 251.15), its validation when the epoch validated.
            panel->AddEpochLossParts(epoch, objective_metrics.train_loss_parts,
                                     validated ? objective_metrics.val_loss_parts : std::vector<float>{});
            if (measured_only) {
                panel->ShowAccuracyPlot(false);
            } else if (regression_mode) {
                panel->ShowAccuracyPlot(false);
                panel->AddCustomMetric("Train MAE", epoch,
                    objective_metrics.train_mae);
                panel->AddCustomMetric("Train RMSE", epoch,
                    objective_metrics.train_rmse);
                if (validated) {
                    panel->AddCustomMetric("Val MAE", epoch,
                        objective_metrics.val_mae);
                    panel->AddCustomMetric("Val RMSE", epoch,
                        objective_metrics.val_rmse);
                }
            } else {
                panel->ShowAccuracyPlot(true);
                // Convert accuracy from fraction (0-1) to percentage (0-100).
                panel->AddEpochAccuracy(epoch,
                    static_cast<double>(train_acc) * 100.0,
                    static_cast<double>(val_acc) * 100.0);
            }
            // The run's own measure (run_measure.h): its curves and cards.
            if (measure) {
                if (objective_metrics.train_measure.value)
                    panel->AddMeasurePoint(*measure, false, epoch, *objective_metrics.train_measure.value);
                if (measure_validated && objective_metrics.val_measure.value)
                    panel->AddMeasurePoint(*measure, true, epoch, *objective_metrics.val_measure.value);
                panel->SetMeasureFacts(MeasureFactsOf(exec->GetMetrics()));
            }
            // Pair / Retrieval Metrics (TOFIX140 A5), in percent like accuracy.
            {
                const TrainingRunLive latest = exec->GetLiveMetrics();
                if (latest.val_pair_metrics && measure_validated) {
                    panel->AddCustomMetric("Val Pair Accuracy", epoch, latest.val_pair_metrics->accuracy * 100.0);
                }
                if (latest.val_retrieval_metrics && measure_validated) {
                    panel->AddCustomMetric("Val Recall@" + std::to_string(latest.val_retrieval_metrics->k), epoch,
                                           latest.val_retrieval_metrics->recall_at_k * 100.0);
                    panel->AddCustomMetric("Val MRR", epoch,
                                           latest.val_retrieval_metrics->mean_reciprocal_rank * 100.0);
                    panel->AddCustomMetric("Val 1-NN Agreement", epoch,
                                           latest.val_retrieval_metrics->nearest_neighbor_class_agreement * 100.0);
                }
            }
            // Update training state with timing info
            panel->SetTrainingState(true, epoch, epochs, epoch_time, samples_per_sec);
            const auto& run_config = exec->GetConfig();
            panel->SetRunNotes(objective_metrics.try_note,
                               DataWaitWords(objective_metrics.data_wait_share, objective_metrics.last_batch_made,
                                             !run_config.sequence_batch.enabled, GetDefaultNumWorkers()));
            if (sequence_mode) {
                panel->AddCustomMetric("Train Token Accuracy", epoch,
                    static_cast<double>(seq_metrics.train_token_accuracy) * 100.0);
                const bool entity_metrics =
                    !exec->GetConfig().sequence_batch.create_causal_lm_targets;
                if (entity_metrics) {
                    panel->AddCustomMetric("Train Entity F1", epoch,
                        static_cast<double>(seq_metrics.train_entity_f1) * 100.0);
                }
                // Preference Loss (DPO): margin as it is, reward accuracy in percent.
                if (seq_metrics.preference_metrics) {
                    panel->AddCustomMetric("Train Margin", epoch, static_cast<double>(seq_metrics.train_margin));
                    panel->AddCustomMetric("Train Reward Accuracy", epoch,
                        static_cast<double>(seq_metrics.train_reward_accuracy) * 100.0);
                    if (validated) {
                        panel->AddCustomMetric("Val Margin", epoch, static_cast<double>(seq_metrics.val_margin));
                        panel->AddCustomMetric("Val Reward Accuracy", epoch,
                            static_cast<double>(seq_metrics.val_reward_accuracy) * 100.0);
                    }
                }
                if (validated || val_acc >= 0.0f) {
                    panel->AddCustomMetric("Val Token Accuracy", epoch,
                        static_cast<double>(seq_metrics.val_token_accuracy) * 100.0);
                    if (entity_metrics) {
                        panel->AddCustomMetric("Val Entity F1", epoch,
                            static_cast<double>(seq_metrics.val_entity_f1) * 100.0);
                    }
                }
            }
            spdlog::info("TrainingPlotPanel: Updated state - epoch={}/{}, time={:.1f}s, sps={:.0f}",
                         epoch, epochs, epoch_time, samples_per_sec);
        } else {
            spdlog::warn("TrainingPlotPanel: panel expired or unavailable");
        }

        // Notify progress callback
        if (on_progress_) {
            on_progress_(epoch, train_loss, train_acc);
        }

        // An epoch that did not validate reads -1.0000 here; a run with its
        // own measure, whose loss may be below 0, says so in its own word.
        const std::string val_loss_text = validated ? fmt::format("{:.4f}", val_loss)
                                          : measure ? measure->none_log
                                                    : std::string("-1.0000");
        // The measure beside accuracy or MAE and RMSE (nothing without one).
        const std::string beside =
            (objective_metrics.angular_margin.empty() ? std::string() : ", margin=" + objective_metrics.angular_margin) +
            (measure && !measured_only
                 ? MeasureLogWords(*measure, &objective_metrics.train_measure,
                                   measure_validated ? &objective_metrics.val_measure : nullptr)
                 : std::string());
        if (MeasuresHeldOutClasses(measure)) {
            const bool nothing = !measure_validated || !objective_metrics.val_measure.value;
            spdlog::info("Epoch {}: loss={:.4f}, acc={:.2f}%{}{} ({:.1f}s)", epoch, train_loss, train_acc * 100, beside,
                         nothing ? ", val_" + measure->key + "=" + measure->none_log : std::string(), epoch_time);
        } else if (measured_only) {
            spdlog::info("Epoch {}: loss={:.4f}{}, val_loss={}, val_{}={} ({:.1f}s)", epoch, train_loss,
                         measure->has_train_value
                             ? ", " + measure->key + "=" + MeasureLogText(*measure, objective_metrics.train_measure)
                             : std::string(),
                         val_loss_text, measure->key,
                         validated ? MeasureLogText(*measure, objective_metrics.val_measure) : measure->none_log,
                         epoch_time);
        } else if (regression_mode) {
            spdlog::info(
                "Epoch {}: loss={:.4f}, mae={:.4f}, rmse={:.4f}, "
                "val_loss={}, val_mae={:.4f}, val_rmse={:.4f}{} ({:.1f}s)",
                epoch, train_loss, objective_metrics.train_mae,
                objective_metrics.train_rmse, val_loss_text,
                objective_metrics.val_mae, objective_metrics.val_rmse, beside,
                epoch_time);

        } else {
            spdlog::info("Epoch {}: loss={:.4f}, acc={:.2f}%, val_loss={}, val_acc={:.2f}%{} ({:.1f}s)",
                         epoch, train_loss, train_acc * 100, val_loss_text,
                         val_acc * 100, beside, epoch_time);
        }
    };

    TrainingMetrics final_metrics = StartMetrics(config);

    if (!make_error.empty()) {
        // The run could not be made: it ends failed, as a training failure.
        spdlog::error("TrainingManager: Cannot start training - {}", make_error);
        final_metrics.total_epochs = epochs;
        final_metrics.terminal_status = "failed";
        final_metrics.terminal_reason = make_error;
    } else {
        // A stop before this point reached the executor (above, or through
        // StopTraining once it was published): its Train ends the run.
        // Run training
        {
            std::lock_guard<std::mutex> lock(mutex_);
            exec = current_executor_.get();
        }

        if (exec) {
            if (auto panel = plot_panel.lock()) {
                panel->SetMetricReportingCadence(
                    exec->GetConfig().log_interval);
                panel->SetBatchComposition(exec->GetConfig().batch_size,
                                           exec->GetConfig().grad_accum_steps);
                panel->SetRunLosses(DashboardLosses(exec->GetConfig()));
                panel->SetGenerationPreviewFolder({});
            }
            // Per-batch callback — keeps the Training Dashboard responsive during
            // the epoch. Without this, the dashboard stays on "Epoch 0/N" for the
            // full duration of the first epoch because epoch_callback only fires
            // at epoch boundaries. Also pushes a loss point with a fractional
            // epoch x-axis (epoch - 1 + batch/total) so the loss curve draws
            // smoothly during long epochs (e.g. audio at 8 min/epoch) instead
            // of staying empty until the first epoch finishes.
            // The generation previews folder exists once Train has bound the
            // previews (TOFIX159 A4) and the split once the batchers are made:
            // the first batch tells the Dashboard both.
            auto first_batch_told = std::make_shared<bool>(false);
            auto batch_callback = [this, plot_panel, &exec, first_batch_told, draw_resumed_epochs](
                                      int epoch, int batch, int total_batches, float batch_loss, float batch_acc) {
                draw_resumed_epochs();
                const bool regression_mode =
                    exec && UsesRegressionMetrics(exec->GetConfig());
                const int report_interval =
                    exec ? std::max(0, exec->GetConfig().log_interval) : 0;
                // Each point is the mean since the previous one (the executor's
                // report windows); batch 1 is drawn in the first epoch only, so a
                // later epoch never starts with a one-batch point.
                const bool metrics_sampled =
                    ReportWindow::Ends(epoch, batch) &&
                    (batch <= 1 || batch >= total_batches ||
                     (report_interval > 0 && batch % report_interval == 0));
                {
                    std::lock_guard<std::mutex> lock(metrics_mutex_);
                    cached_metrics_.current_epoch = epoch;
                    cached_metrics_.current_batch = batch;
                    cached_metrics_.total_batches = total_batches;
                    cached_metrics_.train_loss = batch_loss;  // running estimate, overwritten each batch
                }
                if (auto panel = plot_panel.lock()) {
                    CrashRunRecorder::Instance().MarkStage(
                        TrainingTraceStage::UIPlotUpdate, epoch, batch,
                        total_batches, batch_loss, batch_acc);
                    panel->SetBatchProgress(epoch, batch, total_batches, batch_loss);
                    if (!*first_batch_told && exec) {
                        *first_batch_told = true;
                        if (const auto folder = exec->GenerationPreviewDir(); !folder.empty())
                            panel->SetGenerationPreviewFolder(folder);
                        const TrainingRunLive split = exec->GetLiveMetrics();
                        const auto& cfg = exec->GetConfig();
                        if (cfg.loss_type == gui::NodeType::PreferencePairLoss) {
                            preference::Run run;
                            run.device = split.randomness.execution_device;
                            const auto ref = PreferenceReferenceIdentity::FromPlan(exec->CompletedPlan());
                            run.reference = ref.folder;
                            if (run.reference.empty()) run.reference = PreferenceReferenceCheckpoint(cfg);
                            if (run.reference.empty()) run.reference = cfg.initialize_from_checkpoint;
                            const auto beta = cfg.loss_params.find("beta");
                            run.beta = beta == cfg.loss_params.end() ? "0.1" : beta->second;
                            run.learning_rate = cfg.learning_rate;
                            run.batch_size = cfg.batch_size;
                            for (const auto& layer : cfg.layers)
                                run.layers.push_back(layer.name.empty() ? "Layer " + std::to_string(layer.node_id)
                                                                        : layer.name);
                            panel->SetPreferenceRun(std::move(run));
                        }
                        panel->SetRunData(exec->GetConfig().dataset_name, split.train_sample_count,
                                          split.val_sample_count, split.test_sample_count);
                        panel->SetRunNotes(split.try_note, {});
                        // The executor may have started a trace of its own.
                        trace_started_ns_ = TrainingTraceCollector::Instance().RunStartedNs();
                    }

                    // Progressive curve: x = (epoch - 1) + batch / total_batches
                    // gives a smooth 0..N x-axis where each integer is an epoch
                    // boundary. The epoch_callback later writes the official
                    // x=epoch point with the averaged loss + val metrics.
                    if (metrics_sampled && total_batches > 0) {
                        double frac_epoch = static_cast<double>(epoch - 1) +
                                            static_cast<double>(batch) /
                                            static_cast<double>(total_batches);
                        // The point is the mean since the previous one (the
                        // executor's report window), not the epoch's running mean.
                        const TrainingRunLive point = exec ? exec->GetLiveMetrics() : TrainingRunLive{};
                        panel->AddLossPoint(frac_epoch,
                                            static_cast<double>(exec ? point.report_loss : batch_loss));
                        panel->AddLossPartPoint(frac_epoch, point.report_loss_parts);
                        if (!regression_mode && !(exec && UsesTimeToEventTargets(exec->GetConfig())) &&
                            IsAccuracy(exec ? point.report_accuracy : batch_acc)) {
                            panel->AddAccuracyPoint(
                                frac_epoch,
                                static_cast<double>(exec ? point.report_accuracy : batch_acc) * 100.0,
                                -1.0);
                        }
                    }
                }
            };

            // The toolbar says when the run waits for another run's GPU
            exec->SetGpuWaitHooks({[this](const std::string& reason) {
                                       std::lock_guard<std::mutex> lock(metrics_mutex_);
                                       cached_metrics_.waiting_for_gpu = reason;
                                   },
                                   {}});
            try {
                exec->Train(
                    epochs,
                    batch_size,
                    batch_callback,
                    epoch_callback,
                    [&final_metrics](const TrainingMetrics& metrics) {
                        final_metrics = metrics;
                    }
                );
            } catch (const std::exception& error) {
                final_metrics = exec->GetMetrics();
                final_metrics.terminal_status = "failed";
                if (final_metrics.terminal_reason.empty()) {
                    final_metrics.terminal_reason = error.what();
                }
                spdlog::error(
                    "TrainingManager: executor failed without escaping the training thread: {}",
                    error.what());
            } catch (...) {
                final_metrics = exec->GetMetrics();
                final_metrics.terminal_status = "failed";
                if (final_metrics.terminal_reason.empty()) {
                    final_metrics.terminal_reason = "unknown executor exception";
                }
                spdlog::error(
                    "TrainingManager: executor failed with an unknown exception without escaping the training thread");
            }
        }
    }

    // Calculate total training time
    auto training_end_time = std::chrono::steady_clock::now();
    float total_training_time = std::chrono::duration<float>(training_end_time - training_start_time).count();

    // Get final metrics
    const TrainingMetrics executor_metrics =
        exec ? exec->GetMetrics() : StartMetrics(config);
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        // Preflight and setup failures terminate inside TrainingExecutor before
        // the normal completion callback runs. In that case, reconcile the
        // executor's authoritative terminal truth before publishing manager,
        // task, dashboard, callback, and active-model state.
        if (final_metrics.terminal_status.empty() &&
            !executor_metrics.terminal_status.empty()) {
            final_metrics = executor_metrics;
        }
        if (final_metrics.total_epochs == 0) {
            final_metrics.total_epochs = cached_metrics_.total_epochs;
        }
        if (final_metrics.terminal_status.empty() &&
            stop_requested_.load()) {
            final_metrics.terminal_status = "cancelled";
            final_metrics.terminal_reason = "user_cancelled";
            final_metrics.status_message = "Training cancelled";
            final_metrics.is_complete = true;
        }
        if (final_metrics.terminal_status.empty()) {
            final_metrics.terminal_status = "failed";
            final_metrics.terminal_reason = "Executor returned without a terminal result";
        }
        if (final_metrics.terminal_status == "failed") {
            final_metrics.is_complete = true;
            final_metrics.status_message = "Training failed: " + final_metrics.terminal_reason;
        }
        final_metrics.is_training = false;
        final_metrics.is_paused = false;
        cached_metrics_ = final_metrics;
    }

    // Make errors and stops before Train have no executor to close the trace.
    // The collector checks identity and active state under the same lock.
    TrainingTraceCollector::Instance().RecordTerminalEvent(
        final_metrics.terminal_status, final_metrics.terminal_reason,
        final_metrics.current_epoch, final_metrics.train_loss, final_metrics.train_accuracy,
        trace_started_ns_);

    // A range test leaves the Dashboard's runs and the trained model alone;
    // one whose run could not be made still records its outcome (the failure).
    const bool range_test = (exec ? exec->GetConfig() : config).learning_rate_range.enabled;

    // Update plot panel with completion status
    if (auto panel = range_test ? nullptr : plot_panel.lock()) {
        std::string run_id =
            "training-task-" + std::to_string(current_task_id_.load());
        // The run's configuration; the compiled one when it was never made.
        TrainingConfiguration completed_config = config;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (current_executor_) {
                completed_config = current_executor_->GetConfig();
            }
        }
        const std::string run_status = final_metrics.terminal_status.empty()
            ? (stop_requested_.load() ? "stopped" : "complete")
            : final_metrics.terminal_status;
        auto record = MakeTrainingRunComparisonRecord(
            run_id,
            completed_config,
            final_metrics,
            total_training_time,
            final_metrics.checkpoint_used,
            run_status);
        // The Runs card's time and device: when it ended (local) and where
        // its trace says it ran.
        {
            const std::time_t ended = std::time(nullptr);
            std::tm local{};
#ifdef _WIN32
            localtime_s(&local, &ended);
#else
            localtime_r(&ended, &local);
#endif
            char hhmm[8] = {};
            std::strftime(hhmm, sizeof(hhmm), "%H:%M", &local);
            record.finished_at = hhmm;
            // Another run (an RL run) may have started its own trace since.
            const auto trace = TrainingTraceCollector::LatestDeviceTrace();
            if (trace_started_ns_ != 0 && TrainingTraceCollector::Instance().RunStartedNs() == trace_started_ns_) {
                record.device_backend = trace.effective_backend;
                record.device_name = trace.effective_device_name;
                record.device_fallback = trace.selection_fallback_applied;
            }
        }
        panel->AddRunComparisonRecord(record);
        panel->SetTrainingComplete(total_training_time, final_metrics);
    }

    // Cleanup
    const bool cancelled =
        stop_requested_.load() ||
        final_metrics.terminal_status == "cancelled";
    const bool failed = final_metrics.terminal_status == "failed";
    const bool success = !cancelled && !failed;
    // Keep admission closed until callbacks and owned cleanup finish.

    // Deactivate node editor animation
    if (node_editor_callback) {
        node_editor_callback(false);
    }

    // Notify end callback
    if (on_training_end_) {
        on_training_end_(success, final_metrics);
    }

    // Persist any placement evidence this run recorded (runtime GPU
    // fallbacks) so the next compile — including in a future session —
    // routes around the observed device/shape keys. Runs on the training
    // worker thread; the store snapshot is mutex-guarded.

    // Preserve trained model for export before clearing executor
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (range_test) {
            RangeTestOutcome outcome;
            outcome.serial = last_range_test_.serial + 1;
            outcome.points = final_metrics.range_points.empty() ? executor_metrics.range_points
                                                                : final_metrics.range_points;
            outcome.stop_reason = final_metrics.range_stop_reason.empty() ? executor_metrics.range_stop_reason
                                                                          : final_metrics.range_stop_reason;
            if (failed) outcome.failure = final_metrics.terminal_reason;
            // The run says so (TOFIX242 2.2e): a finished test completes; it
            // ended as "cancelled" and the stop reason told them apart.
            outcome.cancelled = final_metrics.terminal_status == "cancelled";
            last_range_test_ = std::move(outcome);
            spdlog::info("TrainingManager: learning rate range test finished with {} steps ({})",
                         last_range_test_.points.size(),
                         last_range_test_.stop_reason.empty() ? "stopped" : last_range_test_.stop_reason);
        } else if (current_executor_ && (success || cancelled)) {
            // Transfer ownership of model and optimizer for later export
            auto metrics = std::make_shared<TrainingMetrics>(final_metrics);
            auto info = std::make_shared<ActiveModelInfo>();
            info->origin = ActiveModelOrigin::TrainedInSession;
            info->serial = ++model_serial_;
            // Training worker thread: its active backend holds the weights.
            info->model_device = CurrentThreadModelDevice();
            info->checkpoint_path = final_metrics.checkpoint_used;
            if (info->checkpoint_path.empty()) info->best_checkpoint_kept = final_metrics.best_checkpoint;
            const auto& completed_config = current_executor_->GetConfig();
            info->evaluation_config = completed_config;
            if (completed_config.loss_type == gui::NodeType::PreferencePairLoss)
                PreferenceReferenceIdentity::FromPlan(current_executor_->CompletedPlan())
                    .AttachForTesting(*info->evaluation_config);
            info->graph_fingerprint = completed_config.graph_fingerprint;
            info->label_policy = current_executor_->GetLabelPolicy();
            info->effective_dataset_name =
                completed_config.dataset_name;
            info->effective_label_column =
                completed_config.dataset_roles.train.label_column.empty()
                    ? completed_config.target.primary_column
                    : completed_config.dataset_roles.train.label_column;
            if (success && info->model_device && run_checkpoints && run_checkpoints->live &&
                run_checkpoints->resume_from.empty() && !config.embedding_output && !config.generation_preview.enabled &&
                !config.learning_rate_range.enabled && !config.HasFields() &&
                config.loss_type != gui::NodeType::PreferencePairLoss &&
                !recipe.replay_inputs.empty()) {
                const auto id = run_checkpoints->live->Read().run;
                if (!id.empty()) replay_recipe_ = std::make_shared<ReplayRecipe>(
                    ReplayRecipe{id, recipe, config, recorded && !recorded->dataset_manifest_json.empty() ? *recorded : run_checkpoints->identity,
                                 *info->model_device, std::move(original_files)});
            }
            // Replay may need a copy of the identity above. Transfer the run's
            // document only after that copy, under the same lock as its weights.
            if (run_checkpoints && !run_checkpoints->identity.graph_json.empty()) {
                info->export_graph = std::make_shared<const ModelExportGraph>(ModelExportGraph{
                    std::move(run_checkpoints->identity.graph_json), std::move(run_checkpoints->graph_path),
                    run_checkpoints->graph_hash});
            }
            last_trained_model_ = current_executor_->ReleaseModel();
            last_optimizer_ = current_executor_->ReleaseOptimizer();
            last_metrics_ = std::move(metrics);
            active_model_info_ = std::move(info);
            spdlog::info("TrainingManager: Preserved trained model for export (success={}, stopped={})",
                         success, stop_requested_.load());
        }
        current_executor_.reset();
    }

    if (success) {
        const auto scores = TrainingTraceCollector::Instance().Scores();
        if (TrainMeasuredOnly(final_metrics.measure) && scores.kind != RunMetric::Concordance) {
            // A measure of whole parts has no Train value: the loss then.
            const std::string train = final_metrics.measure->has_train_value
                ? MeasureMidName(*final_metrics.measure) + ": " + MeasureWords(*final_metrics.measure, final_metrics.train_measure)
                : fmt::format("loss: {:.4f}", final_metrics.train_loss);
            spdlog::info("TrainingManager: Training completed at epoch {}. Final {}", final_metrics.last_executed_epoch, train);
        } else if (scores.train.epoch && TrainingTraceCollector::Instance().RunStartedNs() == trace_started_ns_) {
            const auto validation = scores.validation.epoch == scores.train.epoch
                ? ScoreText(scores.kind, scores.validation) : std::string("skipped");
            spdlog::info("TrainingManager: Training completed at epoch {}. Final train {}. Validation {}.",
                         scores.train.epoch, ScoreText(scores.kind, scores.train), validation);
        } else {
            spdlog::info("TrainingManager: Training completed at epoch {}", final_metrics.last_executed_epoch);
        }
    } else {
        spdlog::info("TrainingManager: Training stopped");
    }

    result->status = final_metrics.terminal_status;
    result->message = BuildTrainingTaskTerminalMessage(final_metrics);
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        result->done = true;
        current_task_id_.store(0);
        // The next start may join us while holding mutex_. No callbacks, manager
        // access or cleanup requiring that mutex may follow this publication.
        is_training_.store(false);
    }
    result->ready.notify_one();
}

std::string TrainingManager::SetActiveModelDecision(const ModelDecision& decision) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!last_trained_model_ || !active_model_info_->evaluation_config) return "There is no trained model in use.";
    auto info = std::make_shared<ActiveModelInfo>(*active_model_info_);
    info->evaluation_config->decision = decision;
    active_model_info_ = std::move(info);
    if (active_model_info_->checkpoint_path.empty()) return "";
    const std::string written = WriteCheckpointDecision(active_model_info_->checkpoint_path,
                                                        decision.Empty() ? std::string() : ModelDecisionToJson(decision));
    return written.empty() ? "" : "Kept for this session; the checkpoint could not be updated: " + written;
}

TrainingManager::RangeTestOutcome TrainingManager::GetLastRangeTest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_range_test_;
}

void TrainingManager::ClearTrainedModel() {
    std::lock_guard<std::mutex> lock(mutex_);
    last_trained_model_.reset();
    last_optimizer_.reset();
    last_metrics_ = std::make_shared<TrainingMetrics>();
    active_model_info_ = std::make_shared<ActiveModelInfo>();
    spdlog::info("TrainingManager: Cleared preserved trained model");
}

} // namespace cyxwiz
