#pragma once

#include "training_executor.h"
#include "training_checkpoint.h"
#include "graph_compiler.h"
#include "data_registry.h"
#include "async_task_manager.h"
#include <atomic>
#include <mutex>
#include <memory>
#include <functional>
#include <string>
#include <thread>
#include <optional>
#include <filesystem>
#include <cyxwiz/device.h>

namespace cyxwiz {

class TrainingPlotPanel;
struct TrainedRun;
struct TrainingRecipe;
struct StudioRestart;
struct ReplayDifference;

enum class ActiveModelOrigin {
    None,
    TrainedInSession,
    LoadedCheckpoint
};

// The editor document used to build the model. Keep its name and debugger
// revision with the weights even if the editor switches to a different graph.
struct ModelExportGraph {
    std::string json;
    std::string path;
    uint64_t hash = 0;
};

struct ActiveModelInfo {
    std::optional<TrainingConfiguration> evaluation_config;
    ActiveModelOrigin origin = ActiveModelOrigin::None;
    std::string checkpoint_path;
    // The best checkpoint a stopped run left on disk: the model in use is its
    // state at the stop, not this one. "" when checkpoint_path is the model's.
    std::string best_checkpoint_kept;
    // The graph the model belongs to (ModelGraphFingerprint, graph_fingerprint.h):
    // the open graph's at a checkpoint load, the trained graph's at the end
    // of training; "" when not known.
    std::string graph_fingerprint;
    // Grows each time a model becomes active (a training run ends, a
    // checkpoint loads): a plot or a test result made for another model is
    // out of date. 0: no model.
    uint64_t serial = 0;
    // The prepared dataset actually consumed by training. This can differ
    // from the raw DataInput registry name when graph preprocessing was
    // materialized (windowing, partitioning, scaling, encoding, ...).
    std::string effective_dataset_name;
    std::string effective_label_column;
    CheckpointMetadata checkpoint_metadata;
    // Backend and device that hold the model's weights. ArrayFire arrays
    // belong to the backend that created them and the active backend is
    // per thread, so work on another thread (export) must switch to this
    // first. Empty when unknown.
    std::optional<ProcessDeviceSelection> model_device;
    // The trained run's label policy (TOFIX242 2.4e, owner Q16 / Q17): kept
    // for a model trained in this session and read from a loaded checkpoint
    // v2 (null: the run read no class label), so Run Test reads its classes
    // and class weights. A checkpoint of format 1.0 keeps none: Run Test
    // rebuilds it from the training data's Train rows.
    std::shared_ptr<const LabelPolicy> label_policy;
    // A loaded checkpoint v2's Train role transform (TOFIX242 2.6c): Run
    // Test refuses a graph that reads the rows otherwise.
    std::optional<RoleTransform> trained_role_transform;
    std::shared_ptr<const ModelExportGraph> export_graph;
};

// The run that Run Test tests the model with: its configuration and what it
// fitted, and its classes, none when it read no class label. Nullopt for a
// checkpoint of format 1.0, which keeps no run.
std::optional<TrainedRun> TrainedRunOf(const ActiveModelInfo& info);

// One read under the manager lock. Metadata is always present, even with no model.
// Replacing a model or editing its decision leaves earlier readers' metadata intact.
struct ActiveModelSnapshot {
    std::shared_ptr<IExecutableModel> model;
    std::shared_ptr<const ActiveModelInfo> info;
    std::shared_ptr<const Optimizer> optimizer;
    std::shared_ptr<const TrainingMetrics> metrics;
};

struct CheckpointEvaluationLoadResult {
    bool success = false;
    std::string error_message;
    std::string resolved_checkpoint_path;
    CheckpointMetadata metadata;
};

// The graph's model with a checkpoint's weights, built on the selected device
// (on the calling thread) and touching nothing else: the session's active
// model stays as it is. A training-run folder means its best/ checkpoint.
// Used by LoadCheckpointForEvaluation and by the Data Loader's "Try now".
struct CheckpointModel {
    std::unique_ptr<IExecutableModel> model;
    TrainingConfiguration prepared;  // The config with the frozen sequence vocabulary.
    std::string resolved_checkpoint_path;
    CheckpointMetadata metadata;
    std::string error_message;       // Empty when the model is ready.
    // The tokenizer came from the checkpoint (TOFIX159), not the training data.
    bool tokenizer_from_checkpoint = false;
    // The checkpoint's format (2, or 1 for format 1.0) and, in format 2, the
    // run's label policy and Train role transform (preparation.json).
    int format = 2;
    std::shared_ptr<const LabelPolicy> label_policy;
    std::optional<RoleTransform> role_transform;
};
CheckpointModel BuildModelFromCheckpoint(const TrainingConfiguration& config,
                                         std::shared_ptr<ArrowDataset> dataset,
                                         const std::string& checkpoint_path,
                                         const std::function<bool()>& cancel_requested);

/**
 * TrainingManager - Centralized manager for ML training sessions
 *
 * This singleton ensures only one training session runs at a time.
 * All training uses the compiled node graph configuration.
 * Integrates with the async task system to show training progress in the Tasks panel.
 */
class TrainingManager {
public:
    // Singleton access
    static TrainingManager& Instance();

    // Check if training is currently active
    bool IsTrainingActive() const { return is_training_.load() || replaying_.load(); }
    bool CanReplay(const std::string& run) const;
    std::string VerifyReplay(const std::string& run, const std::filesystem::path& from,
                             const std::filesystem::path& target, const std::function<bool()>& cancelled,
                             const StudioRestart* restart = nullptr, ReplayDifference* difference = nullptr);

    // Get the current training task ID (0 if none)
    uint64_t GetCurrentTaskId() const { return current_task_id_.load(); }

    // The run's whole record so far (thread-safe): while it trains, with the
    // series the executor keeps (Health, learning rates, range points). It
    // copies every series: not per frame.
    TrainingMetrics GetCurrentMetrics() const;
    // Counters, current values and the outcome, without the series (TOFIX242
    // 2.2d): per frame.
    TrainingRunLive GetLiveMetrics() const;
    // While a run trains, a series' entries from `from` on (append-only; empty
    // between runs): a view keeps its copy and asks for what is new.
    std::vector<EpochHealth> HealthEpochsSince(size_t from) const;
    std::vector<LearningRateRangePoint> RangePointsSince(size_t from) const;
    // Why the run waits for another training run's GPU, while it does ("" otherwise)
    std::string WaitingForGpu() const;

    /**
     * Start a training run from a recipe (training_recipe.h): how the run's
     * data is read, the same for a search's trials. The recipe builds the run
     * (its batchers) on the training thread, not the caller's (TOFIX242
     * 2.3d): a build that fails ends the run as failed, with the reason, as a
     * training failure does. False, with the reason logged, when already
     * training or there is no recipe.
     */
    bool StartTrainingRecipe(
        const TrainingRecipe& recipe,
        TrainingConfiguration config,
        int epochs,
        int batch_size,
        std::weak_ptr<TrainingPlotPanel> plot_panel = {},
        std::function<void(bool)> node_editor_callback = nullptr
    );

    /**
     * Stop the current training session
     */
    void StopTraining();

    // Stop, first keeping a resume checkpoint where the run stops (any
    // batch; after an epoch's last batch the whole epoch). Only for a run
    // that keeps resume checkpoints (RunKeepsCheckpoints); else a plain stop.
    void StopTrainingWithCheckpoint();
    // The run in progress keeps resume checkpoints (its Data Loader's Keep
    // resume checkpoints is above 0).
    bool RunKeepsCheckpoints() const { return is_training_.load() && run_keeps_checkpoints_.load(); }

    /**
     * Wait for the training worker to exit after StopTraining().
     * Intended for shutdown/lifetime-sensitive paths before UI objects owned by
     * the worker callbacks are destroyed.
     */
    void WaitForTrainingStop();

    /**
     * Pause the current training session
     */
    void PauseTraining();

    /**
     * Resume a paused training session
     */
    void ResumeTraining();

    /**
     * Check if training is paused
     */
    bool IsPaused() const;

    // Callbacks for training events
    using TrainingStartCallback = std::function<void(const std::string& description)>;
    using TrainingEndCallback = std::function<void(bool success, const TrainingMetrics& metrics)>;
    using ProgressCallback = std::function<void(int epoch, float loss, float accuracy)>;

    void SetOnTrainingStart(TrainingStartCallback callback) { on_training_start_ = callback; }
    // Layer snapshots for the next training started (TOFIX178 6.1c); nullopt
    // turns them off. Set before each start: a start takes and clears it.
    void SetNextLayerSnapshots(std::optional<TrainingExecutor::LayerSnapshotSchedule> schedule) {
        std::lock_guard<std::mutex> lock(next_layer_snapshots_mutex_);
        next_layer_snapshots_ = std::move(schedule);
    }
    // The next training started from the Engine's graph (TOFIX242 2.6h):
    // who the run is (its graph and data files, recorded in its checkpoints
    // and compared by a resume), how many resume checkpoints it keeps (0:
    // none; one is written at each epoch end, and one inside an epoch every
    // `every_minutes`) and, to continue a run, the resume checkpoint it starts
    // from. Set before each start: a start takes
    // and clears it; nullopt (a cross-validation, a search) writes none.
    struct RunCheckpointPlan {
        std::string studio_graph;
        std::shared_ptr<StudioLiveDebug> live;
        RunIdentity identity;
        int keep = 0;
        int every_minutes = 0;
        std::filesystem::path resume_from;
        // The document itself is already captured in identity.graph_json.
        std::string graph_path;
        uint64_t graph_hash = 0;
    };
    void SetNextRunCheckpoints(std::optional<RunCheckpointPlan> plan) {
        std::lock_guard<std::mutex> lock(next_layer_snapshots_mutex_);
        next_run_checkpoints_ = std::move(plan);
    }
    void SetOnTrainingEnd(TrainingEndCallback callback) { on_training_end_ = callback; }
    void SetOnProgress(ProgressCallback callback) { on_progress_ = callback; }

    /**
     * Get the last trained model (preserved after training completes)
     * @return Pointer to the trained model, or nullptr if no training has completed
     */
    // The layer stack of the last trained model, for Save / Export; nullptr
    // when none or when it is a graph with branches (TOFIX157).
    SequentialModel* GetLastTrainedModel() {
        return last_trained_model_ ? last_trained_model_->AsSequentialModel() : nullptr;
    }

    /** Shared ownership for asynchronous test consumers: sequential or a graph. */
    std::shared_ptr<IExecutableModel> GetActiveModel() const;
    // The active model as a layer stack (language-model generation),
    // sharing its ownership; nullptr for a graph with branches.
    std::shared_ptr<SequentialModel> GetActiveSequentialModel() const;

    ActiveModelSnapshot GetActiveModelSnapshot() const;
    ActiveModelInfo GetActiveModelInfo() const;

    // The last learning rate range test (a run with
    // config.learning_rate_range): its points and why it stopped. A range
    // test keeps the trained model in use; `serial` grows with each one.
    struct RangeTestOutcome {
        uint64_t serial = 0;
        std::vector<LearningRateRangePoint> points;
        std::string stop_reason;
        std::string failure;  // why the run failed, when it did
        bool cancelled = false;  // stopped by the user before the test ended
    };
    RangeTestOutcome GetLastRangeTest() const;

    // Keeps a threshold / calibration with the trained model in use (Results
    // > Test, TOFIX129 D11): Test applies it, its checkpoint's metadata.json
    // and an export carry it. An empty decision forgets it. "" when kept,
    // else why not.
    std::string SetActiveModelDecision(const ModelDecision& decision);

    /**
     * Check if there is a trained model available
     */
    bool HasTrainedModel() const;

    /**
     * Build the active graph model, validate a local checkpoint against it,
     * and atomically install the loaded model for Test/Export use.
     * @param dataset The graph's prepared training dataset (the caller resolves
     *        it; causal-LM graphs take their frozen vocabulary from it).
     */
    CheckpointEvaluationLoadResult LoadCheckpointForEvaluation(
        const TrainingConfiguration& config,
        std::shared_ptr<ArrowDataset> dataset,
        const std::string& checkpoint_path,
        const std::string& graph_fingerprint = "",
        std::function<bool()> cancel_requested = {},
        std::shared_ptr<const ModelExportGraph> export_graph = {});

    /**
     * Clear the preserved model (e.g., when starting a new project)
     */
    void ClearTrainedModel();

private:
    TrainingManager() = default;
    ~TrainingManager();

    TrainingManager(const TrainingManager&) = delete;
    TrainingManager& operator=(const TrainingManager&) = delete;

    void RequestTrainingStop(bool keep_checkpoint);
    struct ProgressTask;

    // The training thread: makes the run from the recipe (its batchers built
    // here, TOFIX242 2.3d), then trains it. A make that fails ends the run as
    // a failed training does (terminal status, Tasks panel, Dashboard, end
    // callback).
    void TrainingThreadFunc(
        std::shared_ptr<ProgressTask> result,
        TrainingRecipe recipe,
        TrainingConfiguration config,
        std::optional<TrainingExecutor::LayerSnapshotSchedule> layer_snapshots,
        std::optional<RunCheckpointPlan> run_checkpoints,
        int epochs,
        int batch_size,
        std::weak_ptr<TrainingPlotPanel> plot_panel,
        std::function<void(bool)> node_editor_callback
    );

    /**
     * The start's common plumbing: is_training_ + stop_requested_ state,
     * node-editor animation, plot-panel reset, async task registration (Tasks
     * panel progress), on_training_start_ callback, and spawning the training
     * thread, which makes the run from `recipe`.
     *
     * Caller contract: must have already checked !is_training_.load() and
     * acquired mutex_. The recipe's task_name labels the AsyncTaskManager
     * entry shown in the Tasks panel (e.g. "Training Model (Arrow)"); its
     * start_message is handed to on_training_start_.
     *
     * Returns true: the training thread has been started.
     */
    bool StartTrainingCommon(
        const TrainingRecipe& recipe,
        TrainingConfiguration config,
        int epochs,
        int batch_size,
        std::weak_ptr<TrainingPlotPanel> plot_panel,
        std::function<void(bool)> node_editor_callback
    );

    struct ReplayRecipe;
    std::shared_ptr<const ReplayRecipe> replay_recipe_;
    std::atomic<bool> replaying_{false};
    std::atomic<bool> is_training_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> stop_with_checkpoint_requested_{false};
    std::atomic<bool> run_keeps_checkpoints_{false};
    std::atomic<uint64_t> current_task_id_{0};
    // This run's execution trace, by its start (taken when the run starts and
    // again at its first batch; the executor renames the trace but keeps its
    // start): the Runs table takes the device from it only while it is still
    // this run's, also for a run that ends before its first batch.
    long long trace_started_ns_ = 0;

    mutable std::mutex mutex_;
    std::unique_ptr<TrainingExecutor> current_executor_;
    std::unique_ptr<std::thread> training_thread_;

    // Cached metrics for thread-safe access
    mutable std::mutex metrics_mutex_;
    TrainingMetrics cached_metrics_;

    // Callbacks
    TrainingStartCallback on_training_start_;
    std::mutex next_layer_snapshots_mutex_;
    std::optional<TrainingExecutor::LayerSnapshotSchedule> next_layer_snapshots_;
    std::optional<RunCheckpointPlan> next_run_checkpoints_;  // guarded by next_layer_snapshots_mutex_
    TrainingEndCallback on_training_end_;
    ProgressCallback on_progress_;

    // Preserved model after training (Test; Save / Export when sequential)
    std::shared_ptr<IExecutableModel> last_trained_model_;
    std::shared_ptr<const Optimizer> last_optimizer_;
    std::shared_ptr<const TrainingMetrics> last_metrics_ = std::make_shared<TrainingMetrics>();
    RangeTestOutcome last_range_test_;  // guarded by mutex_
    std::shared_ptr<const ActiveModelInfo> active_model_info_ = std::make_shared<ActiveModelInfo>();
    std::atomic<uint64_t> model_serial_{0};  // the last ActiveModelInfo::serial given
};

} // namespace cyxwiz
