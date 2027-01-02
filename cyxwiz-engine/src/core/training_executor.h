#pragma once

#include "compute_path_part.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "layer_capture.h"
#include "layer_capture_store.h"
#include "training_health.h"
#include "metric_learning_metrics.h"
#include "pair_scores.h"
#include "dataset_batcher.h"  // Includes ArrowDatasetBatcher + IBatcher
#include "parquet_arrow_batcher.h"
#include "parquet_backed_dataset.h"
#include "data_registry.h"
#include "missing_columns.h"
#include "arrow_dataset.h"
#include "training_scheduler_controller.h"
#include "training_randomness.h"
#include "training_checkpoint.h"
#include "run_limit.h"
#include "run_measure.h"
#include "run_notes.h"
#include "learned_numbers.h"
#include <cyxwiz/tensor.h>
#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/loss.h>
#include <cmath>
#include <functional>
#include <atomic>
#include <mutex>
#include <memory>
#include <optional>
#include <thread>
#include <chrono>
#include <utility>

namespace cyxwiz {

class StudioLiveDebug;
class TrainingGenerationPreview;
struct GenerationPreviewPoint;
struct MetricEvaluation;

inline bool UsesRegressionMetrics(const TrainingConfiguration& config) {
    return UsesContinuousTargetMetrics(config);
}

// The Data Split a run with `config` records in its checkpoints (Run Test
// splits again from it): with a group column, not by class.
CheckpointDataSplit RecordedDataSplit(const TrainingConfiguration& config);

// Which pass a run is in: training batches, or scoring the validation or
// test part (the canvas shows the data going forward only).
enum class TrainingRunPass { Train, Validation, Test };

// A training run's state as it goes (TOFIX242 2.2d, TRN-17): counters,
// current values and the outcome. Small: the loop reads it per batch and the
// GUI per frame (GetLiveMetrics), without the series.
struct TrainingRunLive {
    TrainingRandomness randomness;
    // Current progress
    int current_epoch = 0;
    // Run-history truth. This is never rewritten when an earlier checkpoint
    // is restored into the active model after training.
    int last_executed_epoch = 0;
    int total_epochs = 0;
    int current_batch = 0;
    int total_batches = 0;
    int optimizer_step_count = 0;
    int scheduler_step_count = 0;
    double learning_rate = 0.0;
    std::string range_stop_reason;  // why a learning rate range test stopped, once it has
    float grad_norm = 0.0f;  // global gradient norm before clipping (grad_clip_norm > 0)
    size_t train_sample_count = 0;
    size_t val_sample_count = 0;
    size_t test_sample_count = 0;

    // Training metrics
    float train_loss = 0.0f;
    float train_accuracy = 0.0f;
    // The latest Dashboard point (TOFIX178 1.8i): the mean over the batches
    // since the previous point (ReportWindow), not since the epoch began.
    float report_loss = 0.0f;
    float report_accuracy = 0.0f;
    float train_mae = 0.0f;
    float train_rmse = 0.0f;

    // A graph with several losses (TOFIX251 251.15): each loss's own value
    // (not times its weight), in the losses' order; empty with one loss. The
    // epoch's training so far, the latest Dashboard point (its window) and
    // the latest validation.
    std::vector<float> train_loss_parts;
    std::vector<float> report_loss_parts;
    std::vector<float> val_loss_parts;

    // The last epoch whose validation pass ran (a run whose Validation classes
    // are not in Train validates by its measure and has no val_loss).
    int last_validated_epoch = 0;
    // The Angular Margin Losses' margin in the current epoch, as the log shows
    // it ("0.20"); empty without one.
    std::string angular_margin;

    // Validation metrics
    float val_loss = 0.0f;
    float val_accuracy = 0.0f;
    float val_mae = 0.0f;
    float val_rmse = 0.0f;
    bool has_validation_metrics = false;

    // Held-out test metrics, populated after training when a test split exists.
    // test_loss is NaN when the Test classes are not in Train
    // (MeasuresHeldOutClasses): test_measure is the test then.
    float test_loss = 0.0f;
    float test_accuracy = 0.0f;
    float test_mae = 0.0f;
    float test_rmse = 0.0f;
    bool has_test_metrics = false;

    // Pair / Retrieval Metrics nodes (TOFIX140 A5): the latest validated
    // epoch's, and the held-out test rows' after training.
    std::optional<PairMetricResult> val_pair_metrics;
    std::optional<RetrievalMetricResult> val_retrieval_metrics;
    std::optional<PairMetricResult> test_pair_metrics;
    std::optional<RetrievalMetricResult> test_retrieval_metrics;
    // Pair Metrics over every pair: the held-out test rows' scores.
    std::optional<PairScores> test_pair_scores;
    // Embedding Output: the file written after training and its row count.
    std::string embedding_output_file;
    size_t embedding_output_rows = 0;

    // Active-model provenance after training. Run-history fields above remain
    // about executed work; restored checkpoint state is reported separately.
    std::string checkpoint_used;
    // The best checkpoint the run left on disk, also when a stop skipped its restore.
    std::string best_checkpoint;
    int restored_checkpoint_epoch = 0;
    int restored_checkpoint_step = 0;
    // The restored best's own validation figures (val_loss / val_accuracy
    // above stay the last epoch's).
    float restored_checkpoint_val_loss = 0.0f;
    float restored_checkpoint_val_accuracy = 0.0f;
    std::string active_model_provenance;

    // Token-level sequence tagging metrics. For sequence training,
    // train_accuracy/val_accuracy also mirror token accuracy so existing
    // dashboards and callbacks keep working.
    float train_token_accuracy = 0.0f;
    float val_token_accuracy = 0.0f;
    float train_entity_f1 = 0.0f;
    float val_entity_f1 = 0.0f;
    float test_token_accuracy = 0.0f;
    float test_entity_f1 = 0.0f;
    size_t train_token_count = 0;
    size_t val_token_count = 0;
    size_t test_token_count = 0;
    // Preference Loss (DPO): the pass's mean margin (how much more the model
    // prefers the chosen answer than the reference does, summed over the
    // answer's tokens) and reward accuracy (the share of pairs with a margin
    // above 0). Set only when the run trains with that loss.
    bool preference_metrics = false;
    float train_margin = 0.0f;
    float val_margin = 0.0f;
    float test_margin = 0.0f;
    float train_reward_accuracy = 0.0f;
    float val_reward_accuracy = 0.0f;
    float test_reward_accuracy = 0.0f;
    // The run's own measure beside its loss (run_measure.h: a time-to-event
    // run's C-index); null: none. Its value over the epoch's training rows
    // (each scored as its batch trained, as train accuracy is), the latest
    // validation pass and, after training, the held-out test. The best
    // validation value so far and its epoch when the measure judges the run.
    std::shared_ptr<const RunMeasure> measure;
    RunMeasureValue train_measure;
    RunMeasureValue val_measure;
    RunMeasureValue test_measure;
    std::optional<float> best_val_measure;
    int best_measure_epoch = 0;
    std::shared_ptr<const RunMeasureTable> best_measure_table;  // the best epoch's, when the measure has one
    // The best epoch so far of a run its validation loss judges (every other
    // validated run); 0: none yet.
    int best_loss_epoch = 0;

    // Timing
    float epoch_time_seconds = 0.0f;   // the epoch's training and validation
    float samples_per_second = 0.0f;   // over the training pass alone (TOFIX242 2.2e)
    int64_t samples_trained = 0;       // by this run: its batches' sizes summed
    // The share of the latest epoch's training pass spent waiting for its
    // batches, 0 to 1 (below 0: no epoch yet). In words: DataWaitWords.
    float data_wait_share = -1.0f;
    LoaderSample last_batch_made;      // how the epoch's last batch was made
    std::string try_note;              // why the scores are not the model's (TryRunNote); empty for a whole run

    // State
    bool is_training = false;
    bool is_paused = false;
    bool is_complete = false;
    TrainingRunPass pass = TrainingRunPass::Train;
    std::string status_message;
    std::string waiting_for_gpu;  // why, while the run waits for another run's GPU (else empty)
    // The run's compute path record in one line, once the run has ended
    // (compute_path_record.h), and whether a part left its expected path
    std::string compute_path;
    bool compute_path_off_expected = false;
    std::string terminal_status;
    std::string terminal_reason;
    // A run refused for missing values: the columns and counts, so the
    // Dashboard can offer the fix (empty otherwise).
    std::vector<MissingColumn> missing_columns;
    int64_t missing_values_total_rows = -1;
    std::string missing_values_supplied_role;  // "Validation" / "Test": a supplied input refused (fix its file)

    // Resume checkpoints (TOFIX118 P4e).
    std::string last_resume_checkpoint;  // newest complete one written by this run
    std::string initialized_from;        // warm-start checkpoint or weights file (model weights only)
    int resumed_after_epoch = 0;         // > 0: this run continued a checkpoint
    bool resume_exact = false;           // seeds and data order replay exactly
    std::string resume_not_exact_reason;  // why not, when it is not
};

// A training run's series: append-only, one entry an epoch (losses, metrics,
// health) or a step (learning rates, range points). A reader takes the new
// entries by range while the run goes.
struct TrainingRunSeries {
    // A learning rate range test (config.learning_rate_range): every step's
    // rate, loss and smoothed loss so far.
    std::vector<LearningRateRangePoint> range_points;
    // Weights, gradients and dead units once an epoch (the Model window's Health).
    TrainingHealth health;
    // History (for plotting)
    std::vector<float> loss_history;
    std::vector<float> accuracy_history;
    std::vector<float> mae_history;
    std::vector<float> rmse_history;
    std::vector<int> validated_epochs;  // each epoch that validated: the numbers of the val_ series' values
    std::vector<float> val_loss_history;
    std::vector<float> val_accuracy_history;
    std::vector<float> val_mae_history;
    std::vector<float> val_rmse_history;
    // The run's measure an epoch (validation: an epoch that validated), NaN
    // when a pass had nothing to measure; empty without a measure.
    std::vector<float> measure_history;
    std::vector<float> val_measure_history;
    // The scale and bias a Paired Embeddings learns; empty for other models.
    std::vector<LearnedNumber> learned;
    // Preference Loss (DPO): one entry an epoch (validation: an epoch that
    // validated); empty for any other loss.
    std::vector<float> margin_history;
    std::vector<float> reward_accuracy_history;
    std::vector<float> val_margin_history;
    std::vector<float> val_reward_accuracy_history;
    // Post-step learning rates, one entry per scheduler advance. The initial
    // rate is reported separately by learning_rate before the first advance.
    std::vector<double> learning_rate_history;
    // A graph with several losses: each loss's histories, in the losses'
    // order (a resumed run's earlier epochs included); empty with one.
    std::vector<LossPartHistory> loss_histories;
};

// A run's whole record: what a finished run reports, and what a checkpoint
// keeps. Copying it copies every series: not per batch or per frame.
struct TrainingMetrics : TrainingRunLive, TrainingRunSeries {};

// One evaluation pass (validation or test) of any kind of data.
struct ObjectiveEvaluationMetrics {
    float loss = 0.0f;
    float accuracy = 0.0f;  // decisions, or a sequence pass's tokens
    float mae = 0.0f;
    float rmse = 0.0f;
    float entity_f1 = 0.0f;   // token tagging
    size_t token_count = 0;   // a sequence pass's scored tokens
    size_t batches = 0;
    // A graph with several losses: each loss's own value, in the losses'
    // order (`loss` is their total); empty with one.
    std::vector<float> losses;
    PreferenceMarginTotals margins;  // a preference (DPO) pass's pairs
    std::optional<RunMeasureValue> measure;  // the run's measure over this pass
};

// One batch as the training and evaluation loops see it, and one pass's
// batches from a row or a sequence batcher (TOFIX242 2.2c; training_pass.h).
struct TrainingStepInput;
class TrainingPassBatches;
class PreferenceScoreCache;
class RunObjective;
struct TriedRows;

// An epoch's validation loss, as the callbacks and hooks below get it, is of
// an epoch that validated: NaN when validation skipped it (a loss in dB is
// below 0, so no number says "none").
inline bool EpochValidated(float val_loss) { return !std::isnan(val_loss); }

// The metrics a run starts with: no accuracy from the start when it will
// count none, so no record of a run that ends early holds one.
inline TrainingMetrics StartMetrics(const TrainingConfiguration& config) {
    TrainingMetrics m;
    if (TrainMeasuredOnly(RunMeasureOf(config)))
        m.train_accuracy = m.report_accuracy = m.val_accuracy = m.test_accuracy = kNoAccuracy;
    m.try_note = TryRunNote(config.loader);
    return m;
}

/**
 * Callback types for training progress
 */
using BatchCallback = std::function<void(int epoch, int batch, int total_batches,
                                           float loss, float accuracy)>;
using EpochCallback = std::function<void(int epoch, float train_loss, float train_acc,
                                          float val_loss, float val_acc, float epoch_time)>;
using TrainingCompleteCallback = std::function<void(const TrainingMetrics& final_metrics)>;

/**
 * A run's batchers by semantic role: Train, Dev and Test. A role carries its
 * iteration phase because a supplied Dev/Test dataset is consumed in full,
 * while one source can expose derived partitions by switching the same
 * batcher between phases. Without a Dev batcher, validation reads the Train
 * batcher in its Val phase.
 */
struct RoleBatchers {
    std::shared_ptr<IBatcher> train;
    std::shared_ptr<IBatcher> dev;
    std::shared_ptr<IBatcher> test;
    BatcherPhase train_phase = BatcherPhase::Train;
    BatcherPhase dev_phase = BatcherPhase::Val;
    BatcherPhase test_phase = BatcherPhase::Test;
    // The run's label policy from its Train part (label_policy.h): the
    // classes and the loss's class weights; null when the run reads no class
    // label (TOFIX242 2.4c: the executor builds its loss from it).
    std::shared_ptr<const LabelPolicy> labels{};
    // For data read from folders of files (recordings, images): each data
    // name's fingerprint of the files it reads, which the run's checkpoints
    // record and a resume compares. Asked for only by a run that keeps
    // checkpoints or resumes one; unset: the data has none.
    std::function<std::map<std::string, std::string>()> folder_fingerprints{};
    // Host-owned media readers expose their final partitions only for opted-in history.
    std::function<void(sample_trace::Facts&)> describe_split{};
};

// Builds a run's role batchers on the training thread once Train knows the
// batch size. Hosts adapt their own dataset types with it (the Engine's image
// datasets: media_training_recipe.cpp).
using RoleBatcherFactory =
    std::function<RoleBatchers(const TrainingConfiguration& config, int batch_size)>;

// What one training run reads: TrainingExecutor's one input (TOFIX242 2.3f).
// Rows through role batchers, or token / tag windows through a sequence
// batcher. Made by the functions below, one for each kind of data.
struct RunBatchers {
    // Rows: the role batchers, from `rows`, called on the training thread
    // once Train knows the batch size.
    RoleBatcherFactory rows;
    // The rows are one Arrow or Parquet table split into its parts (Table).
    // The Pair / Triplet Dataset Builder's sampler reads these alone. Role
    // batchers of every kind (this split, a host's batchers) that fail to
    // build end the run "dataset_batcher_setup_failed: <why>" without a
    // throw, or cancelled when Stop came while they were prepared.
    bool split_table = false;
    // Token / tag windows and the tag names, in place of rows.
    std::unique_ptr<IBatcher> sequences;
    std::vector<std::string> sequence_labels;

    // Role batchers built when the run was made (supplied roles, sparse
    // sets, audio).
    static RunBatchers Roles(RoleBatchers built);
    // Role batchers a host builds on the training thread (images).
    static RunBatchers RolesFrom(RoleBatcherFactory build);
    // A table in memory or a Parquet file kept on disk, split into its parts
    // on the training thread (BuildArrowTrainingBatchers /
    // BuildParquetTrainingBatchers) with its label column.
    static RunBatchers Table(std::shared_ptr<ArrowDataset> dataset, std::string label_column);
    static RunBatchers Table(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column);
    // A table whose label policy was decided before (a group's rounds, whose
    // parts must all number the classes alike): every label cell is read
    // through `labels` and checked against it; null reads no class label.
    static RunBatchers Table(std::shared_ptr<ArrowDataset> dataset, std::string label_column,
                             std::shared_ptr<const LabelPolicy> labels);
    // Token / tag windows and their labels.
    static RunBatchers Sequence(std::unique_ptr<IBatcher> batcher, std::vector<std::string> labels);
};

/**
 * TrainingExecutor - Executes ML training based on compiled graph configuration
 *
 * This class handles the actual training loop:
 * - Builds the model DYNAMICALLY from TrainingConfiguration
 * - Creates optimizer based on config
 * - Iterates over batches
 * - Performs forward/backward passes
 * - Updates weights
 * - Reports progress via callbacks
 */
// The schedule an optimizer node asks for (lr_schedule: one cycle, or warm-up then cosine,
// linear or constant decay) over `total_updates` optimizer updates.
TrainingSchedulerSpec OptimizerNodeScheduleSpec(const TrainingConfiguration& config, long long total_updates);

class TrainingExecutor {
public:
    // The run's configuration and the data it reads (RunBatchers: rows by
    // role, a split table, or token windows).
    TrainingExecutor(TrainingConfiguration config, RunBatchers batchers);

    ~TrainingExecutor();

    // ---- Rounds (group training) ----
    // One round trains the model this executor already holds (it is built on
    // the first round and kept, with its optimizer state) on the round's own
    // data, until the budget is reached or the data is used up. A round runs
    // no validation, saves no checkpoint and evaluates no test split: the
    // group's coordinator owns those. Every round must run on the same thread.
    struct RoundRun {
        int round = 1;               // seeds and logs use it as the epoch number
        double train_seconds = 0.0;  // 0: no time limit
        uint64_t max_steps = 0;      // optimizer steps; 0: no limit
        bool setup_only = false;     // build the model, call on_ready and on_done, train nothing
        // Polled after every batch; true ends the round as cancelled.
        std::function<bool()> should_stop;
        std::function<void(uint64_t steps, uint64_t samples, double loss)> on_progress;
        // The model is built and its device is bound: the place to put the
        // round's starting values in. False (with a reason) fails the round.
        std::function<bool(IExecutableModel&, std::string&)> on_ready;
        // Training is over and the device is still bound: the place to read
        // the values back.
        std::function<void(IExecutableModel&)> on_done;
    };
    struct RoundRunResult {
        bool ok = false;
        bool cancelled = false;      // Stop() ended it
        std::string error;
        uint64_t steps = 0;          // optimizer steps taken
        uint64_t samples = 0;        // samples trained
        double last_loss = 0.0;
        double train_seconds = 0.0;  // from the first batch to the last
    };
    // The round reads `batchers` (rows, or token windows as every round of
    // this executor). An executor that ran Train takes no rounds.
    RoundRunResult TrainRound(const RoundRun& round, int batch_size, RunBatchers batchers);

    // One try of a batch size (FindLargestBatch): two optimizer steps on the
    // batch of `batch_size` rows that needs the most memory (TakeLargestBatch),
    // the second beside the optimizer state the first one made. The model is
    // built for the try; nothing is validated or saved. When it returns, however
    // it ended, the executor holds nothing on the device and trains no more.
    RoundRunResult TryBatchSize(int batch_size, TriedRows& rows);

    /**
     * Start training (blocking - should be called from a background thread)
     * @param epochs Number of epochs to train
     * @param batch_size Batch size
     * @param batch_cb Callback for each batch (optional)
     * @param epoch_cb Callback for each epoch (optional)
     * @param complete_cb Callback when training completes (optional)
     */
    void Train(
        int epochs,
        int batch_size,
        BatchCallback batch_cb = nullptr,
        EpochCallback epoch_cb = nullptr,
        TrainingCompleteCallback complete_cb = nullptr
    );

    /**
     * Stop training (thread-safe, cooperative cancellation). The flag is
     * never cleared: a Stop before Train ends the run before its first
     * epoch, as "cancelled". An executor trains once, or in rounds
     * (TrainRound: each round's stop ends that round only).
     */
    void Stop();
    // True once Stop was asked for; long setup work (a batcher factory
    // preparing images) checks it to stop early.
    bool StopRequested() const { return stop_requested_.load(); }
    // While Train waits for another training run to release the GPU:
    // on_change is told why when the wait starts and "" when it ends;
    // should_cancel is asked every 200 ms, true ends the run as Stop does
    // (for a caller that otherwise cancels from its batch callback). Set
    // before Train.
    struct GpuWaitHooks {
        std::function<void(const std::string& reason)> on_change;
        std::function<bool()> should_cancel;
    };
    void SetGpuWaitHooks(GpuWaitHooks hooks) { gpu_wait_hooks_ = std::move(hooks); }
    // Stop, first writing a resume checkpoint at the batch it stops on, for
    // every kind of data (TOFIX242 2.6e): on a completed optimizer step (the
    // batch it lands in is trained to its end, and so are the other batches of
    // a gradient-accumulation window; Stop ends that at once); a stop after an
    // epoch's last batch, before or during its validation, keeps the whole
    // epoch (the resumed run validates it). Needs EnableResumeCheckpoints.
    // Used when a node's reservation ends (TOFIX118 gap 6).
    void StopWithCheckpoint();

    // The run folder (TOFIX242 2.6d) holds the run's checkpoints, its best
    // (best-EEEE) and its resume checkpoints: checkpoint_dir/<run id>, a
    // resumed run's own folder (it adopts the run id), or this folder (a
    // job's). Set before Train.
    void SetRunFolder(std::filesystem::path folder) { run_folder_override_ = std::move(folder); }
    // Resume checkpoints (TOFIX118 P4e). Enable before Train: a checkpoint is
    // written in the run folder at every epoch end (the newest `keep` are
    // kept). With `every_optimizer_steps` > 0, epochs are also checkpointed
    // every that many optimizer steps (P4e-2; every kind of data since
    // TOFIX242 2.6e).
    void EnableResumeCheckpoints(RunIdentity identity, int keep = 2, int every_optimizer_steps = 0);
    // With resume checkpoints on, also one inside an epoch once this long has
    // passed since the last (zero: none by the clock), at the next completed
    // optimizer step, so a crash or a power cut in a long epoch costs minutes,
    // not the epoch. It bridges the epoch only: it comes on top of the `keep`
    // others, and the next checkpoint replaces it. Set before Train.
    void SetResumeCheckpointInterval(std::chrono::milliseconds interval) { resume_every_time_ = interval; }
    // What the run's training time (Stop after minutes) is measured with, for
    // tests; the steady clock otherwise. Set before Train.
    void SetRunClock(std::function<RunClock::Time()> now) { run_clock_.SetNow(std::move(now)); }
    // One-shot debugger evidence, after the readers have prepared their
    // device-specific caches and before the first optimizer update.
    void SetPreparedReaderCheck(std::function<void(RunIdentity&)> check) {
        prepared_reader_check_ = std::move(check);
    }
    // Who the run is (its graph and data files) without resume checkpoints
    // (TOFIX242 2.6h: an Engine run whose Data Loader keeps none): its best
    // checkpoints record it, and a resume compares it. Set before Train.
    void SetStudioDebug(std::string graph, std::shared_ptr<StudioLiveDebug> live) {
        studio_graph_ = std::move(graph);
        studio_live_ = std::move(live);
    }
    void SetRunIdentity(RunIdentity identity) { resume_identity_ = std::move(identity); }
    // Resume checkpoints are on for this run (EnableResumeCheckpoints), so
    // StopWithCheckpoint keeps one.
    bool ResumeCheckpointsEnabled() const { return resume_enabled_; }
    // Continue from a checkpoint: Train restores it after building the model
    // and starts at the epoch after it (refused for a different graph), in
    // the checkpoint's run folder, with the run's best.
    void SetResumeFrom(std::filesystem::path checkpoint);
    // Called after each resume checkpoint is written: its folder, the epoch it
    // belongs to (the completed epoch at an epoch end, the epoch in progress
    // inside one) and the batches of that epoch it covers (0 at an epoch end).
    using ResumeCheckpointCallback =
        std::function<void(const std::filesystem::path& checkpoint, int epoch, int next_batch)>;
    void SetResumeCheckpointCallback(ResumeCheckpointCallback callback) {
        resume_checkpoint_callback_ = std::move(callback);
    }

    // Layer snapshots (TOFIX178 6.1b). Enable before Train: after every
    // `every_epochs`-th epoch and after the last one (an early stop's too),
    // CaptureStep on `features` / `labels`, batch first as a batcher hands
    // them out; or, when `source_count` > 0, on items `source_index` ..
    // `source_index + source_count - 1` taken from the run's own batchers at
    // the start of Train (as validation sees them, GetSourceSampleRange;
    // snapshots are off when no batcher reaches items by number). Each is saved with the training run in the debug run store
    // (layer_capture_store.h, label EpochCaptureLabel) when `save`, and the
    // captures of all but the last `keep_runs` runs are then deleted (6.1c).
    // A snapshot that fails is logged and training goes on.
    struct LayerSnapshotSchedule {
        LayerCaptureOptions options;
        int every_epochs = 5;
        Tensor features;
        Tensor labels;
        std::shared_ptr<const Batch> named_sample;
        size_t source_index = 0;
        size_t source_count = 0;
        bool save = true;
        size_t keep_runs = 10;
        std::string graph_name;   // saved with the run's epochs (training.json)
        std::string output_rule;  // how the output reads (layer_view::OutputRuleKey), saved there too
    };
    void EnableLayerSnapshots(LayerSnapshotSchedule schedule);
    struct LayerSnapshot {
        int epoch = 0;
        // The tensors, for a snapshot that is not saved; a saved one is read
        // back from the run store (LoadLayerCapture) and holds none here.
        std::shared_ptr<const LayerCapture> capture;
        // The run and label it is saved under; empty when not saved.
        std::string run_id;
        std::string label;
    };
    // The snapshots taken so far, in epoch order (any thread).
    std::vector<LayerSnapshot> LayerSnapshots() const;

    /**
     * Pause training (thread-safe)
     */
    void Pause();

    /**
     * Resume training after pause (thread-safe)
     */
    void Resume();

    /**
     * Check if training is currently running
     */
    bool IsTraining() const { return is_training_.load(); }

    /**
     * Check if training is paused
     */
    bool IsPaused() const { return is_paused_.load(); }

    // The run's whole record so far, series included (thread-safe). It copies
    // every series: for the run's end and rare reads, not per batch or frame.
    TrainingMetrics GetMetrics() const;
    // Counters, current values and the outcome, without the series (TOFIX242
    // 2.2d): per batch or per frame.
    TrainingRunLive GetLiveMetrics() const;
    // A series' entries from `from` on (append-only): a reader keeps its copy
    // and asks for what is new.
    std::vector<EpochHealth> HealthEpochsSince(size_t from) const;
    std::vector<LearningRateRangePoint> RangePointsSince(size_t from) const;
    std::vector<double> LearningRatesSince(size_t from) const;
    int OptimizerSteps() const;

    /**
     * Get the training configuration
     */
    const TrainingConfiguration& GetConfig() const { return config_; }
    // For the completed model, after the worker has finished training.
    const TrainingRunPlan& CompletedPlan() const { return run_plan_; }
    // The run's label policy (its classes, Train counts and class weights),
    // once Train has built the data; null before, and for a run that reads
    // no class label. Read after Train returns.
    std::shared_ptr<const LabelPolicy> GetLabelPolicy() const { return label_policy_; }
    // The run's generation_previews folder while Train runs with previews on;
    // empty otherwise. Read from the training thread (the batch callback).
    std::filesystem::path GenerationPreviewDir() const {
        return generation_preview_ ? generation_preview_dir_ : std::filesystem::path();
    }

    /**
     * Get the trained model (for export)
     */
    SequentialModel* GetModel() {
        return model_ ? model_->AsSequentialModel() : nullptr;
    }

    /**
     * Get the optimizer (for export)
     */
    Optimizer* GetOptimizer() { return optimizer_.get(); }

    // The built model (sequential or with branches) and where each of its
    // modules comes from, while Train runs: read on the training thread (the
    // batch callback), e.g. by the training oracle after each step.
    IExecutableModel* GetExecutableModel() { return model_.get(); }
    const std::vector<BuiltModuleProvenance>& GetModuleProvenance() const { return module_provenance_; }

    /**
     * Release ownership of the trained model (transfers ownership to caller):
     * a sequential model or a graph with branches (TOFIX157), for Test and,
     * when sequential (AsSequentialModel), Save / Export.
     */
    std::unique_ptr<IExecutableModel> ReleaseModel() { return std::move(model_); }

    /**
     * Release ownership of the optimizer (transfers ownership to caller)
     */
    std::unique_ptr<Optimizer> ReleaseOptimizer() { return std::move(optimizer_); }

    /**
     * Configure a fresh scheduler before Train(). Graph/node compilation may
     * call this boundary without taking ownership of runtime cadence.
     */
    bool ConfigureScheduler(
        TrainingSchedulerSpec specification,
        std::string& error);

    /** Configure a scheduler and restore exact scheduler lifecycle state. */
    bool ConfigureScheduler(
        TrainingSchedulerSpec specification,
        TrainingSchedulerResumeState resume_state,
        std::string& error);

    std::optional<TrainingSchedulerResumeState>
    ExportSchedulerResumeState(std::string& error) const;

private:
    TrainingConfiguration config_;
    RunBatchers batchers_;

    // Thread safety
    std::atomic<bool> is_training_{false};
    std::atomic<bool> train_started_{false};  // set by the first Train, never cleared (rounds: TrainRound)
    std::atomic<bool> stop_requested_{false};
    GpuWaitHooks gpu_wait_hooks_;
    std::atomic<bool> checkpoint_on_stop_{false};
    std::atomic<bool> stop_now_{false};  // a plain Stop: no batch more, not even to close a window
    std::atomic<bool> is_paused_{false};

    mutable std::mutex metrics_mutex_;
    TrainingMetrics metrics_;

    // Training components - DYNAMIC MODEL
    std::unique_ptr<IExecutableModel> model_;
    std::unique_ptr<Optimizer> optimizer_;
    std::unique_ptr<Loss> loss_;  // Unified loss function (MSE, CrossEntropy, BCE, etc.)
    // Every loss of the graph with its weight (TOFIX251 251.15); loss_ is its first.
    std::unique_ptr<RunObjective> objective_;
    // Preference Loss (DPO): the frozen reference model (eval mode, never
    // stepped or checkpointed) and the loss's beta. Null for every other loss.
    std::unique_ptr<IExecutableModel> preference_reference_;
    float preference_beta_ = 0.1f;
    std::shared_ptr<const LabelPolicy> label_policy_;  // the run's, from its data (GetLabelPolicy)
    std::optional<TrainingSchedulerSpec> scheduler_specification_;
    std::optional<TrainingSchedulerResumeState> scheduler_resume_state_;
    std::unique_ptr<TrainingSchedulerController> scheduler_controller_;
    // Graph lr_schedule (optimizer node): attached when the first epoch knows
    // its batch count, because the schedule is defined over optimizer updates.
    bool graph_schedule_pending_ = false;
    int graph_schedule_steps_ = 0;  // the updates it was laid over; 0: not attached
    // Resume checkpoints (TOFIX118 P4e) and the run folder (2.6d).
    bool resume_enabled_ = false;
    std::filesystem::path run_folder_override_;
    std::filesystem::path run_folder_;
    std::optional<TrainingBestRecord> best_record_;  // the run's best checkpoint so far
    RunIdentity resume_identity_;
    std::function<void(RunIdentity&)> prepared_reader_check_;
    // The running Train()'s compute path record as JSON, for the checkpoints
    // it saves; empty outside Train().
    std::function<std::string()> compute_path_now_;
    int resume_keep_ = 2;
    std::filesystem::path resume_from_;
    std::optional<TrainingSchedulerResumeState> graph_schedule_resume_;
    bool data_order_exact_ = true;
    int resume_every_steps_ = 0;
    std::chrono::milliseconds resume_every_time_{0};
    std::chrono::steady_clock::time_point last_resume_save_{};  // the end of the last save, or Train's start
    std::filesystem::path clock_checkpoint_;                    // the newest one, if the clock made it
    ResumeCheckpointCallback resume_checkpoint_callback_;
    int last_mid_epoch_checkpoint_step_ = -1;
    std::optional<TrainingEpochProgress> pending_epoch_resume_;
    // The epoch just trained to its end, until its validation ends (a stop
    // then keeps it whole, TOFIX242 2.6e).
    std::optional<TrainingEpochProgress> trained_epoch_;
    std::optional<LayerSnapshotSchedule> layer_snapshot_schedule_;
    std::vector<BuiltModuleProvenance> module_provenance_;
    mutable std::mutex layer_snapshots_mutex_;
    std::vector<LayerSnapshot> layer_snapshots_;
    // Every epoch's metrics while snapshots are on, saved with each snapshot.
    TrainingRunRecord snapshot_run_record_;
    std::string studio_graph_;
    std::shared_ptr<StudioLiveDebug> studio_live_;
    void TakeLayerSnapshot(int epoch, const std::string& run_id);
    // Generation previews (TOFIX159): bound for the duration of Train.
    std::unique_ptr<TrainingGenerationPreview> generation_preview_;
    // The range test of a learning_rate_range run; the loss of the batch
    // just computed, which it records after the optimizer step.
    std::unique_ptr<LearningRateRangeTest> range_test_;
    bool range_test_done_ = false;
    std::unique_ptr<TrainingHealthRecorder> health_;
    double range_batch_loss_ = 0.0;
    std::filesystem::path generation_preview_dir_;
    std::string generation_preview_run_id_;
    long long last_generation_preview_step_ = -1;
    // Runs one pass, with the best checkpoint's weights swapped in when asked
    // and available; returns false when cancelled.
    bool RunGenerationPreview(GenerationPreviewPoint point);
    // Run state a checkpoint records, kept current by Train.
    TrainingRunPlan run_plan_;  // the plan this run trains under (FillRunPlan)
    void FillRunPlan(int epochs, int batch_size);
    int hook_total_epochs_ = 0;  // the run's epochs, for plugin batch hooks
    int resume_model_seed_ = -1;
    float resume_best_val_loss_ = 0.0f;
    std::optional<float> resume_best_val_measure_;  // the best so far of a run its measure judges
    std::shared_ptr<const RunMeasureTable> resume_best_measure_table_;
    int resume_epochs_without_improvement_ = 0;
    // The Train role's transform (its batcher's), kept in checkpoints.
    std::optional<RoleTransform> train_role_transform_;
    // The run's preparation a checkpoint keeps: its label policy, the Train
    // role's transform and the Data Split (TOFIX242 2.6b, 2.4 Q17).
    PreparationManifest CheckpointPreparation() const;
    // The run's state for a checkpoint taken now (both kinds).
    TrainingCheckpointState CheckpointStateNow(int completed_epoch, const std::optional<TrainingEpochProgress>& in_epoch);
    // Writes resume-<epoch>-<batch> in the run folder; false = not saved.
    // `by_clock`: the next one replaces it (SetResumeCheckpointInterval).
    bool SaveResumeCheckpoint(int completed_epoch, const std::optional<TrainingEpochProgress>& in_epoch,
                              bool by_clock = false);
    // Writes best-<epoch> in the run folder and makes it the run's best (the
    // older best goes unless a kept resume checkpoint names it); false = not
    // saved.
    bool SaveBestCheckpoint(int epoch, float val_loss);
    bool empty_validation_reported_ = false;  // warned once per run
    // Stop after steps / minutes (run_limit.h): looked at on a completed
    // optimizer step and at an epoch's end, never in ShouldStop: the run ends
    // as its last epoch does, with its validation, best checkpoint and test.
    RunClock run_clock_;
    double TrainedSeconds();
    RunLimit ReachedLimit();
    int training_epochs_ = 1;
    void AttachGraphScheduleIfPending(size_t batches_per_epoch);
    void ConfigureWeightDecayExclusions();

    // Internal training methods

    /**
     * Initialize the training components by building model from config
     */
    bool Initialize(int batch_size);

    // One training epoch over any batches (TOFIX242 2.2c: rows and sequences
    // had a loop each): fetch, forward, loss, metrics on the device, backward,
    // the step, the report cadence.
    // Returns the samples this pass trained (its batches' sizes summed).
    size_t RunTrainingEpoch(TrainingPassBatches& batches, int epoch, BatchCallback batch_cb,
                            PreferenceScoreCache* scores = nullptr);
    // One evaluation pass (forward only), read once at its end.
    ObjectiveEvaluationMetrics Evaluate(TrainingPassBatches& batches, int validation_epoch = 0);
    // Validation into the metrics; false when nothing was evaluated (an empty
    // validation part, warned once a run).
    bool RunValidation(TrainingPassBatches& batches);
    bool NoValidation();
    Tensor StepForward(const TrainingStepInput& step);
    // Every loss's gradient times its weight, one backward (RunObjective).
    void StepBackward(const std::vector<Tensor>& predictions, const TrainingStepInput& step);
    // The first training batch's values in the log (a debug aid, not under
    // strict execution).
    void LogFirstBatchSample(const Batch& batch, const Tensor& predictions);

    // Pair / Retrieval Metrics over the rows of one part of `rows` (its phase
    // `phase`, then `training_phase` again), the model run up to the layer
    // they read. `score_steps`: Pair Metrics' scores counted too.
    MetricEvaluation EvaluateRowMetrics(IBatcher& rows, BatcherPhase phase, BatcherPhase training_phase,
                                        size_t score_steps);
    // The Angular Margin Losses' margins (TOFIX251 251.21e): those of training
    // epoch `epoch`, which grow; no epoch: the whole margins, for an
    // evaluation. Returns them in words ("0.20"), empty without such a loss.
    std::string SetAngularMargins(std::optional<int> epoch);

    /**
     * Accumulate current model gradients and step optimizer at the configured
     * grad_accum_steps boundary, or when force_step is true for a final partial
     * accumulation window. A window of one batch steps the model's gradients
     * as they are (TOFIX242 2.2b). report: a report batch (its step's trace
     * event and the health's gradient norms are taken there). gradients:
     * the batch's gradients when the step made them itself (the preference
     * step's two halves summed); null reads the model's.
     */
    bool AccumulateGradientsAndMaybeStep(
        int epoch,
        int batch_num,
        int total_batches,
        float batch_loss,
        float current_acc,
        float gradient_weight,
        const Tensor* device_gradient_weight,
        bool force_step,
        bool report,
        std::map<std::string, Tensor>* gradients = nullptr
    );
    // Independent optimizer handles to the accumulated means or sums.
    std::map<std::string, Tensor> AverageGradientWindow() const;
    // One optimizer step from the accumulated window, which it then empties.
    void StepGradientWindow(int epoch, int batch_num, int total_batches,
                            float batch_loss, float current_acc, bool report);
    // One optimizer step from these gradients (the penalty, the clip, the
    // optimizer, the scheduler), then the window emptied.
    void StepWith(std::map<std::string, Tensor> gradients, int epoch, int batch_num, int total_batches,
                  float batch_loss, float current_acc, bool report);
    void ClearGradientWindow();
    // After an epoch's batch loop (TOFIX242 2.1c): a window its last batch did
    // not close is stepped when the epoch ran to its end and dropped when the
    // run stopped, so no epoch's gradients reach the next epoch's first step
    // or its epoch-end checkpoint. False: a window was dropped (the epoch is
    // not whole).
    bool CloseGradientWindow(int epoch, int batch_num, int total_batches,
                             float batch_loss, float current_acc);

    void ApplySchedulerAdvance(
        const TrainingSchedulerAdvanceResult& result);

    /**
     * Update metrics (thread-safe)
     */
    void UpdateMetrics(const std::function<void(TrainingMetrics&)>& updater);
    // Plugin ITrainingHook OnBatchStart / OnBatchEnd around one training
    // batch (1-based `batch`); nothing to do without hooks.
    void NotifyPluginBatch(bool start, int epoch, int batch, int total_batches,
                           float loss, float accuracy);

    /**
     * Check if we should stop (for cooperative cancellation)
     */
    // A stop asked for, or a learning rate range test that has its curve (the
    // run's own end, not a stop: TOFIX242 2.2e), or a round that reached its
    // budget.
    bool ShouldStop() const { return EndsUnfinished() || RoundBudgetReached(); }
    // A stop asked for or a range test's end: an open gradient-accumulation
    // window is dropped. A round's budget is not one of these: its window is
    // stepped, as the rows in it are counted as trained.
    bool EndsUnfinished() const { return stop_requested_.load() || range_test_done_; }
    // A stop that keeps a checkpoint ends on a batch the checkpoint can hold:
    // the batch it lands in is trained to its end (one held at a breakpoint
    // too), and so are the other batches of an open gradient-accumulation
    // window, whose gradients are in no weights yet. A plain Stop does neither.
    bool StopKeepsBatch() const { return checkpoint_on_stop_.load() && !stop_now_.load() && resume_enabled_; }
    bool FinishesWindow() const {
        return StopKeepsBatch() && !range_test_done_ && !RoundBudgetReached() && gradient_accumulated_batches_ > 0;
    }
    void RequestStop();

    // The round in progress, if Train was entered through TrainRound.
    RoundRunResult RunRound(const RoundRun& round, int batch_size);
    bool RoundBudgetReached() const {
        if (!round_run_ || !round_started_) return false;
        if (round_run_->setup_only) return true;
        if (round_run_->max_steps > 0 && round_steps_ >= round_run_->max_steps) return true;
        return round_run_->train_seconds > 0.0 && std::chrono::steady_clock::now() >= round_deadline_;
    }
    const RoundRun* round_run_ = nullptr;
    TriedRows* tried_rows_ = nullptr;  // set while TryBatchSize runs
    void GiveDeviceBack();
    bool round_started_ = false;
    uint64_t round_steps_ = 0;
    uint64_t round_samples_ = 0;
    std::chrono::steady_clock::time_point round_start_;
    std::chrono::steady_clock::time_point round_deadline_;
    double round_seconds_ = 0.0;
    // The device the kept model lives on: every later round must bind it again.
    std::string round_device_;
    bool rounds_ = false;               // this executor trains in rounds (TrainRound)
    bool rounds_on_sequences_ = false;  // its rounds read token windows

    /**
     * Wait while paused and report whether execution may continue.
     */
    bool WaitWhilePaused();

    // Cached tensors for backward pass
    Tensor last_predictions_;
    std::map<std::string, Tensor> gradient_accumulator_;
    int gradient_accumulated_batches_ = 0;
    double gradient_accumulation_weight_ = 0.0;
    Tensor gradient_accumulation_device_weight_;
    bool gradient_accumulation_device_weight_initialized_ = false;
    // The run's joint Adam route (optimizer_step.h): tried for a plain Adam
    // optimizer, off from its first refusal to the end of the run
    AdamRoute joint_adam_;
    // The joint step's gradient norm (clipping on), left on the device until
    // a reported batch reads it into the metrics: no host read every step
    std::optional<Tensor> pending_grad_norm_;
    void PublishGradNorm();
    // The health's gradient norms are taken at the first step on or after a
    // report batch, not on every step (TOFIX242 2.2b, TRN-09).
    bool health_sample_pending_ = false;
};

} // namespace cyxwiz
