#pragma once

// Checkpoint v2 (TOFIX242 2.6, TRN-06 / TRN-19 / TRN-20): one format for a
// run's checkpoints, written by one writer and opened by one reader.
//
// <checkpoint>/
//   manifest.json      schema 2: ids, run, kind, versions, fingerprints, the
//                      payload inventory (size + SHA-256); published last,
//                      so a checkpoint is complete or absent, and immutable
//   model/parameters.bin       the model's parameter map (BatchNorm's running
//                              statistics too)
//   optimizer/state.bin        the optimizer's whole state (ExportState)
//   scheduler.json             the scheduler and its controller's cursors
//   runtime.json               runtime schema 2: the plan, the position, the
//                              seeds, early stopping, the histories
//   preparation.json           the run's label policy, role transform, data
//                              split and audio features
//   tokenizer/...              text runs: what turns text into token ids
//   graph.cyxgraph, datasets.json   who the checkpoint belongs to
//   decision.json      the kept decision: a sidecar outside the manifest,
//                      edited after training
//   pair_scores.json   the pairs' scores of the model's last test (Pair
//                      Metrics over every pair): a sidecar too
//
// Randomness is not stored as generator state: every epoch and batch draws
// from (seed, epoch[, batch]), so the seeds and the scheme are enough.

#include "audio_preparation.h"
#include "checkpoint_manifest.h"
#include "checkpoint_tokenizer.h"
#include "run_measure.h"
#include "label_policy.h"
#include "metric_totals.h"
#include "pair_scores.h"
#include "role_transform.h"
#include "sequence_tag_metrics.h"
#include "training_randomness.h"
#include "training_scheduler_controller.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class IExecutableModel;
class Optimizer;

// The runtime.json layout this Engine writes and resumes from. Schema 1 (no
// runtime_schema_version) was the resume format before it: such a folder
// opens for testing and warm start, never to continue a run.
constexpr int kTrainingRuntimeSchemaVersion = 2;

enum class CheckpointKind { Best, Resume };
const char* CheckpointKindName(CheckpointKind kind);

// What a manifest records of its writing: the time now in UTC
// ("2026-12-26T19:04:11Z"), and the ArrayFire build the weights were computed
// with ("arrayfire 3.10.0"; a resume is bitwise only on the same one)
std::string CheckpointUtcNow();
std::string CheckpointBackendVersion();

// The plan the run trained under (the resume compares it with the run that
// continues it: CheckResumePlan).
struct TrainingRunPlan {
    int epochs = 0;
    int batch_size = 0;
    int grad_accum_steps = 1;
    int validation_freq = 1;
    int patience = 0;              // early stopping; 0: off
    std::string execution_device;  // the device the run trained on (backend:id)
    bool strict = false;
    // What it trains with (TOFIX242 2.6f, K4 / K5).
    std::string optimizer;  // the optimizer's own name (Adam, SGD ...: its exported state's)
    double learning_rate = 0.0;  // the configured rate (a schedule's base)
    std::map<std::string, double> optimizer_hyperparameters;  // its exported settings (betas, momentum ...)
    std::string loss;                                    // the loss's name
    std::map<std::string, std::string> loss_parameters;  // its settings (class_weight, label_smoothing ...)
    // A graph with several losses (TOFIX251 251.15): every loss, by its node;
    // `loss` and `loss_parameters` are the first's. Empty with one loss, so a
    // one-loss runtime.json is as before.
    struct Loss {
        int node_id = -1;
        std::string label;                              // as Compile names it ("MSE Loss · durations")
        std::string name;                               // the loss's own name (MSE, L1 ...)
        std::map<std::string, std::string> parameters;  // its node's settings, the weight's too
        double weight = 1.0;
    };
    std::vector<Loss> losses;
    // A learning rate schedule laid over the run's epochs (the optimizer
    // node's one_cycle, warmup_cosine ...): its length is the epochs times the
    // steps an epoch. Empty: none (a scheduler node's own length does not
    // follow the epochs).
    std::string schedule_over_epochs;
    // The Data Loader's Stop after (0: no limit); a schedule laid over the
    // epochs is laid over the steps when they are fewer.
    int stop_after_steps = 0;
    int stop_after_minutes = 0;
    int validation_batch_size = 0;  // 0: batch_size
};

// A checkpoint taken inside an epoch, for any kind of data (TOFIX242 2.6e):
// the batches of the epoch already trained (all of them when the run stopped
// after its last batch, before or during its validation, which the resumed
// run then runs) and the epoch's running sums whole, so the resumed epoch
// reports the same figures as an uninterrupted one, bit for bit.
struct TrainingEpochProgress {
    int epoch = 0;        // the epoch in progress
    int next_batch = 0;   // batches of it already trained
    MetricTotals totals;  // the loss, weights, counts and regression errors so far
    // A graph with several losses (TOFIX251 251.15): the sums of the losses
    // after the first, in the losses' order (`totals` is the first's). Empty
    // with one loss.
    std::vector<MetricTotals> loss_totals;
    // A noise removal run's SI-SDR gain so far (SoundGain::Totals, TOFIX251
    // 251.21d); empty for every other run.
    std::vector<MetricTotals> gain_totals;
    std::uint64_t sample_count = 0;
    SequenceTagMetrics metrics;  // token tagging's counts (made on the host)
    PreferenceMarginTotals margins;  // a preference (DPO) run's pairs so far
};

// The run's best checkpoint as a resume checkpoint names it: a resumed run
// adopts it and verifies it is still the same (its manifest's SHA-256).
struct TrainingBestRecord {
    std::string folder;           // best-EEEE, in the run folder
    std::string checkpoint_id;
    std::string manifest_sha256;
    int epoch = 0;
    float val_loss = 0.0f;
};

// runtime.json: where the run is and what it has done.
// One loss of a graph with several (TOFIX251 251.15): its training value per
// epoch and its validation value per validated epoch, each the loss's own
// (not times its weight).
struct LossPartHistory {
    std::vector<float> train;
    std::vector<float> val;
    bool operator==(const LossPartHistory&) const = default;
};

struct TrainingResumeRuntime {
    TrainingRunPlan plan;
    int completed_epoch = 0;
    int optimizer_step_count = 0;
    int scheduler_step_count = 0;
    double training_seconds = 0.0;    // what Stop after minutes counts (RunClock); 0 in older files
    float best_val_loss = 0.0f;       // +inf when no validation improved yet
    bool best_val_loss_set = false;
    // The run's own measure (run_measure.h) by its key ("c_index": the C-index
    // of a time-to-event run, TOFIX269 269.1); empty: none. A run its measure
    // judges picks its best epoch by it: the best so far, when one was scored.
    // The files keep both under the key: early_stopping.best_val_<key>,
    // histories.<key> and histories.val_<key>.
    std::string measure;
    std::optional<float> best_val_measure;
    std::shared_ptr<const RunMeasureTable> best_measure_table;  // that epoch's (early_stopping.best_table)
    int epochs_without_improvement = 0;
    std::int64_t model_seed = -1;      // < 0: unseeded run (resume not exact)
    std::int64_t dataloader_seed = -1;
    bool model_seed_drawn = false;     // the run drew its own seed
    bool dataloader_seed_drawn = false;
    bool data_order_exact = false;     // every batcher replays its epoch order
    std::string initialized_from;      // the checkpoint or weights file the run started from
    // The run's compute path record when the checkpoint was saved
    // (compute_path_record.h JSON): per operation family, the path expected
    // on the device, the path planned and what ran. Empty: not recorded.
    std::string compute_path_json;
    std::vector<float> loss_history, accuracy_history, mae_history, rmse_history;
    std::vector<int> validated_epochs;  // each epoch that validated (validated_epochs.h)
    std::vector<float> val_loss_history, val_accuracy_history, val_mae_history, val_rmse_history;
    std::vector<double> learning_rate_history;
    // A graph with several losses: each loss's histories, in the losses'
    // order (runtime.json histories.losses); empty with one loss.
    std::vector<LossPartHistory> loss_histories;
    // Preference Loss (DPO) runs; empty for any other loss (and in a
    // checkpoint written before these were kept).
    std::vector<float> margin_history, reward_accuracy_history;
    std::vector<float> val_margin_history, val_reward_accuracy_history;
    // The measure's; NaN: an epoch with nothing to measure (null in the file).
    std::vector<float> measure_history, val_measure_history;
    // The scale and bias a Paired Embeddings learned (learned_numbers.h), by
    // their key: before the first epoch, then after each.
    std::map<std::string, std::vector<float>> learned_histories;
    std::optional<TrainingEpochProgress> in_epoch;  // set: taken inside an epoch
    std::optional<TrainingBestRecord> best;         // the run's best so far (resume checkpoints)
};
// The run's best epoch so far: its best checkpoint's or, for a run that keeps
// none, the first epoch whose validation value is the best one (the measure's
// when it judges the run, else the loss: an equal value later does not
// replace it). 0: not known.
int BestEpochSoFar(const TrainingResumeRuntime& runtime);

// Who the checkpoint belongs to; resume refuses a different graph or data.
struct RunIdentity {
    std::string run_id{};
    std::string graph_json{};             // snapshot stored with the checkpoint
    std::string dataset_manifest_json{};  // the data files it trained on
    std::string graph_fingerprint{};      // SHA-256 of graph_json
    std::string dataset_fingerprint{};
    std::string partition_fingerprint{};  // the resolved partition (dataset_partitions.h)
    std::string model_type = "executable_model";
    std::string optimizer_type{};
    std::string loss_type{};
    std::string scheduler_type{};         // empty: no scheduler
};

// The data files a run reads, by name: each one's path, size in bytes and
// modification time, or, for a file whose content's SHA-256 is known (one a
// node fetched and verified, `sha256`), that digest (the identity's
// dataset_manifest_json, datasets.json in a checkpoint). A resume refuses a
// file that moved, grew or was rewritten.
std::string DataFilesManifestJson(const std::map<std::string, std::string>& files,
                                  const std::map<std::string, std::string>& sha256 = {});
// The same manifest with, for each data name it holds, the fingerprint of the
// recordings or images read from there (RoleBatchers::folder_fingerprints): a
// folder's own size and time do not tell that a file in it changed.
std::string WithFolderFingerprints(const std::string& manifest_json,
                                   const std::map<std::string, std::string>& fingerprints);

// What a resume makes of the run that continues a checkpoint (TOFIX242 2.6f,
// D6-11): refused when the graph, a data file (path, size, modification
// time), the Data Split's parts, the batch size, gradient accumulation, the
// optimizer or its settings, the loss or its settings, or (under a schedule
// laid over the epochs) the epochs differ; the other epoch counts continue
// with a note. Another device type continues, but not exactly (float sums
// are added in another order). A field this run does not state (no graph or
// data files given) is not compared.
struct ResumePlanCheck {
    std::string refusal;             // the first difference that refuses it, named; empty: it continues
    std::vector<std::string> notes;  // differences it continues with (logged)
    std::string not_exact;           // why it continues, but not exactly; empty: exact as far as the plan goes
};
ResumePlanCheck CheckResumePlan(const RunIdentity& saved_identity, const TrainingRunPlan& saved_plan,
                                const RunIdentity& run, const TrainingRunPlan& plan);

// The Data Split a run trained with. Run Test reads the test part from it,
// so a model is never tested on rows or images it trained on when the graph's
// Data Split changed since.
struct CheckpointDataSplit {
    bool known = false;
    float train = 0.8f, val = 0.1f, test = 0.1f;
    bool stratified = false;
    int seed = 42;
    std::vector<std::string> excluded_files;  // what a Quality Analyzer or a Row Filter left out
    // The Data Split's own Shuffle (on in checkpoints that did not record it).
    bool shuffle{true};
    // The column whose rows the split kept together (SplitPolicy::group_column);
    // empty: none, and absent from the file (checkpoints before it read as none).
    std::string group_column;
    // The parts are made of whole classes (SplitPolicy::whole_classes); absent
    // from the file when not.
    bool whole_classes = false;
};

// What a checkpoint records about its run, as dialogs and Run Test show it:
// from a format 1.0 folder's metadata.json, or from a checkpoint v2's
// runtime.json, preparation.json, tokenizer and decision.
struct CheckpointMetadata {
    TrainingRandomness randomness;  // seed provenance
    int epoch = 0;
    int global_step = 0;
    float train_loss = 0.0f;
    float train_accuracy = 0.0f;  // below 0: the run kept none (kNoAccuracy, run_measure.h), as val_accuracy
    float train_mae = 0.0f;
    float train_rmse = 0.0f;
    float val_loss = 0.0f;
    float val_accuracy = 0.0f;
    float val_mae = 0.0f;
    float val_rmse = 0.0f;
    // The run's own measure by its key (run_measure.h; empty: none), its last
    // validation value (none: that epoch had nothing to measure) and its best.
    std::string measure;
    std::optional<float> val_measure;
    std::optional<float> best_val_measure;
    // The run's best epoch when it was saved, by its measure when that judges
    // the run, else by its validation loss (0: not recorded).
    int best_epoch = 0;
    std::string model_name;
    std::string optimizer_type;
    float learning_rate = 0.0f;
    std::vector<float> loss_history;
    std::vector<float> accuracy_history;
    std::vector<float> mae_history;
    std::vector<float> rmse_history;
    std::vector<float> val_loss_history;
    std::vector<float> val_accuracy_history;
    std::vector<float> val_mae_history;
    std::vector<float> val_rmse_history;
    std::vector<float> measure_history, val_measure_history;  // NaN: an epoch with nothing to measure
    std::string timestamp;
    std::string version = "1.0";
    std::string tokenizer_sha256;   // sha256 of the training token-window vocabulary
    int context = 0;                // training sequence length
    std::string initialized_from;   // warm-start checkpoint this run started from
    CheckpointDataSplit split;      // the Data Split training used
    std::string decision_json;      // the kept decision (ModelDecision JSON), or empty
    std::string compute_path_json;  // the run's compute path record when saved, or empty
};

// preparation.json: how the run read its data (the run-level part of the
// preparation manifest). The role transform is the Train role's; its labels
// are `label_policy`. A part the run does not have is null in the file; the
// audio part is also absent from files written before it was recorded.
struct PreparationManifest {
    std::shared_ptr<const LabelPolicy> label_policy;  // null: the run read no class label
    std::optional<RoleTransform> role_transform;      // null: the run's data has none (token windows)
    CheckpointDataSplit data_split;
    std::optional<AudioPreparation> audio;  // unset: the run read no audio features, or did not record them
    std::vector<FittedStep> fitted_steps;   // what the run fitted on its Train rows (fitted_step.h)
};

struct TrainingCheckpointState {
    RunIdentity identity{};
    TrainingResumeRuntime runtime{};
    std::optional<TrainingSchedulerResumeState> scheduler{};
    PreparationManifest preparation{};
    CheckpointTokenizer tokenizer{};  // empty: the run has no tokenizer
};

// Writes `directory` (it must not exist yet) and publishes its manifest
// last. The model's and optimizer's state is read to the host once.
bool SaveTrainingCheckpoint(const std::filesystem::path& directory, CheckpointKind kind, IExecutableModel& model,
                            const Optimizer& optimizer, const TrainingCheckpointState& state, std::string& error);

// What a checkpoint is, without loading tensors (listings and dialogs).
struct CheckpointSummary {
    CheckpointKind kind = CheckpointKind::Resume;
    // 2: checkpoint v2 (manifest.json); 1: format 1.0 (metadata.json), read
    // only: its weights, split, tokenizer and decision, no label policy.
    int format = 2;
    int runtime_schema_version = 0;
    std::string run_id;
    int completed_epoch = 0;
    int next_batch = 0;  // > 0: taken inside epoch completed_epoch + 1
    int optimizer_step_count = 0;
    double training_seconds = 0.0;
    float val_loss = 0.0f;
    bool val_loss_known = false;
    // The run's own measure by its key (run_measure.h; empty: none), its best
    // validation value and the last one.
    std::string measure;
    std::optional<float> best_val_measure, last_val_measure;
    std::string saved_at;  // UTC, ISO 8601
    // Continues a run exactly (runtime schema 2); else why not.
    bool can_resume = false;
    std::string resume_refusal;
    // Runtime schema 2 (empty otherwise; TOFIX242 2.6h, Train > Resume a
    // run): the run's plan, its graph's fingerprint, the best it names, and
    // why continuing it would not be exact as far as it records (no model
    // seed, a data order that does not replay); empty: exact on its device
    // type (plan.execution_device).
    TrainingRunPlan plan;
    std::string graph_fingerprint;
    std::optional<TrainingBestRecord> best;
    std::string not_exact;
};

// An opened checkpoint: every payload's SHA-256 verified, runtime.json,
// preparation.json and the tokenizer read. A format 1.0 folder opens read
// only: weights, data split, tokenizer and decision; it never resumes a run,
// and a model whose BatchNorm running statistics it lacks is refused.
class CheckpointView {
public:
    const std::filesystem::path& Path() const { return path_; }
    const CheckpointSummary& Summary() const { return summary_; }
    // The weights alone (testing, warm start, generation): names, shapes and
    // types must match the model's exactly; on failure the model is unchanged.
    // Pinned to the descriptor used by LoadModel. Legacy checkpoints have no descriptor.
    std::string ModelPayloadDigest() const;
    bool LoadModel(IExecutableModel& model, std::string& error) const;
    // Warm start from the same checkpoint that supplied the fitted steps.
    std::optional<CheckpointMetadata> WarmStart(IExecutableModel& model, const std::string& expected_tokenizer_sha256,
                                                const TrainingConfiguration& run, std::string& error) const;
    // Everything a run continues from: the model, the optimizer, and the
    // checkpoint's state (runtime, scheduler, preparation, identity). Refused
    // for a checkpoint that cannot resume (Summary().resume_refusal).
    bool LoadTrainingState(IExecutableModel& model, Optimizer& optimizer, TrainingCheckpointState& state,
                           std::string& error) const;
    const PreparationManifest& Preparation() const { return state_.preparation; }
    const CheckpointTokenizer& Tokenizer() const { return state_.tokenizer; }
    const RunIdentity& Identity() const { return state_.identity; }
    bool MatchesReplayEnvironment(const CheckpointView& target, std::string& reason) const;
    const TrainingResumeRuntime& Runtime() const { return state_.runtime; }
    // What the checkpoint records about its run (both formats).
    const CheckpointMetadata& Record() const { return record_; }
    // The kept decision (ModelDecision JSON), or empty.
    std::string Decision() const;
    // The pairs' scores of the model's last test (WriteCheckpointPairScores):
    // the threshold and how the scores lie around it. nullopt: none is kept,
    // or, with `error`, it cannot be read.
    std::optional<PairScores> TestPairScores(std::string& error) const;

private:
    friend std::optional<CheckpointView> OpenCheckpoint(const std::filesystem::path& path, std::string& error);
    std::filesystem::path path_;
    CheckpointManifestV2 manifest_;
    CheckpointSummary summary_;
    TrainingCheckpointState state_;
    CheckpointMetadata record_;
};

std::optional<CheckpointView> OpenCheckpoint(const std::filesystem::path& path, std::string& error);

// A run folder's checkpoint: its best (the newest best-EEEE, else a format
// 1.0 best/), or the newest complete resume checkpoint.
enum class RunCheckpoint { Best, LatestResume };
std::optional<std::filesystem::path> FindRunCheckpoint(const std::filesystem::path& run_folder, RunCheckpoint which);

// Read the verified graph payload only. Never load parameters or optimizer state for this lookup.
std::string ReadCheckpointGraph(const std::filesystem::path& path, const std::string& run_id);
// Every complete resume checkpoint a run folder keeps, oldest first.
std::vector<std::filesystem::path> RunResumeCheckpoints(const std::filesystem::path& run_folder);
// A checkpoint folder as it is, or a run folder's best; empty when it is
// neither.
std::filesystem::path ResolveCheckpointFolder(const std::filesystem::path& path);
// The checkpoint a user named: OpenCheckpoint on ResolveCheckpointFolder of
// `path`, with the reason when the path is empty, no folder, or neither a
// checkpoint nor a run with one.
std::optional<CheckpointView> OpenChosenCheckpoint(const std::filesystem::path& path, std::string& error);
// The summary alone, without verifying or loading the weights (listings).
std::optional<CheckpointSummary> ReadCheckpointSummary(const std::filesystem::path& path, std::string& error);

// Warm start: only the weights of one checkpoint (either format, or a run
// folder's best) into a new run's model; optimizer, schedule, data order and
// epochs start fresh. Names, shapes and types must match exactly. With
// expected_tokenizer_sha256 set (language-model runs) the checkpoint's
// tokenizer must be that one: the checkpoint's own, or for a format 1.0
// folder that recorded none, the same run's generation previews'. `run`: the
// new run's configuration; audio features made otherwise than the
// checkpoint's run made them are refused by name (CheckpointAudioRefusal).
std::optional<CheckpointMetadata> LoadWarmStartCheckpoint(const std::filesystem::path& checkpoint,
                                                          IExecutableModel& model,
                                                          const std::string& expected_tokenizer_sha256,
                                                          const TrainingConfiguration& run, std::string& error);
// Keeps the newest `keep_resume` resume checkpoints of a run folder, its
// newest best, and every best a kept resume checkpoint names.
void PruneRunCheckpoints(const std::filesystem::path& run_folder, int keep_resume);

// Sets a checkpoint folder aside as older-<name> (older-2-<name>, ... when
// that name is taken): the run folder's lists no longer find it, and its
// files stay for the user. False with the reason when the rename fails.
bool SetCheckpointAside(const std::filesystem::path& checkpoint, std::filesystem::path& aside, std::string& error);

// A run resumed from a checkpoint that is not its folder's newest continues
// on another timeline: the resume checkpoints after its position (epoch,
// next batch) and the bests after its completed epoch that it does not name
// (`named_best`, its run's best) are set aside before the run trains, so the
// resumed run's own checkpoints never meet the first timeline's. `set_aside`
// lists the new folders; false with the reason when one cannot be moved.
bool SetAsideLaterCheckpoints(const std::filesystem::path& run_folder, int resume_epoch, int resume_next_batch,
                              int completed_epoch, const std::string& named_best,
                              std::vector<std::filesystem::path>& set_aside, std::string& error);

// Writes (an empty `decision_json`: removes) the kept decision of a
// checkpoint folder: decision.json beside the manifest. "" when written,
// else why not (a checkpoint of format 1.0 is read only).
std::string WriteCheckpointDecision(const std::filesystem::path& checkpoint, const std::string& decision_json);

// The same for the pairs' scores of the model's Test rows (TOFIX251 251.21e):
// pair_scores.json, written by the run's own test and by Run Test.
std::string WriteCheckpointPairScores(const std::filesystem::path& checkpoint, const PairScores& scores);

// The scheduler payload's JSON (scheduler.json).
std::string SchedulerResumeStateJson(const TrainingSchedulerResumeState& state);
std::optional<TrainingSchedulerResumeState> SchedulerResumeStateFromJson(const std::string& text, std::string& error);

// The label policy and role transform as preparation.json holds them.
std::string PreparationManifestJson(const PreparationManifest& preparation);
std::optional<PreparationManifest> PreparationManifestFromJson(const std::string& text, std::string& error);

// Checkpoint folder names order by training position: resume-EEEE-BBBBBBB
// = continue at epoch EEEE, batch BBBBBBB (an epoch-end checkpoint of epoch
// e is resume-(e+1)-0000000).
std::string TrainingResumeCheckpointName(int epoch, int next_batch);
// A best checkpoint's folder: best-EEEE, the epoch it holds.
std::string TrainingBestCheckpointName(int epoch);

// Epoch seed derived from a run seed (SplitMix64 of seed and epoch).
std::uint64_t TrainingEpochSeed(std::uint64_t run_seed, int epoch);
// Batch seed within an epoch (a resumed batch draws the same numbers).
std::uint64_t TrainingStepSeed(std::uint64_t run_seed, int epoch, int batch);

}  // namespace cyxwiz
