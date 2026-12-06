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
//   preparation.json           the run's label policy, role transform and
//                              data split
//   tokenizer/...              text runs: what turns text into token ids
//   graph.cyxgraph, datasets.json   who the checkpoint belongs to
//   decision.json      the kept decision: a sidecar outside the manifest,
//                      edited after training
//
// Randomness is not stored as generator state: every epoch and batch draws
// from (seed, epoch[, batch]), so the seeds and the scheme are enough.

#include "checkpoint_manifest.h"
#include "checkpoint_tokenizer.h"
#include "label_policy.h"
#include "role_transform.h"
#include "sequence_tag_metrics.h"
#include "training_scheduler_controller.h"

#include <cstdint>
#include <filesystem>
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

// The plan the run trained under (the resume compares it with the run that
// continues it).
struct TrainingRunPlan {
    int epochs = 0;
    int batch_size = 0;
    int grad_accum_steps = 1;
    int validation_freq = 1;
    int patience = 0;              // early stopping; 0: off
    std::string execution_device;  // the device the run trained on
    bool strict = false;
};

// A checkpoint taken inside an epoch: the batches of the epoch already
// trained and the epoch's running sums, so the resumed epoch reports the same
// totals as an uninterrupted one.
struct TrainingEpochProgress {
    int epoch = 0;        // the epoch in progress
    int next_batch = 0;   // batches of it already trained
    float epoch_loss = 0.0f;
    float loss_weight_sum = 0.0f;
    std::uint64_t sample_count = 0;
    SequenceTagMetrics metrics;
};

// runtime.json: where the run is and what it has done.
struct TrainingResumeRuntime {
    int runtime_schema_version = kTrainingRuntimeSchemaVersion;  // as read: 1 for an older folder
    TrainingRunPlan plan;
    int completed_epoch = 0;
    int optimizer_step_count = 0;
    int scheduler_step_count = 0;
    float best_val_loss = 0.0f;       // +inf when no validation improved yet
    bool best_val_loss_set = false;
    int epochs_without_improvement = 0;
    std::int64_t model_seed = -1;      // < 0: unseeded run (resume not exact)
    std::int64_t dataloader_seed = -1;
    bool model_seed_drawn = false;     // the run drew its own seed
    bool dataloader_seed_drawn = false;
    bool data_order_exact = false;     // every batcher replays its epoch order
    std::string initialized_from;      // the checkpoint or weights file the run started from
    std::vector<float> loss_history, accuracy_history, mae_history, rmse_history;
    std::vector<float> val_loss_history, val_accuracy_history, val_mae_history, val_rmse_history;
    std::vector<double> learning_rate_history;
    std::optional<TrainingEpochProgress> in_epoch;  // set: taken inside an epoch
};

// Who the checkpoint belongs to; resume refuses a different graph or data.
struct RunIdentity {
    std::string run_id;
    std::string graph_json;             // snapshot stored with the checkpoint
    std::string dataset_manifest_json;  // the data files it trained on
    std::string graph_fingerprint;      // SHA-256 of graph_json
    std::string dataset_fingerprint;
    std::string partition_fingerprint;  // the resolved partition (dataset_partitions.h)
    std::string model_type = "executable_model";
    std::string optimizer_type;
    std::string loss_type;
    std::string scheduler_type;         // empty: no scheduler
};

// The Data Split a run trained with. Run Test reads the test part from it,
// so a model is never tested on rows or images it trained on when the graph's
// Data Split changed since.
struct CheckpointDataSplit {
    bool known = false;
    float train = 0.8f, val = 0.1f, test = 0.1f;
    bool stratified = false;
    int seed = 42;
    std::vector<std::string> excluded_files;  // images a Quality node left out
    // The Data Split's own Shuffle (on in checkpoints that did not record it).
    bool shuffle{true};
};

// preparation.json: how the run read its data (the run-level part of the
// preparation manifest). The role transform is the Train role's; its labels
// are `label_policy`.
struct PreparationManifest {
    std::shared_ptr<const LabelPolicy> label_policy;  // null: the run read no class label
    std::optional<RoleTransform> role_transform;      // null: the run's data has none (token windows)
    CheckpointDataSplit data_split;
};

struct TrainingCheckpointState {
    RunIdentity identity;
    TrainingResumeRuntime runtime;
    std::optional<TrainingSchedulerResumeState> scheduler;
    PreparationManifest preparation;
    CheckpointTokenizer tokenizer;  // empty: the run has no tokenizer
};

// Writes `directory` (it must not exist yet) and publishes its manifest
// last. The model's and optimizer's state is read to the host once.
bool SaveTrainingCheckpoint(const std::filesystem::path& directory, CheckpointKind kind, IExecutableModel& model,
                            const Optimizer& optimizer, const TrainingCheckpointState& state, std::string& error);

// What a checkpoint is, without loading tensors (listings and dialogs).
struct CheckpointSummary {
    CheckpointKind kind = CheckpointKind::Resume;
    int runtime_schema_version = 0;
    std::string run_id;
    int completed_epoch = 0;
    int next_batch = 0;  // > 0: taken inside epoch completed_epoch + 1
    float val_loss = 0.0f;
    bool val_loss_known = false;
    std::string saved_at;  // UTC, ISO 8601
    // Continues a run exactly (runtime schema 2); else why not.
    bool can_resume = false;
    std::string resume_refusal;
};

// An opened checkpoint: every payload's SHA-256 verified, runtime.json,
// preparation.json and the tokenizer read.
class CheckpointView {
public:
    const std::filesystem::path& Path() const { return path_; }
    const CheckpointSummary& Summary() const { return summary_; }
    // The weights alone (testing, warm start, generation): names, shapes and
    // types must match the model's exactly; on failure the model is unchanged.
    bool LoadModel(IExecutableModel& model, std::string& error) const;
    // Everything a run continues from: the model, the optimizer, and the
    // checkpoint's state (runtime, scheduler, preparation, identity). Refused
    // for a checkpoint that cannot resume (Summary().resume_refusal).
    bool LoadTrainingState(IExecutableModel& model, Optimizer& optimizer, TrainingCheckpointState& state,
                           std::string& error) const;
    const PreparationManifest& Preparation() const { return state_.preparation; }
    const CheckpointTokenizer& Tokenizer() const { return state_.tokenizer; }
    const RunIdentity& Identity() const { return state_.identity; }
    const TrainingResumeRuntime& Runtime() const { return state_.runtime; }
    // The kept decision (ModelDecision JSON), or empty.
    std::string Decision() const;

private:
    friend std::optional<CheckpointView> OpenCheckpoint(const std::filesystem::path& path, std::string& error);
    std::filesystem::path path_;
    CheckpointManifestV2 manifest_;
    CheckpointSummary summary_;
    TrainingCheckpointState state_;
};

std::optional<CheckpointView> OpenCheckpoint(const std::filesystem::path& path, std::string& error);

// A run folder's checkpoint: the newest complete resume checkpoint.
enum class RunCheckpoint { LatestResume };
std::optional<std::filesystem::path> FindRunCheckpoint(const std::filesystem::path& run_folder, RunCheckpoint which);
// Keeps the newest `keep_resume` resume checkpoints of a run folder.
void PruneRunCheckpoints(const std::filesystem::path& run_folder, int keep_resume);

// Writes (an empty `decision_json`: removes) the kept decision of a
// checkpoint folder: decision.json beside the manifest. "" when written,
// else why not.
std::string WriteCheckpointDecision(const std::filesystem::path& checkpoint, const std::string& decision_json);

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

// Epoch seed derived from a run seed (SplitMix64 of seed and epoch).
std::uint64_t TrainingEpochSeed(std::uint64_t run_seed, int epoch);
// Batch seed within an epoch (a resumed batch draws the same numbers).
std::uint64_t TrainingStepSeed(std::uint64_t run_seed, int epoch, int batch);

}  // namespace cyxwiz
