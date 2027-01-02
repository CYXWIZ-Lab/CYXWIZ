#pragma once

// A training run's checkpoints: what a run of PPO, SAC, TD3 or DQN needs to go
// on after a Stop, a crash or a power cut (TOFIX262 RL-3). One folder per
// checkpoint in the run's own folder, named by the run's steps:
//
//   <run folder>/steps-0000412672/
//       model/policy.cyxmodel      the policy file itself: networks, optimizers, statistics, the run's reports
//       rl_runtime.json            where the run is: counts, random state, last episodes, what it was compiled as
//       copies.bin                 the environment's copies in the middle of their episodes (when it saves them)
//       replay/rows-<first>-<count>.bin   the replay buffer's transitions (SAC, TD3, DQN)
//       best/policy.cyxmodel       the best policy so far, when the run keeps one
//       graph.cyxgraph             the graph as saved
//       manifest.json              checkpoint v2 (checkpoint_manifest.h), written last
//
// The manifest is the commit: a folder without it (a run killed while it
// wrote) is no checkpoint, and the one before it stays. A checkpoint adds only
// the transitions since the one before; the older ones are hard links to that
// one's files (copies where the file system has no links), so the kept
// checkpoints together hold the buffer once. Checkpoints set aside when a run
// goes on from an earlier one ("older-steps-...") are left for the user. Every file's size and SHA-256 are
// in the manifest and are checked before a run goes on from it.
//
// `<run folder>/ended.json` says how the run ended. A run folder with
// checkpoints and without it was cut off, or trains now: the process that
// trains a run holds `<run folder>/run.lock` (core/exclusive_file.h), so one
// process trains a run at a time.
//
// The thread that trains only copies (RunCheckpointContents); RunCheckpointWriter
// writes on its own thread. GUI-free.

#include "../rl_graph_compile.h"
#include "replay_buffer.h"
#include "run_progress.h"
#include "trained_policy.h"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::rl {

// ---------------------------------------------------------------- the plan

// What a run was compiled as, as JSON text: the learner and its settings, the
// environment with its settings, copies, observations, actions, reward terms
// and endings, and each network's layers. Under "free": what a run that goes
// on may change (the total steps, the return to stop at, how often it reports).
std::string RunPlanJson(const RLTrainingConfiguration& config);
// What of a saved run's plan differs from the plan now, one line each ("PPO
// batch_size: 64 in the saved run, 128 now"); empty: the run can go on. A
// learner's setting that one of them lacks (a run saved before the setting
// existed) counts as its default. A plan that cannot be read is one line too.
std::vector<std::string> RunPlanDifferences(const std::string& saved_plan_json, const std::string& plan_json_now);

// ---------------------------------------------------------------- writing

// The best policy of a run so far: its networks and statistics without the optimizers
struct BestPolicy {
    PolicySnapshot snapshot;
    int update = 0;  // PPO: the update; SAC, TD3, DQN: the report
    int64_t steps = 0;
    float mean_return = 0.0f;  // over its last 100 episodes
};

// One checkpoint in host memory, made between two updates by the thread that trains
struct RunCheckpointContents {
    PolicySnapshot policy;
    std::vector<PpoUpdateMetrics> updates;         // PPO's run so far, every part of it
    std::vector<OffPolicyUpdateMetrics> reports;   // SAC's, TD3's or DQN's
    std::string compute_path_json;
    float mean_return = std::numeric_limits<float>::quiet_NaN();
    RunProgress progress;
    // SAC, TD3, DQN: the buffer's transitions from `replay_first` on, row-major
    // (ReplayBuffer::Read). The ones before it are in the checkpoint before
    // (RunCheckpointWriter::ReplaySavedUntil).
    int64_t replay_capacity = 0;
    size_t replay_width = 0;
    int64_t replay_first = 0;
    std::vector<float> replay_rows;
    std::shared_ptr<const BestPolicy> best;  // null: the run keeps none (yet)
    double seconds = 0.0;                    // trained so far, over every part of the run
    std::string why;                         // "timed", "asked", "stop", "end": recorded, not read back
};

// A replay segment as a checkpoint lists it
struct ReplaySegment {
    std::string file;  // relative to the checkpoint's folder
    int64_t first = 0;
    int64_t count = 0;
    uint64_t bytes = 0;
    std::string sha256;
};

// What of a written checkpoint the next one can share
struct RunCheckpointIndex {
    std::filesystem::path folder;
    std::vector<ReplaySegment> replay;
    int best_update = 0;  // 0: it holds no best policy
    uint64_t best_bytes = 0;
    std::string best_sha256;
};

// What stays the same over a run
struct CheckpointedRun {
    std::filesystem::path folder;  // the run's own: <checkpoints folder>/<run id>
    std::string run_id;
    std::shared_ptr<const RLTrainingConfiguration> config;
    std::string graph_json;
};

// "steps-0000412672"
std::string RunCheckpointName(int64_t steps);

// Writes one checkpoint folder and publishes its manifest last. previous: the
// checkpoint before it in this run, or null; its replay segments still in the
// buffer and its best policy, when it is still the best, are linked. A
// checkpoint of these steps that exists is left as it is (true, with its
// index when it is `previous`). False with the reason; the folder is removed.
bool WriteRunCheckpoint(const CheckpointedRun& run, const RunCheckpointContents& contents,
                        const RunCheckpointIndex* previous, RunCheckpointIndex& written, std::string& error);

// Removes the run's checkpoints but its newest `keep`, and every steps-* folder
// without a manifest (a write that was cut) but `writing`.
void KeepNewestRunCheckpoints(const std::filesystem::path& run_folder, int keep,
                              const std::filesystem::path& writing = {});

// How the run ended ("finished", "stopped", "failed", with what it said), for
// the next session; ClearRunEnded when it goes on. Gives the time it wrote
// (empty: it could not write).
std::string MarkRunEnded(const std::filesystem::path& run_folder, const std::string& state, const std::string& message);
void ClearRunEnded(const std::filesystem::path& run_folder);
// Which of its two policies an ended run kept ("best" or "last"), into what
// MarkRunEnded wrote at `at`. Left alone when the folder says another end by
// now (a run went on from it since).
void NoteRunKept(const std::filesystem::path& run_folder, const std::string& at, const std::string& kept);
// The file the process that trains the run holds while it does
std::filesystem::path RunLockFile(const std::filesystem::path& run_folder);
// The graph a checkpoint holds, as it was saved: a .cyxgraph file to read or open
std::filesystem::path RunCheckpointGraphFile(const std::filesystem::path& checkpoint_folder);
// The policy file a checkpoint holds: its last policy, or its best one (a
// checkpoint of a run that kept none apart from the last has no such file)
std::filesystem::path RunCheckpointPolicyFile(const std::filesystem::path& checkpoint_folder, bool best = false);

// Writes checkpoints on its own thread, one at a time, and prunes after each.
class RunCheckpointWriter {
public:
    // keep: the checkpoints kept (1 or more)
    RunCheckpointWriter(CheckpointedRun run, int keep);
    ~RunCheckpointWriter();  // ends the write in hand first
    RunCheckpointWriter(const RunCheckpointWriter&) = delete;
    RunCheckpointWriter& operator=(const RunCheckpointWriter&) = delete;

    // A run that goes on: the checkpoint it started from is the one before its first
    void StartFrom(RunCheckpointIndex previous);

    // False while one is being written: the run skips a save that is due, and
    // waits (Wait) for the ones that must be written
    bool Free() const;
    // The transitions before this are in the last checkpoint written (0: none
    // are): the next contents hold the buffer's from here on
    int64_t ReplaySavedUntil() const;
    // Returns at once when Free; else when the one in hand is written
    void Write(std::unique_ptr<RunCheckpointContents> contents);
    // Until nothing is being written
    void Wait();

    struct Result {
        std::filesystem::path folder;  // empty: nothing was written yet
        int update = 0;
        int64_t steps = 0;
        std::string saved_utc;
        std::string error;  // of the last write: empty when it was written
        int written = 0;    // checkpoints written by this writer
    };
    Result Last() const;

private:
    void Work();

    const CheckpointedRun run_;
    const int keep_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::unique_ptr<RunCheckpointContents> next_;
    bool writing_ = false;
    bool quit_ = false;
    bool has_previous_ = false;
    RunCheckpointIndex previous_;
    int64_t replay_saved_until_ = 0;
    Result last_;
    std::thread worker_;
};

// ---------------------------------------------------------------- reading

// A checkpoint by its manifest and rl_runtime.json alone (no payload is hashed)
struct RunCheckpointInfo {
    std::filesystem::path folder;
    std::string run_id;
    std::string learner;      // "PPO"
    std::string environment;      // short id for display
    std::string environment_key;  // qualified key for opening the environment
    std::string saved_utc;
    std::string engine_version;
    std::string backend_version;
    int64_t steps = 0;
    int64_t total_steps = 0;  // the saved run's
    int update = 0;
    int copies = 0;  // the environment's copies it trained on
    // PPO: the steps of one update, of all the copies together; 0: SAC, TD3
    // and DQN, whose reports are named by their steps
    int64_t steps_per_update = 0;
    // SAC, TD3, DQN: the steps of random actions before they learn (a run
    // saved before them holds untrained networks); 0: PPO
    int64_t learning_starts = 0;
    bool same_copies = false;  // it holds the environment's copies: a run goes on with the same bits
    float mean_return = std::numeric_limits<float>::quiet_NaN();
    int best_update = 0;  // 0: none kept
    int64_t best_steps = 0;
    float best_mean_return = std::numeric_limits<float>::quiet_NaN();
    double seconds = 0.0;
    std::string plan_json;
    // SAC, TD3, DQN: a Stop cut a training call, which the run finishes first when it goes on
    bool call_cut = false;
    // How the run ended ("finished", "stopped", "failed"), or empty: it was
    // cut off, or a process trains it now (`training`: it holds the run's lock)
    std::string ended;
    std::string ended_message;  // what the run said at its end (a failed run: why)
    // An ended run with a best policy apart from its last one: the one it kept
    // ("best", "last"). Empty: it has the one policy, or did not end.
    std::string kept;
    bool training = false;
};

// The run folder's checkpoints, newest first. A folder whose manifest or
// rl_runtime.json is missing or cannot be read is left out.
std::vector<RunCheckpointInfo> ListRunCheckpoints(const std::filesystem::path& run_folder);
// Each run folder of `checkpoints_folder` that holds one, by its newest; the run saved last comes first
std::vector<RunCheckpointInfo> ListCheckpointedRuns(const std::filesystem::path& checkpoints_folder);
// What a run can go on from when it is given `path`: a run's folder gives its
// checkpoints, newest first; one checkpoint gives itself. Empty: neither.
std::vector<RunCheckpointInfo> ResumeCandidates(const std::filesystem::path& path);
// Why a run compiled as `config` cannot go on from `checkpoint`, in a
// sentence, or empty when it can: the first thing that differs from the saved
// run's plan (and how many more do), or that the run has trained all its steps.
std::string ResumeProblem(const RunCheckpointInfo& checkpoint, const RLTrainingConfiguration& config);

// A checkpoint opened to go on from: every payload's size and SHA-256 checked
struct OpenedRunCheckpoint {
    RunCheckpointInfo info;
    RunProgress progress;
    std::filesystem::path policy_file;
    std::filesystem::path best_policy_file;  // empty: none
    // The checkpoint was written with a best policy whose file is gone or
    // changed: the run goes on without it (0: it holds what it was written with)
    int best_update_lost = 0;
    int64_t replay_capacity = 0;
    size_t replay_width = 0;
    RunCheckpointIndex index;  // for the writer of the run that goes on (RunCheckpointWriter::StartFrom)
};
// False with the reason, which names the file that is missing or changed
bool OpenRunCheckpoint(const std::filesystem::path& folder, OpenedRunCheckpoint& out, std::string& error);

// The checkpoint's transitions into an empty buffer of its capacity and width
// (the thread that trains, on its device)
bool FillReplay(const OpenedRunCheckpoint& checkpoint, ReplayBuffer& buffer, std::string& error);

// Before a run goes on from `checkpoint`: the run folder's later checkpoints
// are set aside ("older-steps-..."), so the run can write those steps again
bool SetAsideLaterRunCheckpoints(const std::filesystem::path& checkpoint, std::string& error);

}  // namespace cyxwiz::rl
