#pragma once

// One run of a compiled RL graph (TOFIX195 S4.3; SAC since TOFIX216 S4, TD3
// and DQN after it): on a worker thread it creates the environment copies from
// the plugin environment registry, builds the graph's networks (PPO: policy
// and value, SB3's initialisation; SAC, TD3: the actor, twin critics and their
// targets; DQN: the Q network and its target; PyTorch's initialisation) and
// trains them with PpoTrainer, SacTrainer, Td3Trainer or DqnTrainer. The UI thread starts, pauses
// and stops it and drains its reports. A finished or stopped run keeps its
// trained policy (TOFIX195 S5) until the next Start. Engine side: it links the
// plugin host.
//
// What the run keeps of itself (TOFIX262 RL-3, rl_checkpoint.h): given a
// folder, it writes a checkpoint every few minutes and at its end, without
// holding the training up, and a later run goes on from one. It keeps the
// policy of its highest mean return, and at its end plays that one and the
// last one on the same starts and keeps the better.

#include "../compute_path_record.h"
#include "../exclusive_file.h"
#include "../execution_device_context.h"
#include "../rl_graph_compile.h"
#include "policy_evaluation.h"
#include "ppo_trainer.h"
#include "rl_checkpoint.h"
#include "sac_trainer.h"
#include "trained_policy.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::plugin {
class EnvironmentBatch;
}

namespace cyxwiz::rl {

class RLTrainingRun {
public:
    enum class State { Idle, Running, Finished, Stopped, Failed };

    RLTrainingRun() = default;
    ~RLTrainingRun();
    RLTrainingRun(const RLTrainingRun&) = delete;
    RLTrainingRun& operator=(const RLTrainingRun&) = delete;

    // Where a run keeps its checkpoints, and what it goes on from
    struct Storage {
        // The folder the run's own folder is made in, "<checkpoints>/<run id>".
        // Empty, or with the run's `keeping.keep` at 0: nothing is written.
        std::filesystem::path checkpoints;
        // A run's folder (its newest checkpoint that can be used) or one
        // checkpoint: the run goes on from it, in that run's folder. The graph
        // must be the one the run was trained with; its total steps, the
        // return to stop at and the report interval may differ.
        std::filesystem::path resume;
    };

    // False with the reason while a run is active. graph_json: the graph as
    // saved, kept with the trained policy. A run that cannot go on from
    // `storage.resume` is refused here when its plan or its steps say so, and
    // fails (Message) when its files do.
    bool Start(std::shared_ptr<const RLTrainingConfiguration> config, std::string graph_json, std::string& error);
    bool Start(std::shared_ptr<const RLTrainingConfiguration> config, std::string graph_json, const Storage& storage,
               std::string& error);
    // Ends the training; while the run compares its best policy with its last
    // one (Compared), ends that instead and the last one is kept
    void Stop();
    // Stop, and return once the worker has ended (nothing steps the
    // environment any more: its plugin may shut down)
    void StopAndWait();
    void Pause();
    void Resume();

    bool Active() const { return state_ == State::Running; }
    // True while any run in this process trains (its worker is between start
    // and end): what the runtime truth reports as an RL training
    static bool AnyActive();
    bool Paused() const { return paused_; }
    // A PPO run's part of its update now: learning from the rollout, or
    // collecting it (false). SAC, TD3 and DQN learn between their steps, too
    // often to show: always false.
    bool Learning() const { return learning_.load(std::memory_order_relaxed); }
    State GetState() const { return state_; }
    std::string Message() const;  // why it failed, or how it ended
    // While the run waits for its GPU (another training run holds it): what to
    // tell the user; empty otherwise
    std::string Waiting() const;
    const RLTrainingConfiguration* Config() const { return config_.get(); }

    // A PPO run's updates since the last call (UI thread)
    std::vector<PpoUpdateMetrics> TakeUpdates();
    // An off-policy run's reports (SAC's, TD3's or DQN's) since the last call (UI thread)
    std::vector<OffPolicyUpdateMetrics> TakeOffPolicyReports();

    // The policy of the last finished or stopped run, or of one that failed
    // with sound networks: a PPO run that ended on a NaN or infinite gradient
    // (its last good update), a SAC, TD3 or DQN run that ended on a number of
    // the environment's that is not finite (as before that step). Null
    // otherwise. The run's last policy, or its best one when that is kept
    // (Compared, KeepBest).
    std::shared_ptr<TrainedPolicy> Trained() const;

    // ---- What the run keeps of itself

    // Its checkpoints
    struct Saved {
        bool on = false;                   // the run writes checkpoints
        std::filesystem::path run_folder;  // its own folder
        std::filesystem::path folder;      // the last checkpoint; empty: none yet
        int update = 0;                    // PPO: the update; SAC, TD3, DQN: the report
        int64_t steps = 0;
        std::string saved_utc;
        std::string error;    // why the last one was not written; empty when it was
        bool saving = false;  // one is being written now
        bool asked = false;   // SaveNow was called: the next update (report) writes one
    };
    Saved SavedSoFar() const;
    // A checkpoint at the next update (report), whatever the interval
    void SaveNow();

    // The best policy so far: the one of the highest mean return over 100
    // episodes. A mean over fewer does not count, so a run with fewer has none.
    struct Best {
        int update = 0;  // 0: none yet
        int64_t steps = 0;
        float mean_return = std::numeric_limits<float>::quiet_NaN();
    };
    Best BestSoFar() const;

    // The run's end, when its best policy is not its last one: both are played
    // on the same starts, without exploration, and the better one is kept. A
    // difference inside chance (two standard errors of the difference, start
    // by start) keeps the last one, which has trained longer.
    struct Played {
        int update = 0;
        int64_t steps = 0;
        // Over its episodes: the mean return, the lowest and highest, and the
        // quartiles (the middle half lies between `quarter` and `three_quarters`)
        double mean = 0.0, lowest = 0.0, quarter = 0.0, median = 0.0, three_quarters = 0.0, highest = 0.0;
    };
    struct BestOrLast {
        enum class State { None, Playing, Done, Skipped, Failed };
        State state = State::None;
        int played = 0, total = 0;  // episodes, of both together
        Played best, last;          // Done
        ReturnDifference difference;  // Done: the last one's return less the best one's
        bool within_chance = false;   // Done
        bool keeps_best = false;      // which one Trained gives; KeepBest changes it
        std::string message;          // Failed: why
    };
    BestOrLast Compared() const;
    bool Comparing() const { return comparing_.load(std::memory_order_relaxed); }
    // Ends the comparison; the last policy is kept
    void SkipComparison();
    // After the run: Trained gives the best policy (true) or the last one, and
    // the run's folder says which. False when the run kept no best policy
    // apart from its last one.
    bool KeepBest(bool best);
    // After the run, when it kept a best policy apart from its last one: the
    // two as the training saw them (where each was, and the mean return of the
    // last 100 episodes there), and which one Trained gives
    struct TwoPolicies {
        bool two = false;
        Best best, last;
        bool keeps_best = false;
    };
    TwoPolicies Policies() const;

    // Where a run that goes on started from
    struct ResumedFrom {
        bool resumed = false;
        int update = 0;  // of the checkpoint: the run goes on with the next
        int64_t steps = 0;
        bool same_copies = false;  // the environment's copies go on in their episodes; false: they start new ones
        std::string copies_note{};  // why they start new ones although the checkpoint holds them; empty: it does not
        std::string note{};         // a newer checkpoint that could not be used, and why
    };
    ResumedFrom Resumed() const;

    // Seconds trained so far, over every part of a run that went on; a pause
    // and the comparison at the end do not count
    double Seconds() const;

    // Watching the run while it trains (TOFIX212 P5), applied by the worker
    // between updates (an off-policy run, SAC, TD3 or DQN: between reports). Preview: the policy is
    // copied every `every_updates` updates (reports) (and at the first one
    // after Preview is chosen) for a preview to play beside training; training
    // is not changed. RawCopy: the plugin's view follows copy 0 of the
    // training itself. UI thread.
    enum class Watch { Off = 0, Preview = 1, RawCopy = 2 };
    void SetWatch(Watch watch, int every_updates);
    void TakeNetworksNow();  // copy at the next update, whatever the interval
    // The preview's own policy on the run's device, made at the first copy
    // (null before, and after the next Start)
    std::shared_ptr<TrainedPolicy> PreviewPolicy() const;
    // At a preview episode's start (the preview's thread): the newest copy
    // into `policy` when it is newer than `update`; then update and steps say
    // which networks it plays.
    bool RefreshPreview(TrainedPolicy& policy, int& update, long long& steps);
    // The update and steps of the networks the preview policy holds now (0:
    // none put in yet): a preview started again plays them until the next copy
    void PreviewHolds(int& update, long long& steps) const;

    // The device the run trains on: the user's route from Preferences >
    // Devices under the session's execution policy, as supervised training resolves it
    // (run_execution_device). Not valid before the run's preflight.
    ExecutionDeviceContext Device() const;

    // The run's compute path record (compute_path_record.h): per part, what
    // the registry of record expects on the requested device, what the run's
    // placement plan placed it on, and what ran so far with the dispatch's
    // counts. Its plan-only form before the first update; empty before the
    // run's preflight. After the run it is the run's final record.
    ComputePathRecord ComputeRecord() const;

private:
    // Joins the plan with the parts an update reported, as the run's record
    void FollowComputeRecord(const std::vector<ComputePathPart>& parts, bool ended);

    // A copy of the policy for the preview (PPO's policy, SAC's or TD3's actor, DQN's Q network)
    struct PreviewNetworks {
        std::map<std::string, Tensor> parameters;
        Tensor log_std;  // a continuous PPO policy's; empty otherwise
        std::unique_ptr<VecNormalize> normalizer;
        int update = 0;
        long long steps = 0;
    };

    State Run();
    // What a report gives to keep: where the run is, and how its policy is copied
    struct KeepNow {
        int number = 0;  // PPO: the update; SAC, TD3, DQN: the report
        int64_t steps = 0;
        float mean_return = std::numeric_limits<float>::quiet_NaN();
        // The mean is of a full 100 episodes the learner's own policy played: it can be the run's best
        bool counts = false;
        const RunProgress* progress = nullptr;  // where the trainer is (null: it notes none)
        const ReplayBuffer* buffer = nullptr;   // SAC, TD3, DQN
        // The trainer's Parts; optimizers: with their states
        std::function<bool(PolicyParts&, std::string&, bool optimizers)> parts;
        const std::vector<PpoUpdateMetrics>* updates = nullptr;  // the run so far
        const std::vector<OffPolicyUpdateMetrics>* reports = nullptr;
    };
    // Before the environment is made: the run's own folder, taken, and its
    // writer; for a run that goes on, its checkpoint opened (the newest one
    // whose files are whole). False with the reason.
    bool PrepareKeeping(const std::string& run_id, std::string& error);
    std::filesystem::path RunFolder() const;  // the run's own folder; empty: it keeps none
    // The folder is this process's to write: its lock, taken. busy: another
    // process, or another run of this one, trains in it.
    bool TakeRunFolder(const std::filesystem::path& folder, bool& busy, std::string& error);
    // A run that goes on: its checkpoint's policy, with networks on this run's
    // device; and its best policy so far (null with the reason in `note`)
    std::unique_ptr<TrainedPolicy> LoadResumed(std::string& error);
    std::shared_ptr<const BestPolicy> LoadBest(std::string& note);
    // Right before the trainer trains: the clock starts
    void BeginTraining();
    // From the trainer (its BeforeFirstStep), when it has all it starts from:
    // a run that goes on sets its folder's later checkpoints aside and is no
    // longer one that ended. Until then the folder is as the run before left
    // it, so a run that cannot start changes nothing in it. False with the
    // reason.
    bool BeginWriting(std::string& error);
    void EndTraining();
    // From a report (the thread that trains, between two updates): a new best
    // policy is copied, and a checkpoint that is due is handed to the writer
    void KeepAfterReport(const KeepNow& now);
    // After the trainer returned, its networks as its last report left them:
    // the run's last checkpoint, written when this returns
    void KeepAtEnd(const KeepNow& now);
    // One checkpoint handed to the writer, which is free; `snapshot`: the
    // policy's copy when the caller has one. False (NotKept) when the policy
    // cannot be copied.
    bool HandOver(const KeepNow& now, const char* why, PolicySnapshot* snapshot);
    // A checkpoint that was due could not be handed to the writer: said in
    // the log and as the run's save error (SavedSoFar), and tried again after
    // the interval, not at every report. Keeping never ends a training.
    void NotKept(int64_t steps, const std::string& why);
    // How the run ended goes into its folder, which is let go. Before the
    // run's state says so: a run that has ended can be gone on from at once.
    void EndKeeping(const char* state, const std::string& message);
    // The run's record of what ran is closed: its outcome line (the log, the trace)
    void CloseComputeRecord();
    // The run's best policy as one to play, when it is not `last` (null then)
    std::shared_ptr<TrainedPolicy> BestToPlay(const TrainedPolicy& last);
    // Plays `best` and `last` on the same starts (Compared); true when the best one is kept
    bool CompareBestAndLast(const std::shared_ptr<TrainedPolicy>& best, const std::shared_ptr<TrainedPolicy>& last);
    // The learner's own training, between the shared start (device, trace,
    // environment) and end. `preview_network`: the preview's own policy
    // network, built before the run seeded its random engine. False with the
    // reason; `trained` stays null for a run stopped before it trained (PPO:
    // its first update; SAC, TD3, DQN: its first gradient step).
    bool TrainPpo(const std::shared_ptr<plugin::EnvironmentBatch>& batch, TrainingEnvironment env,
                  std::unique_ptr<IExecutableModel>& preview_network, std::shared_ptr<TrainedPolicy>& trained,
                  std::string& error);
    bool TrainOffPolicy(const std::shared_ptr<plugin::EnvironmentBatch>& batch, TrainingEnvironment env,
                        std::unique_ptr<IExecutableModel>& preview_network, std::shared_ptr<TrainedPolicy>& trained,
                        std::string& error);
    // Between two updates (reports), on the worker: the plugin's view follows
    // copy 0 of the training or not; true when the preview is due a copy
    bool WatchBetweenUpdates(plugin::EnvironmentBatch& batch, int number, int& last_watch, bool& raw_shown);
    // The view no longer follows the training (the run's end)
    static void EndRawWatch(plugin::EnvironmentBatch& batch, bool raw_shown);
    // The policy now, for the preview (the worker, between updates). The
    // first copy makes the preview policy from `network`; each copy then
    // waits for the preview's next episode (RefreshPreview).
    void CopyForPreview(std::unique_ptr<PreviewNetworks> next, const RLTrainingConfiguration& c,
                        std::unique_ptr<IExecutableModel>& network);
    // "PPO", "SAC", "TD3" or "DQN": the run's logs and trace
    const char* Learner() const;

    std::shared_ptr<const RLTrainingConfiguration> config_;
    std::string graph_json_;
    std::thread worker_;
    std::atomic<State> state_{State::Idle};
    std::atomic<bool> paused_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> learning_{false};  // Learning
    mutable std::mutex mutex_;  // guards the members below and the trainers
    std::vector<PpoUpdateMetrics> updates_;
    std::vector<OffPolicyUpdateMetrics> reports_;
    std::string message_;
    std::string waiting_;  // what to tell the user while it waits for its GPU
    PpoTrainer* trainer_ = nullptr;  // while Run trains PPO
    OffPolicyLoop* off_policy_ = nullptr;  // while Run trains SAC, TD3 or DQN
    std::shared_ptr<TrainedPolicy> trained_;
    ExecutionDeviceContext device_;
    ExecutionPlacementPlan plan_;             // what each part is placed on (rl_placement_plan.h)
    ComputePathRecord record_;                // the plan joined with what ran so far
    std::vector<ComputePathPart> last_parts_;  // of the last update

    // Watching (P5): the UI's choice, read by the worker
    std::atomic<int> watch_{0};
    std::atomic<int> watch_every_{20};
    std::atomic<bool> take_now_{false};
    // Guarded by mutex_: the preview's policy and the newest copy waiting for it
    std::shared_ptr<TrainedPolicy> preview_;
    std::unique_ptr<PreviewNetworks> preview_next_;
    int preview_holds_update_ = 0;  // the networks preview_ holds (RefreshPreview)
    long long preview_holds_steps_ = 0;

    // What the run keeps of itself: the worker's, but where said
    Storage storage_;                              // Start's
    CheckpointedRun run_;                          // its folder and name; empty: nothing is kept
    core::ExclusiveFile run_lock_;                 // held while the run uses its folder
    std::unique_ptr<OpenedRunCheckpoint> resume_;  // what the run goes on from
    bool began_ = false;                           // BeginWriting was reached: the run trains in its folder
    std::string ended_at_;                         // when the folder was told how the run ended; empty: it was not
    bool copy_failed_ = false;                     // the policy could not be copied (said once)
    int64_t last_save_ = 0;                        // when a checkpoint was last handed over (steady clock ticks)
    std::atomic<bool> save_now_{false};            // SaveNow
    std::atomic<bool> comparing_{false};           // Comparing
    // Guarded by mutex_
    std::unique_ptr<RunCheckpointWriter> writer_;  // null: nothing is written. The worker makes and ends it.
    Saved saved_;                                  // where it writes; after the run, its last checkpoint
    std::string keep_error_;                       // NotKept's reason; empty once a checkpoint is handed over
    std::shared_ptr<const BestPolicy> best_;       // set by the worker alone
    std::shared_ptr<TrainedPolicy> last_trained_;  // after the run: its last policy,
    std::shared_ptr<TrainedPolicy> best_trained_;  // and its best one when that is another (KeepBest)
    BestOrLast compared_;
    ResumedFrom resumed_;
    std::stop_source compare_stop_;
    // Seconds: this part of the run in steady clock ticks (0: not yet, not
    // ended), and how long it was paused
    double seconds_before_ = 0.0;
    int64_t part_started_ = 0, part_ended_ = 0, paused_since_ = 0, paused_total_ = 0;
};

}  // namespace cyxwiz::rl
