#pragma once

// What the screens say about what an RL run keeps of itself (TOFIX262 RL-3,
// the approved drawing "RL run checkpoints"). On the RL Training Dashboard:
// when the run was saved and its best so far, the comparison of its best
// policy with its last one, the choice between the two, and the card for the
// graph's last run when that was cut off. In Train > Resume a run...: the RL
// runs of the graph's folder. The facts are core/rl's (rl_training_run.h,
// rl_checkpoint.h). Pure data in and out: no ImGui, no file, no plugin call.

#include "resume_run_presentation.h"
#include "rl/rl_checkpoint.h"
#include "rl/rl_training_run.h"

#include <cstdint>
#include <ctime>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz::rl_keeping {

enum class Tone { Plain, Faint, Good, Caution, Error };

// A time as the computer's clock shows it; tests give their own
using LocalTime = std::tm (*)(std::time_t);
std::tm SystemLocalTime(std::time_t utc);
// "2026-12-26T14:32:10Z", as a checkpoint writes its time; -1 when it is not one
std::time_t UtcTime(const std::string& text);

// ---------------------------------------------------------------- the run on the dashboard

enum class End { None, Finished, Stopped, Failed };

// What the run says of itself, asked every frame
struct RunFacts {
    std::string learner = "PPO";
    bool by_steps = false;  // SAC, TD3, DQN: a place in the run is named by its steps
    bool training = false;  // it trains now (false while it compares, and after)
    bool paused = false;    // ... and is paused: no checkpoint is written until it is resumed
    End end = End::None;
    int save_minutes = 0;   // the node's Save every; 0: only at Stop and at the end
    int64_t total_steps = 0;  // the node's Total steps; 0: not known
    rl::RLTrainingRun::Saved saved;
    rl::RLTrainingRun::Best best;
    rl::RLTrainingRun::ResumedFrom resumed;
    rl::RLTrainingRun::BestOrLast compared;
    rl::RLTrainingRun::TwoPolicies policies;
    // The policy Play policy, Save policy... and Evaluate use is not this run's: the file it was
    // loaded from since. Empty: it is this run's.
    std::string other_policy;
    std::time_t now = 0;    // UTC
};

// Under the header's lines: "Resumed at update 137, with new episodes. Saved
// 1 minute ago, at update 136. Best so far: 4812.0 at update 131." and Save now
struct KeptLine {
    std::string resumed;          // empty: a new run
    std::string resumed_tooltip;  // what goes on as it was, and what does not (and why not)
    std::string resumed_note;     // a newer checkpoint the run could not use, and why
    std::string saved;
    Tone saved_tone = Tone::Faint;
    std::string saved_tooltip;  // where on disk
    std::string best;
    bool save_now = false;  // the link is shown: the run trains and writes checkpoints
    bool save_now_enabled = false;
    std::string save_now_label;  // "Save now"; once asked "Saves at the next update", then "Saving..."
    std::string save_now_tooltip;
    // Why Clear all... is not offered though the training has ended (its two policies are being
    // compared: the card with Skip and the choice after it would go too); empty when it is
    std::string clear_blocked;
    bool Shown() const { return !resumed.empty() || !saved.empty() || !best.empty(); }
};
KeptLine BuildKeptLine(const RunFacts& facts);

// The run's end, while its best policy and its last one are played
struct Comparison {
    bool shown = false;
    std::string title;    // "Which policy to keep"
    std::string text;     // "Plays the best one (update 131) and the last one (update 250) on the same 100 starts, ..."
    double progress = 0;  // 0..1
    std::string count;    // "64 of 200 episodes"
    std::string skip;     // "Skip, keep the last"
    std::string skip_tooltip;
};
Comparison BuildComparison(const RunFacts& facts);

// After the run: its two policies, and the one Play policy, Save policy...
// and Evaluate use
struct Candidate {
    bool best = false;        // the row's policy: the best one (else the last one)
    std::string name;         // "Best", "Last"
    std::string where;        // "update 131, 536,576 steps"; the last one of a run that trained them all: "update 250, all 1,024,000 steps"
    std::string tooltip;      // which policy the row is, and what choosing it does
    std::string value;        // "4790.0"
    std::string value_label;  // "mean return", or "mean return in training" when the two were not played
    // Played: where the middle half of its episodes lies and their median,
    // 0..1 across the bar both rows share
    bool has_range = false;
    double from = 0, to = 0, mark = 0;
    std::string range_tooltip;
    bool chosen = false;
};
struct Choice {
    bool shown = false;
    std::string title;            // "The best policy is kept: it did better on the same 100 starts"
    std::vector<Candidate> rows;  // Best, then Last
    std::string difference;       // the two start by start, or why they were not played
    Tone difference_tone = Tone::Faint;
    std::string note;  // "Play policy, Save policy... and Evaluate use the chosen one. ..."
    Tone note_tone = Tone::Faint;  // a caution when a policy loaded since is the one in use
};
Choice BuildChoice(const RunFacts& facts);

// ---------------------------------------------------------------- a run that was cut off

// The graph's last run, when it did not end: offered when the graph is opened
struct CutOff {
    bool shown = false;
    std::filesystem::path run_folder;  // to go on with
    std::filesystem::path checkpoint;  // its newest
    std::filesystem::path policy;      // the policy file that checkpoint holds
    std::string pill;   // "Cut off"
    std::string title;  // "The last run of this graph did not end"
    std::string line;   // "PPO on HalfCheetah × 16, saved today at 14:32: update 136 of 250, 557,056 steps, mean return 4540.0."
    std::string resume, play, others, not_now;  // the buttons: "Resume", "Play its policy", "Other runs...", "Not now"
    std::string resume_tooltip, play_tooltip, others_tooltip, not_now_tooltip;
};
// `runs`: the graph's runs folder as listed (rl::ListCheckpointedRuns: the
// run saved last first). `fits`: the run's plan is the plan of the graph on
// the canvas. The graph's last run is the first that fits.
CutOff BuildCutOff(const std::vector<rl::RunCheckpointInfo>& runs,
                   const std::function<bool(const rl::RunCheckpointInfo&)>& fits, std::time_t now,
                   LocalTime local = SystemLocalTime);

// ---------------------------------------------------------------- Train > Resume a run...

// What the graph on the canvas would train now
struct GraphNow {
    bool compiles = false;        // it is an RL graph that compiles
    std::string problem;          // why not, when it does not
    int64_t total_steps = 0;      // its learner's Total steps
    // The run's plan is the graph's (rl::RunPlanDifferences finds nothing)
    std::function<bool(const rl::RunCheckpointInfo&)> fits;
    // Why it cannot go on with a run (rl::ResumeProblem), empty when it can
    std::function<std::string(const rl::RunCheckpointInfo&)> resume_problem;
};

// One row per run of `folder` (rl::ListCheckpointedRuns), the run saved last
// first: what it continues at, whether the graph on the canvas can go on with
// it, and whether that is exact. A row's `path` is the run's folder.
ResumeRunList BuildResumeRunList(const std::filesystem::path& folder, const std::vector<rl::RunCheckpointInfo>& runs,
                                 const GraphNow& now, LocalTime local = SystemLocalTime);

// The list of a folder whose runs could not be listed (`why`: the error): no
// row, and the reason where an empty folder says how a run comes to have one
ResumeRunList UnlistedResumeRuns(const std::filesystem::path& folder, const std::string& why);

// "HalfCheetah PPO, 26 Dec 14:22": the environment, the learner and when the
// run started (its id holds the time); the folder's name when it holds none
std::string RunName(const rl::RunCheckpointInfo& run, LocalTime local = SystemLocalTime);

}  // namespace cyxwiz::rl_keeping
