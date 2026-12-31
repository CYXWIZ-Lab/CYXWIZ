#pragma once

// Check task: before a training, an environment is stepped with a short fixed
// trace of actions and what it does is held against its contract
// (plugin/interfaces/i_environment_provider.h). Two runs of two copies go side
// by side from one seed, in batches made for the check: a training's copies
// are never touched. Results only, no screen. cyxwiz-plugin-check runs it on
// every environment of a plugin.

#include "../../plugin/interfaces/i_environment_provider.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace cyxwiz::rl {

// Enough actions to reach the 1,000-step limit many tasks have
inline constexpr int kTaskCheckSteps = 1100;
// Copies in each of the two runs
inline constexpr int kTaskCheckCopies = 2;

struct TaskCheckSpec {
    std::string environment_key;  // "<provider>:<id>"
    std::map<std::string, std::string> settings{};
    uint64_t seed = 1;
    // At most: the check ends sooner once it has taken 100 steps, tried every
    // action and seen an episode end
    int steps = kTaskCheckSteps;
    // Wall clock, making the copies included. Looked at between calls into the
    // environment: a call that never returns cannot be ended from outside.
    std::chrono::milliseconds time{20000};
};

enum class TaskCheckId {
    Starts,       // it can be made and reset
    Steps,        // every step succeeds
    Finite,       // observations, rewards and final observations are finite
    SameSeed,     // the same seed and actions give the same run
    Actions,      // each action was tried: its middle, its bounds, or each choice
    Ends,         // episodes end as described, with a final observation and a reason it names
    RewardTerms,  // the named terms add up to the reward
};

enum class TaskCheckOutcome {
    Passed,
    Failed,
    NotChecked,  // the check ended first, or the trace did not get there
    NotNeeded,   // the environment has nothing of the kind
};

struct TaskCheckFinding {
    TaskCheckId id = TaskCheckId::Starts;
    std::string checked;  // "Same seed, same run"
    TaskCheckOutcome outcome = TaskCheckOutcome::NotChecked;
    std::string text;  // what was found, with its numbers, or why it was not checked
};

enum class TaskCheckStop {
    Finished,
    Cancelled,
    OutOfTime,
    Failed,  // what went wrong left nothing to go on with
};

// The first episode of the first run to end
struct TaskCheckEnd {
    int copy = 0;
    int step = 0;         // counted from 1
    bool cut = false;     // by the step limit; else it terminated
    std::string ending;   // the ending's name; empty: cut, or not named
};

enum class TaskCheckVerdict { Passed, Failed, Partly };

struct TaskCheckResult {
    std::vector<TaskCheckFinding> findings;  // one of each TaskCheckId, in its order
    TaskCheckStop stopped = TaskCheckStop::Finished;
    int steps = 0;     // that both runs took
    int episodes = 0;  // that ended in the first run
    std::optional<TaskCheckEnd> first_end;
    std::string first_end_text;  // "Copy 0 ended first, at step 35: tipped_over."
    double seconds = 0.0;

    const TaskCheckFinding& Of(TaskCheckId id) const { return findings.at(static_cast<size_t>(id)); }
    // Partly: nothing failed, and something was not checked or the check was cut short
    TaskCheckVerdict Verdict() const;
};

// Blocks until it is done: call it on a worker thread. Its copies are released
// before it returns, however it ends. `stop` is looked at between the calls into
// the environment. `on_step` is called on the same thread with the steps done.
TaskCheckResult RunTaskCheck(const TaskCheckSpec& spec, std::stop_token stop = {},
                             std::function<void(int steps)> on_step = {});

// The same action for every copy, [copies x action_size]: `which` 0 is the
// middle, 1 the low and 2 the high bound of each action, with finite values in
// place of the bounds an action does not have; for a choice, that one. An action
// with fewer to try starts again.
std::vector<float> TaskCheckActions(const plugin::PluginEnvironmentInfo& info, int copies, int which);

// An action's bounds as finite numbers. The largest float is how some
// environments write "no bound"; a learner's first actions for one are around 0
// and a few units wide, so that is what stands in.
struct ActionRange {
    double low = 0.0, high = 0.0;
    bool stands_in = false;  // a bound is not the environment's
};
ActionRange FiniteActionRange(float low, float high);

}  // namespace cyxwiz::rl
