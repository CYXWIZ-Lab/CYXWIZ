#pragma once

// Plays trained policies, and simple baselines, on conditions someone chose,
// each on the same starts, and keeps every episode: its return, its length and
// how it ended. A condition is environment settings laid over each policy's
// own. It knows nothing of the task: what the settings mean, and which ending
// is good, is the environment's. The stress test (policy_stress_test.h) makes
// conditions of its levels and runs them here.
//
// Start i of a condition is copy i of a batch reset with the condition's seed,
// so it depends on (seed, i) alone: it is the same for every player whose
// settings make the same task, and a batch of i + 1 copies plays it again.

#include "trained_policy.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace cyxwiz::rl {

struct EvaluationPlayer {
    enum class Kind {
        Policy,         // a trained policy's best actions
        NoAction,       // zero, or the bound nearest to it; not for a choice of actions
        RandomActions,  // evenly within the bounds, or over the choices
    };
    std::string name;
    Kind kind = Kind::Policy;
    std::shared_ptr<TrainedPolicy> policy;  // Policy only
};

// Whether training saw a condition, as its author says
enum class EvaluationUse { Unmarked, SeenInTraining, HeldOut };

struct EvaluationCondition {
    std::string name;
    std::map<std::string, std::string> settings;  // laid over the player's own
    uint64_t seed = 0;
    EvaluationUse use = EvaluationUse::Unmarked;
};

struct EvaluationSpec {
    std::string environment_key;
    // What the baselines play: the first policy's training settings
    std::map<std::string, std::string> environment_settings;
    std::vector<EvaluationPlayer> players;
    std::vector<EvaluationCondition> conditions;
    int episodes = 10;  // a condition
};

inline constexpr int kMaxEvaluationEpisodes = 1000;
// An episode of an environment without a step limit may never end: past this
// the evaluation fails
inline constexpr int kMaxEvaluationSteps = 100000;

struct EvaluatedEpisode {
    double total_return = 0.0;
    int steps = 0;
    bool terminated = false;  // false: cut at the step limit
    int ending = -1;          // terminated: an index in EvaluatedCondition::endings; -1: it has no name
    std::string initial_observation_sha256{}; // reset row, little-endian float32, before any action
};

// One player on one condition
struct EvaluatedCondition {
    std::vector<EvaluatedEpisode> episodes;  // by start
    std::vector<std::string> endings;        // the environment's names for them, as these settings make it
    // The batch's own numbers when the last episode ended. Copies that ended
    // earlier played on, so they may cover more than `episodes`.
    std::vector<plugin::PluginEnvironmentStat> stats;
    double MeanReturn() const;  // 0 without episodes
};

struct EvaluationOutcome {
    enum class State { Finished, Stopped, Failed };
    State state = State::Finished;
    std::string message;  // why it failed
    // [player][condition], in the spec's order; what was not reached is missing
    std::vector<std::vector<EvaluatedCondition>> results;
};

// Why `spec` cannot be evaluated, or empty: a player that cannot play, a
// setting the environment does not have, a first seed a policy was trained
// with, or a condition that is called held out with the training's settings or
// with ones the environment's plugin says training covered.
// The last two are asked only of conditions that say what training saw, and of
// every policy: held out is out of the training of each.
std::string EvaluationProblem(const EvaluationSpec& spec);

// The settings (keys) the policies were trained with differently and `condition`
// leaves alone. Each policy then plays its own, so their starts can differ.
std::vector<std::string> OwnSettings(const plugin::PluginEnvironmentInfo& info, const EvaluationSpec& spec,
                                     const EvaluationCondition& condition);

// How to mark a condition that `trained` is asked to play: held out only when the
// environment's plugin says training could not have met it.
EvaluationUse SuggestedUse(const std::string& environment_key, const std::map<std::string, std::string>& trained,
                           const std::map<std::string, std::string>& condition_settings);

// Plays every player on every condition, on the calling thread. `done` is told
// each part as it ends, `ended` how many of a part's episodes have ended so
// far, each time more have. A spec with a problem fails with it.
EvaluationOutcome RunPolicyEvaluation(
    const EvaluationSpec& spec, std::stop_token stop,
    const std::function<void(size_t player, size_t condition, const EvaluatedCondition& result)>& done = {},
    const std::function<void(size_t player, size_t condition, int episodes)>& ended = {});

// The second player's return less the first's, start by start: two policies
// that met the same starts differ by this, not by the spread of the starts.
struct ReturnDifference {
    int starts = 0;
    double mean = 0.0;
    double deviation = 0.0;  // of the differences (n - 1); 0 below two starts
};
ReturnDifference CompareReturns(const EvaluatedCondition& first, const EvaluatedCondition& second);

}  // namespace cyxwiz::rl
