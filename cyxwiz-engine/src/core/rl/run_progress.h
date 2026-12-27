#pragma once

// Where a learner's run is between two updates (PPO) or two reports (SAC, TD3,
// DQN), besides what its policy file holds (the networks, the optimizers, the
// observation statistics): its counts, its own random numbers, the last
// episodes, the reward statistics and, when the environment can save them, its
// copies. A run that starts from it goes on as if it had not stopped, bit for
// bit, with those copies; without them its copies start new episodes. GUI-free.

#include "episode_terms.h"
#include "rl_common.h"
#include "training_environment.h"
#include "vec_normalize.h"

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::rl {

// A learner's own counts (TD3's delayed actor, DQN's target network and epsilon)
struct LearnerCounters {
    int64_t updates = 0;
    int64_t target_updates = 0;
    float exploration_rate = 0.0f;
};

// The environment's copies in the middle of their episodes, with what the loop keeps for each
struct CopiesProgress {
    std::vector<uint8_t> environment;       // the environment's own bytes (TrainingEnvironment::save)
    std::vector<float> observations;        // [copies x observation], as the networks see them next
    std::vector<float> raw_observations;    // the same as the environment gave them (off-policy learners)
    std::vector<double> episode_returns;    // [copies], so far
    std::vector<int> episode_lengths;       // [copies]
    std::vector<double> discounted_returns; // [copies], what the reward statistics follow
    std::vector<double> term_sums;          // [copies x reward terms]
};

struct RunProgress {
    int64_t timesteps = 0;       // environment steps, over every copy
    int updates = 0;             // PPO: updates; SAC, TD3, DQN: reports
    int episodes = 0;            // finished
    uint64_t random = 0;         // the state of the loop's own draws (SplitMix64)
    std::deque<std::pair<float, int>> recent;    // the last 100 episodes: return and length
    std::deque<EpisodeTermLog::Episode> recent_terms;  // the same, by reward term and ending
    RunningMeanStd return_stats{1};
    // SAC, TD3, DQN
    int64_t gradient_steps = 0;
    int64_t vector_steps = 0;    // steps of the copies
    int64_t last_report = 0;     // the environment steps at the last report
    int next_gradient_step = -1; // 0 or more: a Stop cut the training call before this step of it, so it ends first
    LearnerCounters learner;
    // Set when the environment can save its copies
    std::optional<CopiesProgress> copies;
};

// What a loop keeps for its copies, where it keeps it
struct LoopCopies {
    std::vector<float>& observations;
    std::vector<float>* raw_observations;  // null: the loop does not keep them (PPO)
    std::vector<double>& episode_returns;
    std::vector<int>& episode_lengths;
    bool save_failed = false;  // the environment did not save its copies: NoteCopies asks it no more
};

// The copies as they are, for a run that goes on later; empty when the
// environment cannot save them, or when that failed: a warning names learner,
// and the environment is not asked again in this run (a plugin that fails
// there, or crashed in it, would at every update)
std::optional<CopiesProgress> NoteCopies(const TrainingEnvironment& environment, const VecNormalize& normalizer,
                                         const EpisodeTermLog& terms, LoopCopies& loop, const char* learner);

// The loop's episodes and statistics put back where `progress` left them, and
// its copies: in the middle of their episodes when it holds them and the
// environment puts them back, else (it cannot, or it refuses these: a
// warning says why) at new episodes from a seed the run draws itself. False
// with the reason.
bool ContinueCopies(const TrainingEnvironment& environment, const RunProgress& progress, SplitMix64& random,
                    VecNormalize& normalizer, EpisodeTermLog& terms, const LoopCopies& loop, std::string& error);

}  // namespace cyxwiz::rl
