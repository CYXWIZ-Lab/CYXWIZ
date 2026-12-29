#pragma once

// Where an episode's return comes from and how it ended, for an environment
// that names its reward terms and endings (PluginEnvironmentInfo::reward_terms,
// endings). The training loops give its buffers to the environment's Step and
// call Step after it; the log sums each term per copy over the episode, as the
// loops sum the reward, and keeps the last episodes (the window the mean return
// is over). GUI-free.

#include "../../plugin/interfaces/i_environment_provider.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace cyxwiz::rl {

// A reward term's part of an episode's return, the mean over the last episodes
struct RewardTermPart {
    std::string name;
    std::string note;  // the environment's words beside the name; may be empty
    float per_episode = 0.0f;
};

// The share (0 to 1) of the last episodes that ended this way
struct EpisodeEnding {
    std::string name;
    float share = 0.0f;
};

// The name of an episode cut at its step limit, and of one the environment
// ended without naming a reason
inline constexpr const char* kEndingTimeLimit = "time limit";
inline constexpr const char* kEndingUnnamed = "another reason";

class EpisodeTermLog {
public:
    struct Episode {
        std::vector<float> terms;
        int ending = 0;  // 0: the time limit; 1 + i: endings_[i]; 1 + endings_.size(): unnamed
    };

    EpisodeTermLog(const plugin::PluginEnvironmentInfo& info, size_t copies, size_t window = 100);

    // For PluginEnvironmentStepBuffers::reward_terms and ended_by; null when the
    // environment names none
    float* RewardTermsBuffer() { return terms_.empty() ? nullptr : step_terms_.data(); }
    int32_t* EndedByBuffer() { return endings_.empty() ? nullptr : step_ended_by_.data(); }

    // After the environment's Step: one flag per copy, as the Step wrote them
    void Step(const uint8_t* terminated, const uint8_t* truncated);

    // Empty when the environment names no terms (or no endings), and before the
    // first episode ends. Endings: the time limit first, then the environment's
    // endings in its order, then the unnamed ones when there were any.
    std::vector<RewardTermPart> RewardTerms() const;
    std::vector<EpisodeEnding> Endings() const;

    // For a run that goes on later: the last episodes, and each copy's sums so
    // far [copies x terms] (empty: its episodes start again). False when they
    // are not of this environment's terms and endings.
    const std::deque<Episode>& Recent() const { return recent_; }
    const std::vector<double>& Running() const { return running_; }
    bool Restore(std::deque<Episode> recent, const std::vector<double>& running);

private:
    std::vector<plugin::PluginEnvironmentRewardTerm> terms_;
    std::vector<std::string> endings_;
    size_t copies_ = 0;
    size_t window_ = 0;
    std::vector<float> step_terms_;       // [copies x terms], written by the environment
    std::vector<int32_t> step_ended_by_;  // [copies]
    std::vector<double> running_;         // [copies x terms], the episode so far
    std::deque<Episode> recent_;
};

}  // namespace cyxwiz::rl
