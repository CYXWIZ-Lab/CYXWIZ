#pragma once

// What a trainer (PPO, SAC) needs from N copies of an environment. The host
// adapts its batch (the plugin registry's EnvironmentBatch) into this, so the
// trainers do not depend on the plugin host. GUI-free.

#include "../../plugin/interfaces/i_environment_provider.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz::rl {

struct TrainingEnvironment {
    plugin::PluginEnvironmentInfo info;
    int count = 0;
    std::function<bool(uint64_t seed, float* observations, std::string& error)> reset;
    std::function<bool(const float* actions, const plugin::PluginEnvironmentStepBuffers& out, std::string& error)> step;
    // Every copy in the middle of its episode, as bytes of the environment's
    // own, and put back so that each goes on as it would have. Null when the
    // environment cannot: a run that goes on then starts new episodes, as it
    // does when restore refuses the bytes (reset comes next).
    std::function<bool(std::vector<uint8_t>& state, std::string& error)> save;
    std::function<bool(const std::vector<uint8_t>& state, std::string& error)> restore;
};

// What the Engine's learners cannot train on, in words that follow the
// environment's name; empty: they can. Each of them gives one choice, or one
// number for each action, and shows its networks the whole observation.
inline std::string CannotLearn(const plugin::PluginEnvironmentInfo& info) {
    if (info.ObservationSize() < 1 || info.ActionSize() < 1) return "observes or acts on nothing";
    for (const auto& group : info.observation)
        if (!group.policy_sees)
            return "gives observations that only a value network may see ('" + group.name +
                   "'), which the Engine's learners do not use yet";
    if (!info.OneChoice())
        for (const auto& action : info.actions)
            if (action.choices > 0)
                return "takes " + std::to_string(info.ActionSize()) +
                       " actions a step with choices among them; the Engine's learners give one choice, or numbers";
    return {};
}

}  // namespace cyxwiz::rl
