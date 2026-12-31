#pragma once

// What the RL nodes show in Properties (TOFIX195 S4.3): the environment list,
// an environment's facts, what a head adds, the tuned PPO, SAC, TD3 and DQN settings
// for an environment, and the Environment node's plugin settings. Pure data in and
// out (no ImGui), so the Properties panel and its tests agree.

#include "graph_model.h"
#include "../plugin/interfaces/i_environment_provider.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {
struct RLTrainingConfiguration;  // rl_graph_compile.h
}

namespace cyxwiz::rl_graph {

inline constexpr const char* kSettingPrefix = "setting.";  // Environment node: plugin settings

// "0.02", "1000": as short as %g writes it
std::string Number(double value);
// "1 step", "500 steps"
std::string Plural(int n, const char* one, const char* many);

struct Fact {
    std::string label;
    std::string value;
};

struct EnvironmentChoice {
    std::string key;    // "<provider>:<id>"
    std::string label;  // "CartPole-v1 · CyxWiz (built in)"
};

struct ListedEnvironment {
    std::string key;
    std::string provider_name;  // the plugin's name, or "CyxWiz (built in)"
    plugin::PluginEnvironmentInfo info;
};

// Sorted by id; an unknown key (plugin not loaded, or not one it offers) is added as "<key> · not available"
std::vector<EnvironmentChoice> EnvironmentChoices(const std::vector<ListedEnvironment>& environments,
                                                  const std::string& current_key);

// Observation, actions, episode limit, one step
std::vector<Fact> EnvironmentFacts(const plugin::PluginEnvironmentInfo& info);

// The learner node (PPO, SAC, TD3, DQN) a node's output feeds; Unknown when none
gui::NodeType LearnerFed(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id);

// What the head adds. features: the width reaching it, 0 when not known yet.
// learner: the node it feeds; under SAC a tanh-squashed Gaussian whose log
// standard deviation comes from the state, under TD3 a deterministic tanh
// action (PPO's otherwise)
std::vector<Fact> PolicyHeadFacts(const plugin::PluginEnvironmentInfo& info, size_t features,
                                  gui::NodeType learner = gui::NodeType::PPO);
std::vector<Fact> ValueHeadFacts(size_t features);
// actions: the environment's action size (DQN: its choices), 0 when not known
// yet; learner: the node it feeds (TD3 adds that the policy learns from Q
// network 1; DQN's head gives one value per choice, from the observation alone)
std::vector<Fact> QHeadFacts(size_t features, size_t actions, gui::NodeType learner = gui::NodeType::SAC);
// TD3's exploration, as "Gaussian noise, std 0.1 of the action range, after
// the random steps"
std::string ExplorationNoiseText(bool gaussian, const std::string& std_text);
// DQN's epsilon schedule, as "random 100 % of the time at first, down to 4 %
// after 8,000 steps (16 %)"; total_timesteps 0 when not known
std::string ExplorationScheduleText(float initial_eps, float final_eps, float fraction, int64_t total_timesteps);

// The replay buffer's size on the training device, as "about 168 MB"
std::string ReplayMemoryText(uint64_t bytes);
// ... and against the training device's memory (device_bytes 0: not known):
// "about 168 MB, 4 % of the NVIDIA GeForce GTX 1050 Ti's 4.3 GB"; the advice
// when it leaves the networks little room or does not fit at all
struct ReplayFit {
    std::string text;
    std::string advice;  // empty: it fits with room to spare
};
ReplayFit ReplayFitText(uint64_t bytes, const std::string& device_name, uint64_t device_bytes);
// SAC's automatic target entropy, as "-6 (minus the 6 actions)"
std::string AutoTargetEntropyText(size_t actions);

// The numbers a learner's networks hold, from the compiled graph: `saved` is
// what a policy file writes of them (the target networks too, PPO's log
// standard deviation, SAC's entropy weight), `trained` the part an optimizer
// steps, which keeps two moments of each number beside it
struct NetworkNumbers {
    uint64_t saved = 0;
    uint64_t trained = 0;
};
NetworkNumbers LearnerNetworkNumbers(const RLTrainingConfiguration& config);

// What a run's checkpoints take on disk, from the learner's Checkpoints
// settings: each one holds the last policy with its optimizers, the best one
// without, the run's reports in both (all of them by its end), and for SAC,
// TD3 and DQN the replay buffer as full as the run can make it. The kept ones
// share the transitions they have in common, so together they hold no more
// than the run's total steps.
struct RunDisk {
    int keep = 0;              // checkpoints kept; 0: none is written
    uint64_t replay_each = 0;  // the replay buffer in one checkpoint; 0: the learner has none (PPO)
    uint64_t total = 0;        // the kept checkpoints together
};
RunDisk RunDiskFor(const RLTrainingConfiguration& config);
// "About 1 MB on disk for this run."; with a replay buffer "About 340 MB on
// disk for this run: the replay buffer is saved too, 168 MB each time. Only
// its new part is written after the first."; with none kept, that none is
// written
std::string RunDiskText(const RunDisk& disk);

// The environment's plugin settings as the node stores them ("setting.<key>"),
// empty values left out
std::map<std::string, std::string> StoredSettings(const std::map<std::string, std::string>& parameters);

// The Environment node a node is reached from, following its inputs back; null if none
const gui::MLNode* UpstreamEnvironment(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                       int node_id);
// The Environment node whose rules a reader wants, and the learner node type
// that trains on it (Unknown: none does): the node `preferred` when it is an
// Environment, else the one a learner trains on, else the first; null: the
// graph has none
struct ShownEnvironment {
    const gui::MLNode* node = nullptr;
    gui::NodeType learner = gui::NodeType::Unknown;
};
ShownEnvironment EnvironmentToShow(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                   int preferred = -1);
// The units of the nearest Dense feeding the node (through activations), 0 if none
size_t UpstreamUnits(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id);

// Tuned settings for an environment the Engine knows, else nullopt.
struct TunedPreset {
    std::string source;                          // where the values come from
    std::map<std::string, std::string> learner;  // the PPO, SAC, TD3 or DQN node's parameters
    std::map<std::string, std::string> environment;  // Environment node parameters
    std::map<std::string, std::string> policy_head;  // Policy Head parameters
    std::string layers_note;                     // the layers the source used, when they differ from 64-64 tanh
};
std::optional<TunedPreset> TunedPpoSettings(const std::string& environment_id);
std::optional<TunedPreset> TunedSacSettings(const std::string& environment_id);
std::optional<TunedPreset> TunedTd3Settings(const std::string& environment_id);
std::optional<TunedPreset> TunedDqnSettings(const std::string& environment_id);

}  // namespace cyxwiz::rl_graph
