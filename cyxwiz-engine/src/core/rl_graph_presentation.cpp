#include "rl_graph_presentation.h"

#include "rl_graph_compile.h"
#include "rl/replay_buffer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace cyxwiz::rl_graph {

std::string Number(double value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", value);
    return buf;
}

std::string Plural(int n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

namespace {

// 8000 as "8,000"
std::string Grouped(int64_t n) {
    std::string digits = std::to_string(n < 0 ? -n : n);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return (n < 0 ? "-" : "") + digits;
}

// A percentage as "4 %" or "2.5 %"
std::string PercentText(double percent) { return Number(percent) + " %"; }

// A share as a percentage to one decimal
std::string Percent(double share) { return PercentText(std::round(share * 1000.0) / 10.0); }

}  // namespace

std::vector<EnvironmentChoice> EnvironmentChoices(const std::vector<ListedEnvironment>& environments,
                                                  const std::string& current_key) {
    std::vector<EnvironmentChoice> out;
    bool current_listed = current_key.empty();
    for (const auto& e : environments) {
        // By its id, as Gymnasium names them; one that takes its task from the graph has no task of
        // its own to name, so it is listed by what it is ("Task from the graph")
        const bool by_name = !e.info.task_setting.empty() && !e.info.name.empty();
        out.push_back({e.key, (by_name ? e.info.name : e.info.id) + " · " + e.provider_name});
        current_listed = current_listed || e.key == current_key;
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.label < b.label; });
    if (!current_listed) out.insert(out.begin(), {current_key, current_key + " · not available"});
    return out;
}

std::vector<Fact> EnvironmentFacts(const plugin::PluginEnvironmentInfo& info) {
    std::vector<Fact> facts;
    const int value_only = info.ObservationSize() - info.PolicyObservationSize();
    std::string observation = Plural(info.ObservationSize(), "value", "values");
    if (value_only > 0) observation += ", " + std::to_string(value_only) + " for a value network only";
    facts.push_back({"Observation", observation});
    if (info.OneChoice()) {
        facts.push_back({"Actions", Plural(info.ChoiceCount(), "choice", "choices")});
    } else {
        std::string actions = Plural(info.ActionSize(), "value", "values");
        const auto choices = std::count_if(info.actions.begin(), info.actions.end(),
                                           [](const auto& action) { return action.choices > 0; });
        const bool same = !info.actions.empty() && choices == 0 &&
                          std::all_of(info.actions.begin(), info.actions.end(), [&](const auto& action) {
                              return action.low == info.actions[0].low && action.high == info.actions[0].high;
                          });
        if (same) actions += " in [" + Number(info.actions[0].low) + ", " + Number(info.actions[0].high) + "]";
        if (choices > 0) actions += ", " + std::to_string(choices) + " of them choices";
        facts.push_back({"Actions", actions});
    }
    facts.push_back({"Episode limit", info.max_episode_steps > 0 ? Plural(info.max_episode_steps, "step", "steps")
                                                                 : std::string("none")});
    if (info.step_seconds > 0.0) facts.push_back({"One step", Number(info.step_seconds) + " s"});
    return facts;
}

std::vector<Fact> PolicyHeadFacts(const plugin::PluginEnvironmentInfo& info, size_t features, gui::NodeType learner) {
    const std::string from = features > 0 ? std::to_string(features) + " -> " : std::string();
    if (learner == gui::NodeType::TD3 && !info.OneChoice())  // SB3 TD3's actor: one layer, tanh
        return {{"Action", "deterministic: tanh of the layer, " + Plural(info.ActionSize(), "action", "actions") +
                               ", scaled to the action bounds"},
                {"Output layer", from + Plural(info.ActionSize(), "action", "actions") + " (added)"},
                {"Target copy", "kept by TD3 for the Q targets (Polyak, Target update)"},
                {"Exploration", "the TD3 node's noise (no log std)"}};
    if (learner == gui::NodeType::SAC && !info.OneChoice())  // SB3 SAC's actor: mean and log std layers, log std clipped to [-20, 2]
        return {{"Distribution", "Gaussian squashed by tanh, " + Plural(info.ActionSize(), "action", "actions")},
                {"Output layers", from + Plural(info.ActionSize(), "mean", "means") + " and " + from +
                                      Plural(info.ActionSize(), "log std", "log stds") + " (added)"},
                {"Log std", "from the state, clipped to [-20, 2]"}};
    if (info.OneChoice())
        return {{"Distribution", "Categorical, " + Plural(info.ChoiceCount(), "choice", "choices")},
                {"Output layer", from + Plural(info.ChoiceCount(), "logit", "logits") + " (added)"},
                {"Output init gain", "0.01"}};
    return {{"Distribution", "Gaussian, " + Plural(info.ActionSize(), "action", "actions")},
            {"Output layer", from + Plural(info.ActionSize(), "mean", "means") + " (added)"},
            {"Output init gain", "0.01"}};
}

std::vector<Fact> ValueHeadFacts(size_t features) {
    return {{"Output layer", (features > 0 ? std::to_string(features) + " -> " : std::string()) + "1 (added)"},
            {"Output init gain", "1"}};
}

std::vector<Fact> QHeadFacts(size_t features, size_t actions, gui::NodeType learner) {
    std::vector<Fact> facts;
    const std::string from = features > 0 ? std::to_string(features) + " -> " : std::string();
    if (learner == gui::NodeType::DQN) {  // SB3 DQN's QNetwork: one value per choice, from the observation
        facts.push_back({"Output layer", from + (actions > 0 ? std::to_string(actions) + " (added)" : "one per choice (added)") +
                                             ": one Q value per choice of action, from the observation alone"});
        facts.push_back({"Networks", "1 Q network and a target copy (built by DQN; it moves at each Target every)"});
        facts.push_back({"Policy", "the choice with the highest Q value; at random a share of the time while training"});
        return facts;
    }
    facts.push_back({"Output layer", (features > 0 ? std::to_string(features) + " -> " : std::string()) + "1 (added)"});
    facts.push_back({"Action", actions > 0 ? "joins the first Q layer's input (" + std::to_string(actions) +
                                                 (actions == 1 ? " value)" : " values)")
                                           : std::string("joins the first Q layer's input")});
    const std::string by = learner == gui::NodeType::TD3 ? "TD3" : "SAC";
    facts.push_back({"Networks", "2 Q networks and a target copy of each (built by " + by + ")"});
    if (learner == gui::NodeType::TD3)
        facts.push_back({"Policy", "learns from Q network 1; both learn toward the smaller target"});
    return facts;
}

std::string ExplorationNoiseText(bool gaussian, const std::string& std_text) {
    if (!gaussian) return "None: the policy's own actions after the random steps";
    return "Gaussian noise, std " + std_text + " of the action range, after the random steps";
}

std::string ExplorationScheduleText(float initial_eps, float final_eps, float fraction, int64_t total_timesteps) {
    if (!(fraction > 0.0f) || initial_eps == final_eps) return "random " + Percent(final_eps) + " of the time";
    const std::string over =
        total_timesteps > 0
            ? Grouped(static_cast<int64_t>(std::llround(static_cast<double>(fraction) * static_cast<double>(total_timesteps)))) +
                  " steps (" + Percent(fraction) + ")"
            : Percent(fraction) + " of the run";
    return "random " + Percent(initial_eps) + " of the time at first, down to " + Percent(final_eps) + " after " + over;
}

namespace {

// "168 MB", "1.7 GB"; 1 MB at least
std::string SizeText(uint64_t bytes) {
    const double mb = static_cast<double>(bytes) / 1e6;  // decimal, as device memory and disks are sold
    if (mb >= 1000.0) return Number(std::round(mb / 100.0) / 10.0) + " GB";
    return Number(std::max(1.0, std::round(mb))) + " MB";
}

}  // namespace

std::string ReplayMemoryText(uint64_t bytes) {
    if (bytes == std::numeric_limits<uint64_t>::max()) return "more than the supported memory limit";
    return "about " + SizeText(bytes);
}

ReplayFit ReplayFitText(uint64_t bytes, const std::string& device_name, uint64_t device_bytes) {
    ReplayFit fit;
    if (device_bytes == 0) {
        fit.text = ReplayMemoryText(bytes) + " on the training device";
        return fit;
    }
    const std::string device = (device_name.empty() ? std::string("the training device") : "the " + device_name) +
                               "'s " + SizeText(device_bytes);
    const double share = static_cast<double>(bytes) / static_cast<double>(device_bytes);
    if (share > 1.0) {
        fit.text = ReplayMemoryText(bytes) + ", more than " + device;
        fit.advice = "The replay buffer does not fit the training device: lower Buffer size.";
        return fit;
    }
    // A whole percent, at least 1 (share is at most 1 here)
    fit.text = ReplayMemoryText(bytes) + ", " + PercentText(std::max(1.0, std::round(100.0 * share))) + " of " + device;
    if (share > 0.75)
        fit.advice = "The networks and their updates need room on the device too: a smaller Buffer size is safer.";
    return fit;
}

std::string AutoTargetEntropyText(size_t actions) {
    return "-" + std::to_string(actions) + " (minus the " + Plural(static_cast<int>(actions), "action", "actions") + ")";
}

namespace {

// These estimates run before graph validation. Keep an out-of-range
// estimate visible instead of wrapping to a small, plausible byte count.
constexpr auto kTooLarge = std::numeric_limits<uint64_t>::max();

uint64_t Sum(uint64_t a, uint64_t b) { return a > kTooLarge - b ? kTooLarge : a + b; }
uint64_t Product(uint64_t a, uint64_t b) { return b && a > kTooLarge / b ? kTooLarge : a * b; }

// The numbers of a network: the graph's layers from `inputs` values, then the
// head's output layer of `outputs`. A Dense holds a weight for each input of
// each unit and a bias for each unit, a Layer Norm a scale and a shift for
// each value; activations and Dropout hold none.
uint64_t ChainNumbers(const std::vector<CompiledLayer>& hidden, uint64_t inputs, uint64_t outputs) {
    uint64_t numbers = 0, width = inputs;
    for (const CompiledLayer& layer : hidden) {
        if (layer.type == gui::NodeType::Dense) {
            const uint64_t units = static_cast<uint64_t>(std::max(layer.units, 0));
            numbers = Sum(numbers, Sum(Product(width, units), units));
            width = units;
        } else if (layer.type == gui::NodeType::LayerNorm) {
            numbers = Sum(numbers, Product(2, width));
        }
    }
    return Sum(numbers, Sum(Product(width, outputs), outputs));
}

// One checkpoint's files beside the networks' numbers, the run's reports and
// the replay buffer: the graph (in each policy file and on its own) and where
// the run is. Measured at 50 to 160 kB from the smallest to the largest example
// graph; a round figure, which only shows for small networks.
constexpr uint64_t kCheckpointOtherBytes = 100'000;
// One report (PPO's update, an off-policy learner's every report_every steps)
// as a policy file holds it: measured at 565 to 614 bytes
constexpr uint64_t kReportBytes = 600;

// The reports a run makes from its first step to its last
uint64_t RunReports(const RLTrainingConfiguration& config) {
    const auto parts = [](int64_t steps, int64_t in_each) {
        const int64_t each = std::max<int64_t>(in_each, 1);
        return steps < 1 ? uint64_t{0} : static_cast<uint64_t>(1 + (steps - 1) / each);
    };
    switch (config.algorithm) {
        case RLAlgorithm::PPO:
            return parts(config.ppo.total_timesteps,
                         static_cast<int64_t>(std::max(config.ppo.n_steps, 1)) * std::max(config.copies, 1));
        case RLAlgorithm::SAC: return parts(config.sac.total_timesteps, config.sac.report_every);
        case RLAlgorithm::TD3: return parts(config.td3.total_timesteps, config.td3.report_every);
        case RLAlgorithm::DQN: return parts(config.dqn.total_timesteps, config.dqn.report_every);
    }
    return 0;
}

}  // namespace

NetworkNumbers LearnerNetworkNumbers(const RLTrainingConfiguration& config) {
    const uint64_t observation = config.observation_size, outputs = config.policy_outputs;
    NetworkNumbers n;
    switch (config.algorithm) {
        case RLAlgorithm::PPO: {
            // The policy, a continuous one's log standard deviation, the value network
            const uint64_t log_std = config.environment.OneChoice() ? 0 : outputs;
            n.trained = Sum(Sum(ChainNumbers(config.policy_layers, observation, outputs), log_std),
                            ChainNumbers(config.value_layers, observation, 1));
            n.saved = n.trained;
            break;
        }
        case RLAlgorithm::SAC: {
            // The policy gives a mean and a log standard deviation for each action; the twin Q
            // networks take the action beside the observation; their targets; the entropy weight
            const uint64_t twins = Product(2, ChainNumbers(config.q_layers, Sum(observation, outputs), 1));
            n.trained = Sum(ChainNumbers(config.policy_layers, observation, Product(2, outputs)), Sum(twins, 1));
            n.saved = Sum(n.trained, twins);
            break;
        }
        case RLAlgorithm::TD3: {
            // The policy and the twin Q networks, each with its target
            const uint64_t twins = Product(2, ChainNumbers(config.q_layers, Sum(observation, outputs), 1));
            n.trained = Sum(ChainNumbers(config.policy_layers, observation, outputs), twins);
            n.saved = Product(2, n.trained);
            break;
        }
        case RLAlgorithm::DQN:
            // The Q network gives a value for each choice; its target
            n.trained = ChainNumbers(config.q_layers, observation, outputs);
            n.saved = Product(2, n.trained);
            break;
    }
    return n;
}

RunDisk RunDiskFor(const RLTrainingConfiguration& config) {
    RunDisk disk;
    disk.keep = std::max(config.keeping.keep, 0);
    const NetworkNumbers n = LearnerNetworkNumbers(config);
    // The last policy with its optimizers (two moments of each trained number) and the best one
    // without, each with the run's reports: all of them by the run's end, which is the most
    const uint64_t networks = Product(Sum(n.saved, n.trained), 2 * sizeof(float));
    const uint64_t reports = Product(RunReports(config), 2 * kReportBytes);
    const uint64_t policies = Sum(Sum(networks, reports), kCheckpointOtherBytes);
    uint64_t replay = 0;
    if (IsOffPolicy(config.algorithm)) {
        const int64_t capacity = config.algorithm == RLAlgorithm::SAC   ? config.sac.buffer_size
                                 : config.algorithm == RLAlgorithm::TD3 ? config.td3.buffer_size
                                                                        : config.dqn.buffer_size;
        const int64_t steps = config.algorithm == RLAlgorithm::SAC   ? config.sac.total_timesteps
                              : config.algorithm == RLAlgorithm::TD3 ? config.td3.total_timesteps
                                                                     : config.dqn.total_timesteps;
        // As the replay buffer is made (DQN's one choice is one value)
        const size_t observation = static_cast<size_t>(std::max(config.environment.ObservationSize(), 0));
        const size_t action = static_cast<size_t>(std::max(config.environment.ActionSize(), 0));
        // A run shorter than its buffer never fills it
        const int64_t in_one = std::clamp<int64_t>(steps, 0, std::max<int64_t>(capacity, 0));
        const auto kept = Product(static_cast<uint64_t>(in_one), static_cast<uint64_t>(disk.keep));
        const auto in_all = static_cast<int64_t>(std::min<uint64_t>(kept, std::max<int64_t>(steps, 0)));
        disk.replay_each = rl::ReplayBuffer::BytesFor(in_one, observation, action);
        replay = rl::ReplayBuffer::BytesFor(in_all, observation, action);
    }
    disk.total = Sum(Product(static_cast<uint64_t>(disk.keep), policies), replay);
    return disk;
}

std::string RunDiskText(const RunDisk& disk) {
    if (disk.keep <= 0) return "No checkpoint is written: a run that is cut off cannot go on.";
    if (disk.total == kTooLarge) return "Checkpoint storage exceeds the supported size range.";
    const std::string total = "About " + SizeText(disk.total) + " on disk for this run";
    if (disk.replay_each == 0) return total + ".";
    return total + ": the replay buffer is saved too, " + SizeText(disk.replay_each) +
           " each time. Only its new part is written after the first.";
}

std::map<std::string, std::string> StoredSettings(const std::map<std::string, std::string>& parameters) {
    std::map<std::string, std::string> out;
    const std::string prefix = kSettingPrefix;
    for (const auto& [key, value] : parameters)
        if (key.rfind(prefix, 0) == 0 && key.size() > prefix.size() && !value.empty())
            out[key.substr(prefix.size())] = value;
    return out;
}

namespace {

const gui::MLNode* FindNode(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& n : nodes)
        if (n.id == id) return &n;
    return nullptr;
}

std::vector<int> Inputs(const std::vector<gui::NodeLink>& links, int node_id) {
    std::vector<int> from;
    for (const auto& l : links)
        if (l.to_node == node_id) from.push_back(l.from_node);
    return from;
}

}  // namespace

const gui::MLNode* UpstreamEnvironment(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                       int node_id) {
    std::vector<int> stack = Inputs(links, node_id), seen;
    while (!stack.empty()) {
        const int id = stack.back();
        stack.pop_back();
        if (std::find(seen.begin(), seen.end(), id) != seen.end()) continue;
        seen.push_back(id);
        const gui::MLNode* n = FindNode(nodes, id);
        if (!n) continue;
        if (n->type == gui::NodeType::RLEnvironment) return n;
        for (const int from : Inputs(links, id)) stack.push_back(from);
    }
    return nullptr;
}

ShownEnvironment EnvironmentToShow(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                   int preferred) {
    ShownEnvironment shown;
    if (const gui::MLNode* node = FindNode(nodes, preferred); node && node->type == gui::NodeType::RLEnvironment)
        shown.node = node;
    for (const auto& n : nodes) {
        if (!IsRLLearnerNode(n.type)) continue;
        const gui::MLNode* trained = UpstreamEnvironment(nodes, links, n.id);
        if (!trained || (shown.node && shown.node != trained)) continue;
        return {trained, n.type};
    }
    for (const auto& n : nodes)
        if (!shown.node && n.type == gui::NodeType::RLEnvironment) shown.node = &n;
    return shown;
}

size_t UpstreamUnits(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id) {
    std::vector<int> from = Inputs(links, node_id);
    for (int hops = 0; from.size() == 1 && hops < 64; ++hops) {
        const gui::MLNode* n = FindNode(nodes, from[0]);
        if (!n) return 0;
        if (n->type == gui::NodeType::Dense) {
            const auto it = n->parameters.find("units");
            try {
                return it == n->parameters.end() ? 64 : static_cast<size_t>(std::stoul(it->second));
            } catch (...) {
                return 0;
            }
        }
        if (n->type == gui::NodeType::RLEnvironment) return 0;
        from = Inputs(links, n->id);
    }
    return 0;
}

gui::NodeType LearnerFed(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id) {
    for (const auto& l : links) {
        if (l.from_node != node_id) continue;
        const gui::MLNode* to = FindNode(nodes, l.to_node);
        if (to && IsRLLearnerNode(to->type)) return to->type;
    }
    return gui::NodeType::Unknown;
}

std::optional<TunedPreset> TunedPpoSettings(const std::string& environment_id) {
    TunedPreset p;
    if (environment_id == "CartPole-v1") {
        // RL Zoo ppo.yml CartPole-v1 (its linear learning-rate and clip schedules as constants)
        p.source = "RL Zoo (rl-baselines3-zoo) PPO settings for CartPole-v1";
        p.environment = {{"copies", "8"}};
        p.learner = {{"total_timesteps", "100000"}, {"n_steps", "32"},        {"batch_size", "256"},
                 {"n_epochs", "20"},           {"learning_rate", "0.001"}, {"gamma", "0.98"},
                 {"gae_lambda", "0.8"},        {"clip_range", "0.2"},     {"ent_coef", "0"},
                 {"vf_coef", "0.5"},           {"max_grad_norm", "0.5"},  {"stop_at_return", "true"},
                 {"target_return", "475"},     {"normalize_observations", "false"},
                 {"normalize_rewards", "false"}};
        p.policy_head = {{"log_std_init", "0"}};
        return p;
    }
    if (environment_id == "InvertedPendulum-v5") {
        p.source = "the Engine's tested InvertedPendulum settings (Stable-Baselines3 defaults otherwise)";
        p.environment = {{"copies", "4"}};
        p.learner = {{"total_timesteps", "300000"}, {"n_steps", "512"},        {"batch_size", "64"},
                 {"n_epochs", "10"},           {"learning_rate", "0.0003"}, {"gamma", "0.999"},
                 {"gae_lambda", "0.9"},        {"clip_range", "0.2"},      {"ent_coef", "0"},
                 {"vf_coef", "0.5"},           {"max_grad_norm", "0.5"},   {"stop_at_return", "true"},
                 {"target_return", "950"},     {"normalize_observations", "false"},
                 {"normalize_rewards", "false"}};
        p.policy_head = {{"log_std_init", "0"}};
        return p;
    }
    if (environment_id == "HalfCheetah-v5") {
        // RL Zoo ppo.yml HalfCheetah-v4: normalize: true, n_envs 1, policy log_std_init -2
        p.source = "RL Zoo (rl-baselines3-zoo) PPO settings for HalfCheetah";
        p.environment = {{"copies", "1"}};
        p.learner = {{"total_timesteps", "1000000"}, {"n_steps", "512"},           {"batch_size", "64"},
                 {"n_epochs", "20"},            {"learning_rate", "2.0633e-05"}, {"gamma", "0.98"},
                 {"gae_lambda", "0.92"},        {"clip_range", "0.1"},          {"ent_coef", "0.000401762"},
                 {"vf_coef", "0.58096"},        {"max_grad_norm", "0.8"},       {"stop_at_return", "false"},
                 {"target_return", "4800"},     {"normalize_observations", "true"},
                 {"normalize_rewards", "true"}};
        p.policy_head = {{"log_std_init", "-2"}};
        p.layers_note = "RL Zoo trains it with two layers of 256 and ReLU; the preset does not change your layers.";
        return p;
    }
    return std::nullopt;
}

std::optional<TunedPreset> TunedSacSettings(const std::string& environment_id) {
    TunedPreset p;
    if (environment_id == "HalfCheetah-v5") {
        // RL Zoo sac.yml HalfCheetah-v4: n_timesteps 1e6, learning_starts 10000, SB3 defaults otherwise
        p.source = "RL Zoo (rl-baselines3-zoo) SAC settings for HalfCheetah";
        p.environment = {{"copies", "1"}};
        p.learner = {{"total_timesteps", "1000000"}, {"buffer_size", "1000000"}, {"learning_starts", "10000"},
                     {"batch_size", "256"},          {"learning_rate", "0.0003"}, {"gamma", "0.99"},
                     {"tau", "0.005"},               {"train_freq", "1"},         {"gradient_steps", "1"},
                     {"target_update_interval", "1"}, {"ent_coef_mode", "learned"}, {"ent_coef", "1.0"},
                     {"target_entropy_mode", "auto"}, {"stop_at_return", "false"}, {"normalize_observations", "false"}};
        p.layers_note = "RL Zoo trains it with SAC's default two layers of 256 and ReLU in the policy and the Q "
                        "networks; the preset does not change your layers.";
        return p;
    }
    return std::nullopt;
}

std::optional<TunedPreset> TunedTd3Settings(const std::string& environment_id) {
    TunedPreset p;
    if (environment_id == "HalfCheetah-v5") {
        // RL Zoo td3.yml HalfCheetah-v4 (its mujoco defaults): n_timesteps 1e6, learning_starts 10000, noise
        // normal 0.1, learning_rate 1e-3, batch_size 256, train_freq 1, gradient_steps 1, SB3 defaults otherwise
        p.source = "RL Zoo (rl-baselines3-zoo) TD3 settings for HalfCheetah";
        p.environment = {{"copies", "1"}};
        p.learner = {{"total_timesteps", "1000000"}, {"buffer_size", "1000000"}, {"learning_starts", "10000"},
                     {"batch_size", "256"},          {"learning_rate", "0.001"},  {"gamma", "0.99"},
                     {"tau", "0.005"},               {"train_freq", "1"},         {"gradient_steps", "1"},
                     {"policy_delay", "2"},          {"action_noise", "normal"},  {"action_noise_std", "0.1"},
                     {"target_policy_noise", "0.2"}, {"target_noise_clip", "0.5"}, {"stop_at_return", "false"},
                     {"normalize_observations", "false"}};
        p.layers_note = "RL Zoo trains it with TD3's default layers of 400 and 300 and ReLU in the policy and the Q "
                        "networks; the preset does not change your layers.";
        return p;
    }
    return std::nullopt;
}

std::optional<TunedPreset> TunedDqnSettings(const std::string& environment_id) {
    TunedPreset p;
    if (environment_id == "CartPole-v1") {
        // RL Zoo dqn.yml CartPole-v1: n_timesteps 5e4, learning_rate 2.3e-3, batch_size 64, buffer_size 100000,
        // learning_starts 1000, gamma 0.99, target_update_interval 10, train_freq 256, gradient_steps 128,
        // exploration_fraction 0.16, exploration_final_eps 0.04, net_arch [256, 256]; SB3 defaults otherwise
        p.source = "RL Zoo (rl-baselines3-zoo) DQN settings for CartPole-v1";
        p.environment = {{"copies", "1"}};
        p.learner = {{"total_timesteps", "50000"},         {"buffer_size", "100000"},
                     {"learning_starts", "1000"},          {"batch_size", "64"},
                     {"learning_rate", "0.0023"},          {"gamma", "0.99"},
                     {"train_freq", "256"},                {"gradient_steps", "128"},
                     {"target_update_interval", "10"},     {"tau", "1.0"},
                     {"max_grad_norm", "10"},              {"exploration_initial_eps", "1.0"},
                     {"exploration_final_eps", "0.04"},    {"exploration_fraction", "0.16"},
                     {"stop_at_return", "true"},           {"target_return", "475"},
                     {"normalize_observations", "false"}};
        p.layers_note = "RL Zoo trains it with Q layers of 256 and 256 and ReLU; the preset does not change your "
                        "layers.";
        return p;
    }
    return std::nullopt;
}

}  // namespace cyxwiz::rl_graph
