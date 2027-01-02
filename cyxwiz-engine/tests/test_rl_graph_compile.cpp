// A reinforcement learning graph compiles (TOFIX195 S4.3): Environment ->
// Dense/Tanh layers -> Policy Head / Value Head -> PPO gives the RL training
// configuration (environment, both layer chains, PPO settings), and an
// incomplete or wrong graph says what is wrong (plugin not loaded, a head not
// reached, a minibatch larger than the rollout, a Softmax before the Policy
// Head, data nodes mixed in, the wrong Environment pin, a layer the networks
// cannot use). Also the Properties presentation (facts, heads, presets) and
// the SB3 reference lookup of the RL Training Dashboard. SAC (TOFIX216): the
// same shape with a Q Head, its settings, its refusals (a choice of actions,
// a batch larger than the buffer, a Q branch not starting with a Dense, two
// learners) and its presentation (Q Head facts, replay memory, the preset).
// The dashboard's Task rules page: a plugin's rules, what is said without them,
// a task's Python terms and what each learner makes of an episode's end.
// The shipped examples (examples/cyxgraph/rl) open as File > Open opens a
// pattern file and compile; the SAC ones to the stability gate's settings,
// with their recorded SB3 reference.

#include "../src/core/compiled_node_presentation.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/pipeline_runtime_capabilities.h"
#include "../src/core/code_export.h"
#include "../src/core/rl_graph_compile.h"
#include "../src/core/rl_graph_presentation.h"
#include "../src/core/rl_check_presentation.h"
#include "../src/core/rl_rules_presentation.h"
#include "../src/core/rl_graph_task.h"
#include "../src/core/rl/replay_buffer.h"
#include "../src/core/rl/rl_reference.h"
#include "../src/gui/node_type_import_registry.h"
#include "rl_graph_test_support.h"

#include <cyxwiz/neural_provider.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace {

using gui::NodeType;
using rl_graph_test::Graph;
using rl_graph_test::Ids;
using rl_graph_test::Pattern;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

bool HasIssue(const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level, const std::string& text) {
    for (const auto& i : config.issues)
        if (i.level == level && i.message.find(text) != std::string::npos) return true;
    return false;
}

std::string Issues(const cyxwiz::TrainingConfiguration& config) {
    std::string all;
    for (const auto& i : config.issues) all += " | " + i.node_name + ": " + i.message;
    return all;
}

std::string ReadText(const char* path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

cyxwiz::plugin::PluginEnvironmentInfo CartPole() {
    cyxwiz::plugin::PluginEnvironmentInfo info;
    info.id = "CartPole-v1";
    info.name = "Cart Pole";
    info.observation = {{"State", 4}};
    info.actions = {{.choices = 2}};
    info.max_episode_steps = 500;
    info.step_seconds = 0.02;
    return info;
}

cyxwiz::plugin::PluginEnvironmentInfo Pendulum() {
    cyxwiz::plugin::PluginEnvironmentInfo info;
    info.id = "InvertedPendulum-v5";
    info.observation = {{"State", 4}};
    info.actions = {{.low = -3.0f, .high = 3.0f}};
    info.max_episode_steps = 1000;
    info.step_seconds = 0.04;
    cyxwiz::plugin::PluginEnvironmentSetting grounds;
    grounds.key = "grounds";
    grounds.label = "Grounds";
    info.settings.push_back(grounds);
    return info;
}

cyxwiz::plugin::PluginEnvironmentInfo Cheetah() {
    cyxwiz::plugin::PluginEnvironmentInfo info;
    info.id = "HalfCheetah-v5";
    info.observation = {{"State", 17}};
    info.actions.assign(6, {.low = -1.0f, .high = 1.0f});
    info.max_episode_steps = 1000;
    info.step_seconds = 0.05;
    return info;
}

cyxwiz::TrainingConfiguration Compile(const Graph& g) {
    cyxwiz::GraphCompiler compiler;
    return compiler.Compile(g.nodes, g.links, true);
}

void CheckValid() {
    Ids id{};
    Graph g = Pattern(id);
    Check(cyxwiz::HasTrainingGraphStructure(g.nodes), "the toolbar lets Train start an RL graph");
    const auto config = Compile(g);
    Check(config.is_valid && config.rl, "the PPO pattern compiles:" + Issues(config));
    if (!config.rl) return;
    const auto& rl = *config.rl;
    Check(rl.environment_key == "cyxwiz.builtin:CartPole-v1" && rl.copies == 8, "the Environment's key and copies");
    Check(rl.observation_size == 4 && rl.policy_outputs == 2 && rl.environment.OneChoice(),
          "CartPole: 4 observations, 2 logits");
    const auto types = [](const std::vector<cyxwiz::CompiledLayer>& layers) {
        std::vector<NodeType> out;
        for (const auto& l : layers) out.push_back(l.type);
        return out;
    };
    const std::vector<NodeType> mlp = {NodeType::Dense, NodeType::Tanh, NodeType::Dense, NodeType::Tanh};
    Check(types(rl.policy_layers) == mlp && types(rl.value_layers) == mlp, "both chains are Dense Tanh Dense Tanh");
    Check(rl.policy_layers.size() == 4 && rl.policy_layers[0].units == 64, "Dense keeps its units");
    Check(rl.ppo.n_steps == 2048 && rl.ppo.batch_size == 64 && rl.ppo.n_epochs == 10 && rl.ppo.gamma == 0.99f &&
              rl.ppo.loss.clip_range == 0.2f && !rl.ppo.normalize_observations && std::isnan(rl.ppo.target_return),
          "PPO's defaults are Stable-Baselines3's");
    Check(rl.learner_node_id == id.ppo && rl.policy_head_node_id == id.phead && rl.value_head_node_id == id.vhead &&
              rl.environment_node_id == id.env,
          "the node ids are kept");

    // Tuned for CartPole-v1, as the PPO node's button writes it
    const auto preset = cyxwiz::rl_graph::TunedPpoSettings("CartPole-v1");
    Check(preset.has_value(), "CartPole-v1 has tuned settings");
    if (!preset) return;
    for (const auto& [k, v] : preset->learner) g.At(id.ppo).parameters[k] = v;
    for (const auto& [k, v] : preset->environment) g.At(id.env).parameters[k] = v;
    g.At(id.env).parameters[std::string(cyxwiz::rl_graph::kSettingPrefix) + "max_episode_steps"] = "300";
    const auto tuned = Compile(g);
    Check(tuned.is_valid && tuned.rl && tuned.rl->ppo.n_steps == 32 && tuned.rl->ppo.batch_size == 256 &&
              tuned.rl->ppo.n_epochs == 20 && tuned.rl->ppo.learning_rate == 0.001f && tuned.rl->ppo.target_return == 475.0f,
          "the tuned CartPole settings compile:" + Issues(tuned));
    Check(tuned.rl && tuned.rl->environment_settings.at("max_episode_steps") == "300",
          "the Environment's plugin settings reach the configuration");
}

void CheckErrors() {
    Ids id{};
    {
        Graph g = Pattern(id);
        g.At(id.env).parameters["environment"] = "com.cyxwiz.simulation.mujoco:HalfCheetah-v5";
        const auto config = Compile(g);
        Check(!config.is_valid && !config.rl &&
                  HasIssue(config, cyxwiz::IssueLevel::Error,
                           "HalfCheetah-v5 comes from the plugin com.cyxwiz.simulation.mujoco, which is not loaded or does not offer it"),
              "an environment of a plugin that is not loaded is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.Unlink(id.p2, id.pa2);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "Nothing reaches the Policy Head"),
              "a broken policy chain is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.At(id.env).parameters["copies"] = "1";
        g.At(id.ppo).parameters["n_steps"] = "512";
        g.At(id.ppo).parameters["batch_size"] = "600";
        const auto config = Compile(g);
        Check(!config.is_valid &&
                  HasIssue(config, cyxwiz::IssueLevel::Error,
                           "Minibatch size 600 is larger than one rollout (1 copy x 512 steps = 512)"),
              "a minibatch larger than the rollout is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.Unlink(id.pa2, id.phead);
        const int soft = g.Add(NodeType::Softmax, "Softmax");
        g.Link(id.pa2, soft);
        g.Link(soft, id.phead);
        const auto config = Compile(g);
        Check(config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Warning, "A Softmax right before the Policy Head"),
              "a Softmax before the Policy Head warns but compiles:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.Add(NodeType::DataInput, "Data Input");
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "a graph trains either that or a policy"),
              "a Data Input in an RL graph is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.Unlink(id.env, id.ppo);
        g.Link(id.env, id.ppo, 0, 1);  // the Observation into PPO's Environment
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "not its Observation"),
              "the Observation in PPO's Environment is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.Unlink(id.v1, id.va1);
        const int conv = g.Add(NodeType::Conv2D, "Conv");
        g.Link(id.v1, conv);
        g.Link(conv, id.va1);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "cannot be in a policy, value or Q network"),
              "a Conv2D in the value network is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.Unlink(id.vhead, id.ppo);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "Connect a Value Head to PPO's Value"),
              "PPO without a Value Head is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id);
        g.At(id.ppo).parameters["learning_rate"] = "fast";
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "PPO's 'learning_rate' is not a number"),
              "a setting that is not a number is refused:" + Issues(config));
    }
}

// The learning rate's schedule on each learner node: read, left at a constant rate when it is not there, and
// refused when it cannot be; the Python of the graph trains with it, and a recorded curve is offered without it
void CheckRateSchedule() {
    using cyxwiz::rl::RateSchedule;
    struct Learner {
        NodeType type;
        std::string name;
        std::string rate;  // its learning rate, as the script writes it
    };
    for (const Learner& learner : {Learner{NodeType::PPO, "PPO", "0.0003"}, Learner{NodeType::SAC, "SAC", "0.0003"},
                                   Learner{NodeType::TD3, "TD3", "0.001"}, Learner{NodeType::DQN, "DQN", "0.0001"}}) {
        Ids id{};
        Graph g = learner.type == NodeType::DQN ? DqnPattern(id) : Pattern(id, 64, NodeType::Tanh, learner.type);
        if (learner.type == NodeType::SAC || learner.type == NodeType::TD3)
            g.At(id.env).parameters["environment"] = "test.continuous:InvertedPendulum-v5";
        auto& parameters = g.At(id.ppo).parameters;
        const auto read = [&](const cyxwiz::TrainingConfiguration& config) -> std::pair<RateSchedule, float> {
            const auto& rl = *config.rl;
            switch (learner.type) {
                case NodeType::SAC: return {rl.sac.rate_schedule, rl.sac.final_rate};
                case NodeType::TD3: return {rl.td3.rate_schedule, rl.td3.final_rate};
                case NodeType::DQN: return {rl.dqn.rate_schedule, rl.dqn.final_rate};
                default: return {rl.ppo.rate_schedule, rl.ppo.final_rate};
            }
        };
        const auto script = [&] { return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch).code; };
        const auto compiles = [&](RateSchedule schedule, float final_rate, const std::string& what) {
            const auto config = Compile(g);
            Check(config.is_valid && config.rl && read(config) == std::pair(schedule, final_rate),
                  learner.name + ": " + what + ":" + Issues(config));
        };
        const auto refused = [&](const std::string& says) {
            const auto config = Compile(g);
            Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, says),
                  learner.name + ": refused (" + says + "):" + Issues(config));
        };

        parameters.erase("rate_schedule");
        parameters.erase("final_rate");
        compiles(RateSchedule::Constant, 0.0f, "a graph without a schedule keeps its rate");
        Check(script().find("    learning_rate=" + learner.rate + ",\n") != std::string::npos,
              learner.name + ": its Python keeps its rate too");
        parameters["final_rate"] = "-1";
        compiles(RateSchedule::Constant, 0.0f, "a constant rate has no final rate, whatever is typed for it");

        parameters["rate_schedule"] = "linear";
        refused("The final rate must be at least 0");
        parameters["final_rate"] = "1";
        refused("The final rate must not be above the learning rate");
        parameters["final_rate"] = "low";
        refused(learner.name + "'s 'final_rate' is not a number: low");
        parameters["final_rate"] = "0.00001";
        compiles(RateSchedule::Linear, 0.00001f, "a linear schedule and its final rate are read");
        Check(script().find("    learning_rate=lambda left: 1e-05 + (" + learner.rate + " - 1e-05) * max(left, 0.0),\n") !=
                  std::string::npos,
              learner.name + ": its Python goes down to the final rate");
        parameters.erase("final_rate");
        compiles(RateSchedule::Linear, 0.0f, "a linear schedule ends at 0 unless told");
        Check(script().find("    learning_rate=lambda left: " + learner.rate + " * max(left, 0.0),\n") != std::string::npos,
              learner.name + ": its Python goes down to 0");
        if (learner.type == NodeType::TD3) {
            parameters["actor_warmup_updates"] = "64";
            Check(script().find("group['lr'] = model.critic.optimizer.param_groups[0]['lr'] * min(") != std::string::npos,
                  "TD3: its Python warms the actor up to the schedule's rate");
            parameters["rate_schedule"] = "constant";
            Check(script().find("group['lr'] = model.learning_rate * min(") != std::string::npos,
                  "TD3: its Python warms the actor up to a constant rate");
        }
        parameters["rate_schedule"] = "cosine";
        refused("The rate schedule must be constant or linear, not 'cosine'");
    }
}

void CheckPresentation() {
    using namespace cyxwiz::rl_graph;
    const auto facts = EnvironmentFacts(CartPole());
    Check(facts.size() == 4 && facts[0].value == "4 values" && facts[1].value == "2 choices" &&
              facts[2].value == "500 steps" && facts[3].value == "0.02 s",
          "CartPole's facts");
    const auto pendulum = EnvironmentFacts(Pendulum());
    Check(pendulum.size() == 4 && pendulum[1].value == "1 value in [-3, 3]", "the pendulum's actions and range");
    auto told = Pendulum();
    told.observation.push_back({.name = "Friction", .size = 2, .policy_sees = false});
    Check(EnvironmentFacts(told)[0].value == "6 values, 2 for a value network only", "what the policy does not see is said");
    const auto head = PolicyHeadFacts(CartPole(), 64);
    Check(head.size() == 3 && head[0].value == "Categorical, 2 choices" && head[1].value == "64 -> 2 logits (added)",
          "the Policy Head adds 64 -> 2 logits");
    const auto gaussian = PolicyHeadFacts(Pendulum(), 0);
    Check(gaussian[0].value == "Gaussian, 1 action" && gaussian[1].value == "1 mean (added)",
          "a continuous Policy Head adds a mean");
    Check(ValueHeadFacts(64)[0].value == "64 -> 1 (added)", "the Value Head adds 64 -> 1");

    const std::vector<ListedEnvironment> listed = {{"cyxwiz.builtin:CartPole-v1", "CyxWiz (built in)", CartPole()}};
    const auto choices = EnvironmentChoices(listed, "com.cyxwiz.simulation.mujoco:HalfCheetah-v5");
    Check(choices.size() == 2 && choices[0].label == "com.cyxwiz.simulation.mujoco:HalfCheetah-v5 · not available" &&
              choices[1].label == "CartPole-v1 · CyxWiz (built in)",
          "a saved environment whose plugin is not loaded stays listed, marked");
    {
        auto from_graph = Pendulum();
        from_graph.id = "TaskFromGraph";
        from_graph.name = "Task from the graph";
        from_graph.task_setting = "task";
        const auto named = EnvironmentChoices({{"sim:TaskFromGraph", "Sim", from_graph}}, "sim:TaskFromGraph");
        Check(named.size() == 1 && named[0].label == "Task from the graph · Sim",
              "an environment that takes its task from the graph is listed by its name, not its id");
    }
    Check(StoredSettings({{"setting.frame_skip", "5"}, {"setting.empty", ""}, {"copies", "8"}}) ==
              std::map<std::string, std::string>{{"frame_skip", "5"}},
          "the plugin settings are the setting.* parameters with a value");

    Ids id{};
    Graph g = Pattern(id);
    Check(UpstreamEnvironment(g.nodes, g.links, id.phead) && UpstreamEnvironment(g.nodes, g.links, id.phead)->id == id.env,
          "the Policy Head finds its Environment");
    Check(UpstreamEnvironment(g.nodes, g.links, id.ppo) != nullptr, "PPO finds its Environment");
    Check(UpstreamUnits(g.nodes, g.links, id.phead) == 64 && UpstreamUnits(g.nodes, g.links, id.vhead) == 64,
          "the heads see 64 features");
    Check(TunedPpoSettings("HalfCheetah-v5").has_value() &&
              TunedPpoSettings("HalfCheetah-v5")->learner.at("normalize_observations") == "true" &&
              TunedPpoSettings("HalfCheetah-v5")->policy_head.at("log_std_init") == "-2" &&
              TunedPpoSettings("InvertedPendulum-v5").has_value() && !TunedPpoSettings("Nope-v0").has_value(),
          "tuned settings for the three gate tasks only");
}

// The recorded Stable-Baselines3 curves the dashboard draws under a run of the same settings
void CheckReference() {
    const std::string text = ReadText(CYXWIZ_PPO_REFERENCE_FILE);
    Check(!text.empty(), "the recorded SB3 curves are readable");
    cyxwiz::rl::PpoConfig cartpole;  // test_ppo_trainer's RL Zoo settings
    cartpole.n_steps = 32;
    cartpole.batch_size = 256;
    cartpole.n_epochs = 20;
    cartpole.learning_rate = 1e-3f;
    cartpole.gamma = 0.98f;
    cartpole.gae_lambda = 0.8f;
    const auto ref = cyxwiz::rl::FindPpoReference(text, "CartPole-v1", 8, cartpole);
    Check(ref.has_value() && ref->seeds.size() == 3 && ref->label.find("3 seeds") != std::string::npos,
          "CartPole's reference: 3 seeds");
    if (ref) {
        const auto at = ref->At(70000.0);
        Check(at && *at > 400.0 && *at <= 500.0, "the seeds' mean near 70,000 steps is above 400");
        Check(!ref->At(1e9).has_value(), "no reference past the recorded steps");
    }
    auto other = cartpole;
    other.n_steps = 64;
    Check(!cyxwiz::rl::FindPpoReference(text, "CartPole-v1", 8, other).has_value() &&
              !cyxwiz::rl::FindPpoReference(text, "CartPole-v1", 4, cartpole).has_value(),
          "other settings or copies have no reference");
    other = cartpole;
    other.rate_schedule = cyxwiz::rl::RateSchedule::Linear;
    Check(!cyxwiz::rl::FindPpoReference(text, "CartPole-v1", 8, other).has_value(),
          "a rate that goes down has no reference: the recorded runs keep theirs");
    cartpole.normalize_observations = true;
    Check(!cyxwiz::rl::FindPpoReference(text, "CartPole-v1", 8, cartpole).has_value(),
          "normalised observations have no reference");

    // HalfCheetah's reference normalises (VecNormalize), as its tuned settings do
    cyxwiz::rl::PpoConfig cheetah;
    cheetah.n_steps = 512;
    cheetah.batch_size = 64;
    cheetah.n_epochs = 20;
    cheetah.learning_rate = 2.0633e-05f;
    cheetah.gamma = 0.98f;
    cheetah.gae_lambda = 0.92f;
    cheetah.loss.clip_range = 0.1f;
    cheetah.loss.ent_coef = 0.000401762f;
    cheetah.loss.vf_coef = 0.58096f;
    cheetah.max_grad_norm = 0.8f;
    cheetah.normalize_observations = cheetah.normalize_rewards = true;
    Check(cyxwiz::rl::FindPpoReference(text, "HalfCheetah-v5", 1, cheetah).has_value(),
          "HalfCheetah's normalised run has its normalised reference");
    cheetah.normalize_rewards = false;
    Check(!cyxwiz::rl::FindPpoReference(text, "HalfCheetah-v5", 1, cheetah).has_value(),
          "a run normalising only the observations has none");
}

// The SAC reference matches SB3's SAC defaults for the keys a recorded task
// leaves out (generate_sac_sb3_curves.py's layout)
void CheckSacReference() {
    const std::string text = R"({"versions": {"stable_baselines3": "2.7.1"},
        "columns": ["time/total_timesteps", "rollout/ep_rew_mean", "train/critic_loss", "train/actor_loss",
                    "train/ent_coef"],
        "tasks": [
          {"id": "InvertedPendulum-v5", "copies": 1, "sac": {},
           "runs": [{"seed": 1, "updates": [[1000, 10.0, 0.5, -5.0, 0.8], [2000, 30.0, 0.4, -9.0, 0.6]]},
                    {"seed": 2, "updates": [[1000, 20.0, 0.5, -5.0, 0.8], [2000, null, 0.4, -9.0, 0.6]]}]},
          {"id": "HalfCheetah-v5", "copies": 1, "sac": {"learning_starts": 10000},
           "runs": [{"seed": 1, "updates": [[11000, -280.0, 1.0, -20.0, 0.5]]}]}]})";
    cyxwiz::rl::SacConfig defaults;  // the SAC node's: SB3's
    const auto pendulum = cyxwiz::rl::FindSacReference(text, "InvertedPendulum-v5", 1, defaults);
    Check(pendulum && pendulum->seeds.size() == 2 && pendulum->label == "SB3 2.7.1, 2 seeds",
          "SAC: the pendulum's reference at SB3's defaults, 2 seeds");
    if (pendulum) {
        Check(pendulum->At(1000.0) == 15.0, "SAC: the seeds' mean at 1,000 steps");
        Check(!pendulum->At(2000.0).has_value(), "SAC: a seed without a return there leaves no mean");
    }
    Check(!cyxwiz::rl::FindSacReference(text, "HalfCheetah-v5", 1, defaults).has_value(),
          "SAC: HalfCheetah's reference starts learning at 10,000, not the default 100");
    auto cheetah = defaults;
    cheetah.learning_starts = 10000;
    Check(cyxwiz::rl::FindSacReference(text, "HalfCheetah-v5", 1, cheetah).has_value(),
          "SAC: RL Zoo's HalfCheetah settings have its reference");
    auto other = defaults;
    other.ent_coef_auto = false;
    Check(!cyxwiz::rl::FindSacReference(text, "InvertedPendulum-v5", 1, other).has_value(),
          "SAC: a fixed entropy weight has no reference");
    other = defaults;
    other.buffer_size = 50000;
    Check(!cyxwiz::rl::FindSacReference(text, "InvertedPendulum-v5", 1, other).has_value(),
          "SAC: another replay buffer size has no reference");
    other = defaults;
    other.rate_schedule = cyxwiz::rl::RateSchedule::Linear;
    Check(!cyxwiz::rl::FindSacReference(text, "InvertedPendulum-v5", 1, other).has_value(),
          "SAC: a rate that goes down has no reference");
    Check(!cyxwiz::rl::FindSacReference(text, "InvertedPendulum-v5", 2, defaults).has_value(),
          "SAC: other copies have no reference");

    // The recorded runs are on the environment's defaults
    cyxwiz::plugin::PluginEnvironmentInfo env;
    cyxwiz::plugin::PluginEnvironmentSetting throws;
    throws.key = "throw_every";
    throws.default_value = "0";
    cyxwiz::plugin::PluginEnvironmentSetting ground;
    ground.key = "grounds";
    ground.default_value = "";
    env.settings = {throws, ground};
    Check(cyxwiz::rl::DefaultEnvironmentSettings(env, {}) &&
              cyxwiz::rl::DefaultEnvironmentSettings(env, {{"throw_every", "0.0"}, {"grounds", ""}}),
          "no settings, or the defaults (0.0 as 0), are the recorded environment");
    Check(!cyxwiz::rl::DefaultEnvironmentSettings(env, {{"throw_every", "1"}}) &&
              !cyxwiz::rl::DefaultEnvironmentSettings(env, {{"grounds", "rough"}}) &&
              !cyxwiz::rl::DefaultEnvironmentSettings(env, {{"unknown", "0"}}),
          "throws, a ground or an undeclared key are not (the dashboard draws no reference)");

    // The recorded file: the pendulum at the SAC node's defaults, HalfCheetah at RL Zoo's settings
    const std::string recorded = ReadText(CYXWIZ_SAC_REFERENCE_FILE);
    Check(!recorded.empty(), "SAC: the recorded SB3 curves are readable");
    const auto pendulum_file = cyxwiz::rl::FindSacReference(recorded, "InvertedPendulum-v5", 1, defaults);
    Check(pendulum_file && pendulum_file->seeds.size() == 3, "SAC: the pendulum's recorded reference, 3 seeds");
    if (pendulum_file) {
        const auto at = pendulum_file->At(120000.0);
        Check(at && *at > 900.0 && *at <= 1000.0, "SAC: the pendulum's seeds' mean near 120,000 steps is above 900");
    }
    const auto cheetah_file = cyxwiz::rl::FindSacReference(recorded, "HalfCheetah-v5", 1, cheetah);
    Check(cheetah_file && cheetah_file->seeds.size() == 3, "SAC: HalfCheetah's recorded reference, 3 seeds");
    if (cheetah_file) {
        const auto at = cheetah_file->At(1000000.0);
        Check(at && *at > 5000.0, "SAC: HalfCheetah's seeds' mean at 1,000,000 steps is above 5,000");
    }
}

// TD3's reference (TOFIX216 TD3 U5): the recorded runs' settings, their
// Gaussian noise included, must be the node's
void CheckTd3Reference() {
    const std::string text = R"({"versions": {"stable_baselines3": "2.7.1"},
        "columns": ["time/total_timesteps", "rollout/ep_rew_mean", "train/critic_loss", "train/actor_loss"],
        "tasks": [
          {"id": "InvertedPendulum-v5", "copies": 1, "td3": {"noise_std": 0.1},
           "runs": [{"seed": 1, "updates": [[1000, 10.0, 0.5, -5.0], [2000, 30.0, 0.4, -9.0]]},
                    {"seed": 2, "updates": [[1000, 20.0, 0.5, -5.0], [2000, 50.0, 0.4, -9.0]]}]},
          {"id": "HalfCheetah-v5", "copies": 1, "td3": {"learning_starts": 10000, "noise_std": 0.1},
           "runs": [{"seed": 1, "updates": [[11000, -280.0, 1.0, -20.0]]}]}]})";
    cyxwiz::rl::Td3Config defaults;  // the TD3 node's: SB3's, with RL Zoo's noise 0.1
    const auto pendulum = cyxwiz::rl::FindTd3Reference(text, "InvertedPendulum-v5", 1, defaults);
    Check(pendulum && pendulum->seeds.size() == 2 && pendulum->At(2000.0) == 40.0,
          "TD3: the pendulum's reference at the node's defaults, the seeds' mean");
    auto cheetah = defaults;
    cheetah.learning_starts = 10000;
    auto ramp = defaults;
    ramp.actor_warmup_updates = 64;
    Check(!cyxwiz::rl::FindTd3Reference(text, "InvertedPendulum-v5", 1, ramp),
          "a warmed-up actor does not match a constant-rate reference");
    auto falling = defaults;
    falling.rate_schedule = cyxwiz::rl::RateSchedule::Linear;
    Check(!cyxwiz::rl::FindTd3Reference(text, "InvertedPendulum-v5", 1, falling).has_value(),
          "TD3: a rate that goes down has no reference");
    Check(!cyxwiz::rl::FindTd3Reference(text, "HalfCheetah-v5", 1, defaults).has_value() &&
              cyxwiz::rl::FindTd3Reference(text, "HalfCheetah-v5", 1, cheetah).has_value(),
          "TD3: HalfCheetah's reference is RL Zoo's settings'");
    auto quiet = defaults;
    quiet.action_noise = false;
    auto louder = defaults;
    louder.action_noise_std = 0.2f;
    auto delayed = defaults;
    delayed.policy_delay = 3;
    Check(!cyxwiz::rl::FindTd3Reference(text, "InvertedPendulum-v5", 1, quiet).has_value() &&
              !cyxwiz::rl::FindTd3Reference(text, "InvertedPendulum-v5", 1, louder).has_value() &&
              !cyxwiz::rl::FindTd3Reference(text, "InvertedPendulum-v5", 1, delayed).has_value(),
          "TD3: no noise, other noise or another policy delay has no reference");

    // The recorded file: the pendulum at the TD3 node's defaults, HalfCheetah at RL Zoo's settings
    const std::string recorded = ReadText(CYXWIZ_TD3_REFERENCE_FILE);
    Check(!recorded.empty(), "TD3: the recorded SB3 curves are readable");
    const auto pendulum_file = cyxwiz::rl::FindTd3Reference(recorded, "InvertedPendulum-v5", 1, defaults);
    Check(pendulum_file && pendulum_file->seeds.size() == 3, "TD3: the pendulum's recorded reference, 3 seeds");
    if (pendulum_file) {
        const auto at = pendulum_file->At(130000.0);
        Check(at && *at > 900.0 && *at <= 1000.0, "TD3: the pendulum's seeds' mean near 130,000 steps is above 900");
    }
    const auto cheetah_file = cyxwiz::rl::FindTd3Reference(recorded, "HalfCheetah-v5", 1, cheetah);
    Check(cheetah_file && cheetah_file->seeds.size() == 6, "TD3: HalfCheetah's recorded reference, 6 seeds");
    if (cheetah_file) {
        const auto at = cheetah_file->At(1000000.0);
        Check(at && *at > 5000.0, "TD3: HalfCheetah's seeds' mean at 1,000,000 steps is above 5,000");
    }
}

// DQN's reference (TOFIX216 DQN V5): the recorded runs' settings must be the
// node's as Tuned for CartPole-v1 sets them
void CheckDqnReference() {
    const std::string text = R"({"versions": {"stable_baselines3": "2.7.1"},
        "columns": ["time/total_timesteps", "rollout/ep_rew_mean", "train/loss", "rollout/exploration_rate"],
        "tasks": [
          {"id": "CartPole-v1", "copies": 1, "total_timesteps": 50000,
           "dqn": {"learning_rate": 0.0023, "batch_size": 64, "buffer_size": 100000, "learning_starts": 1000,
                   "gamma": 0.99, "target_update_interval": 10, "train_freq": 256, "gradient_steps": 128,
                   "exploration_fraction": 0.16, "exploration_final_eps": 0.04, "net_arch": [256, 256]},
           "runs": [{"seed": 1, "updates": [[1000, 20.0, 0.1, 0.9], [2000, 30.0, 0.2, 0.8]]},
                    {"seed": 2, "updates": [[1000, 22.0, 0.1, 0.9], [2000, 34.0, 0.2, 0.8]]}]}]})";
    Ids id{};
    Graph g = DqnPattern(id, 256);
    const auto preset = cyxwiz::rl_graph::TunedDqnSettings("CartPole-v1");
    if (preset)
        for (const auto& [k, v] : preset->learner) g.At(id.ppo).parameters[k] = v;
    const auto config = Compile(g);
    Check(config.rl != nullptr, "the tuned DQN graph compiles:" + Issues(config));
    if (!config.rl) return;
    const auto tuned = config.rl->dqn;
    const auto found = cyxwiz::rl::FindDqnReference(text, "CartPole-v1", 1, tuned);
    Check(found && found->seeds.size() == 2 && found->At(2000.0) == 32.0,
          "DQN: CartPole's reference at the Tuned for settings, the seeds' mean");
    auto missing_steps = nlohmann::json::parse(text);
    missing_steps["tasks"][0].erase("total_timesteps");
    Check(!cyxwiz::rl::FindDqnReference(missing_steps.dump(), "CartPole-v1", 1, tuned).has_value(),
          "DQN: a recording without the planned step count cannot establish the exploration schedule");
    Check(!cyxwiz::rl::FindDqnReference(text, "CartPole-v1", 1, cyxwiz::rl::DqnConfig{}).has_value() &&
              !cyxwiz::rl::FindDqnReference(text, "CartPole-v1", 2, tuned).has_value(),
          "DQN: SB3's defaults or two copies have no reference");
    auto other_end = tuned;
    other_end.exploration_final_eps = 0.05f;
    auto other_target = tuned;
    other_target.target_update_interval = 100;
    auto falling = tuned;
    falling.rate_schedule = cyxwiz::rl::RateSchedule::Linear;
    Check(!cyxwiz::rl::FindDqnReference(text, "CartPole-v1", 1, falling).has_value(),
          "DQN: a rate that goes down has no reference");
    Check(!cyxwiz::rl::FindDqnReference(text, "CartPole-v1", 1, other_end).has_value() &&
              !cyxwiz::rl::FindDqnReference(text, "CartPole-v1", 1, other_target).has_value(),
          "DQN: another epsilon end or target interval has no reference");

    // The recorded file: CartPole at the Tuned for settings, SB3's three seeds
    const std::string recorded = ReadText(CYXWIZ_DQN_REFERENCE_FILE);
    Check(!recorded.empty(), "DQN: the recorded SB3 curves are readable");
    const auto cartpole = cyxwiz::rl::FindDqnReference(recorded, "CartPole-v1", 1, tuned);
    Check(cartpole && cartpole->seeds.size() == 3, "DQN: CartPole's recorded reference, 3 seeds");
    auto longer = tuned;
    longer.total_timesteps *= 2;
    Check(!cyxwiz::rl::FindDqnReference(recorded, "CartPole-v1", 1, longer).has_value(),
          "DQN: doubling total steps changes the exploration schedule and removes the reference");
    if (cartpole) {
        const auto at = cartpole->At(40000.0);
        Check(at && *at > 100.0 && *at < 500.0, "DQN: the seeds' mean at 40,000 steps is between 100 and 500");
        // Recorded with Q layers of 256 and 256: the tuned 256-256 graph has it, the pattern's 64-64 does not
        Check(cartpole->layers == std::vector<int>({256, 256}) && cyxwiz::rl::SameLayers(*cartpole, *config.rl),
              "DQN: the reference's layers are the tuned graph's");
        Graph narrow = DqnPattern(id, 64);
        if (preset)
            for (const auto& [k, v] : preset->learner) narrow.At(id.ppo).parameters[k] = v;
        const auto narrow_config = Compile(narrow);
        Check(narrow_config.rl && !cyxwiz::rl::SameLayers(*cartpole, *narrow_config.rl),
              "DQN: a 64-64 graph gets no 256-256 reference");
    }
}

// A pattern-format graph file (a "template" of nodes by string id and links
// by pin index), built as the editor's LoadPatternAsGraph builds it
bool LoadExample(const std::filesystem::path& path, Graph& g, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    nlohmann::json doc;
    try {
        in >> doc;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    std::map<std::string, int> ids;
    for (const auto& n : doc.at("template").at("nodes")) {
        const auto type = gui::ResolveNodeTypeImportName(n.at("type").get<std::string>());
        if (!type) {
            error = "unknown node type " + n.at("type").get<std::string>();
            return false;
        }
        const int id = g.Add(*type, n.value("name", n.at("type").get<std::string>()));
        ids[n.at("id").get<std::string>()] = id;
        if (n.contains("params"))
            for (const auto& [k, v] : n.at("params").items()) g.At(id).parameters[k] = v.get<std::string>();
        // The MuJoCo plugin is not loaded here: its tasks resolve to the test's facts
        const std::string mujoco = "com.cyxwiz.simulation.mujoco:";
        const auto environment = g.At(id).parameters.find("environment");
        if (*type == NodeType::RLEnvironment && environment != g.At(id).parameters.end() &&
            environment->second.rfind(mujoco, 0) == 0)
            environment->second = "test.continuous:" + environment->second.substr(mujoco.size());
    }
    for (const auto& l : doc.at("template").at("links")) {
        const auto from = ids.find(l.at("from").get<std::string>());
        const auto to = ids.find(l.at("to").get<std::string>());
        if (from == ids.end() || to == ids.end()) {
            error = "a link to a node the graph does not have";
            return false;
        }
        g.Link(from->second, to->second, l.value("from_pin", 0), l.value("to_pin", 0));
    }
    return true;
}

void CheckExamples() {
    int sac_examples = 0;
    int td3_examples = 0;
    int dqn_examples = 0;
    const std::string sac_reference = ReadText(CYXWIZ_SAC_REFERENCE_FILE);
    const std::string td3_reference = ReadText(CYXWIZ_TD3_REFERENCE_FILE);
    const std::string dqn_reference = ReadText(CYXWIZ_DQN_REFERENCE_FILE);
    for (const auto& entry : std::filesystem::directory_iterator(CYXWIZ_RL_EXAMPLES_DIR)) {
        if (entry.path().extension() != ".cyxgraph") continue;
        const std::string name = entry.path().filename().string();
        Graph g;
        std::string error;
        Check(LoadExample(entry.path(), g, error), name + " loads: " + error);
        const auto config = Compile(g);
        Check(config.is_valid && config.rl, name + " compiles:" + Issues(config));
        if (!config.rl) continue;
        const auto& rl = *config.rl;
        if (rl.algorithm == cyxwiz::RLAlgorithm::DQN) {
            ++dqn_examples;
            const auto& d = rl.dqn;
            // The gate's runs: one copy, RL Zoo's CartPole settings and Q layers of 256 and 256 with ReLU
            Check(rl.copies == 1 && rl.q_layers.size() == 4 && rl.q_layers[0].units == 256 &&
                      rl.q_layers[2].units == 256 && rl.q_layers[1].type == NodeType::ReLU && rl.policy_layers.empty(),
                  name + ": one copy, Q layers of 256 and 256 with ReLU");
            Check(rl.environment.id == "CartPole-v1" && d.total_timesteps == 50000 && d.learning_starts == 1000 &&
                      d.train_freq == 256 && d.gradient_steps == 128 && d.target_update_interval == 10,
                  name + ": RL Zoo's CartPole settings, 50,000 steps");
            const auto ref = cyxwiz::rl::FindDqnReference(dqn_reference, rl.environment.id, rl.copies, d);
            Check(ref && ref->seeds.size() == 3 && cyxwiz::rl::SameLayers(*ref, rl),
                  name + " has the recorded SB3 reference on the dashboard, with its layers");
            continue;
        }
        if (rl.algorithm == cyxwiz::RLAlgorithm::TD3) {
            ++td3_examples;
            const auto& t = rl.td3;
            // The gate's runs: one copy, 400-300 ReLU, Gaussian noise of 0.1, InvertedPendulum at the
            // defaults to 950 within 150,000 steps, HalfCheetah at RL Zoo's
            Check(rl.copies == 1 && rl.policy_layers.size() == 4 && rl.q_layers.size() == 4 &&
                      rl.policy_layers[0].units == 400 && rl.policy_layers[2].units == 300 &&
                      rl.policy_layers[1].type == NodeType::ReLU && t.action_noise && t.action_noise_std == 0.1f,
                  name + ": one copy, layers of 400 and 300 with ReLU, noise 0.1");
            if (rl.environment.id == "InvertedPendulum-v5")
                Check(t.total_timesteps == 150000 && t.target_return == 950.0f && t.learning_starts == 100,
                      name + ": the defaults, stopping at 950 within 150,000 steps");
            else
                Check(rl.environment.id == "HalfCheetah-v5" && t.total_timesteps == 1000000 &&
                          t.learning_starts == 10000 && std::isnan(t.target_return),
                      name + ": RL Zoo's HalfCheetah settings, all 1,000,000 steps");
            const auto ref = cyxwiz::rl::FindTd3Reference(td3_reference, rl.environment.id, rl.copies, t);
            const size_t seeds = rl.environment.id == "HalfCheetah-v5" ? 6 : 3;  // HalfCheetah's six SB3 seeds
            Check(ref && ref->seeds.size() == seeds, name + " has the recorded SB3 reference on the dashboard");
            continue;
        }
        if (rl.algorithm != cyxwiz::RLAlgorithm::SAC) continue;
        ++sac_examples;
        const auto& c = rl.sac;
        // The stability gate's runs: one copy, 256-256 ReLU, InvertedPendulum
        // at the defaults to 950 within 150,000 steps, HalfCheetah at RL Zoo's
        Check(rl.copies == 1 && rl.policy_layers.size() == 4 && rl.q_layers.size() == 4 &&
                  rl.policy_layers[1].type == NodeType::ReLU,
              name + ": one copy, two layers of 256 with ReLU");
        if (rl.environment.id == "InvertedPendulum-v5")
            Check(c.total_timesteps == 150000 && c.target_return == 950.0f && c.learning_starts == 100,
                  name + ": the defaults, stopping at 950 within 150,000 steps");
        else
            Check(rl.environment.id == "HalfCheetah-v5" && c.total_timesteps == 1000000 &&
                      c.learning_starts == 10000 && std::isnan(c.target_return),
                  name + ": RL Zoo's HalfCheetah settings, all 1,000,000 steps");
        const auto ref = cyxwiz::rl::FindSacReference(sac_reference, rl.environment.id, rl.copies, c);
        Check(ref && ref->seeds.size() == 3, name + " has the recorded SB3 reference on the dashboard");
    }
    Check(sac_examples == 2 && td3_examples == 2 && dqn_examples == 1,
          "the two SAC, the two TD3 and the DQN examples are checked");
}

void CheckSac() {
    using namespace cyxwiz::rl_graph;
    const std::string pendulum_key = "test.continuous:InvertedPendulum-v5";
    Ids id{};
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.At(id.env).parameters["copies"] = "1";
        Check(cyxwiz::HasTrainingGraphStructure(g.nodes), "the toolbar lets Train start a SAC graph");
        const auto config = Compile(g);
        Check(config.is_valid && config.rl, "the SAC pattern compiles:" + Issues(config));
        if (!config.rl) return;
        const auto& rl = *config.rl;
        const std::vector<NodeType> mlp = {NodeType::Dense, NodeType::ReLU, NodeType::Dense, NodeType::ReLU};
        std::vector<NodeType> q;
        for (const auto& l : rl.q_layers) q.push_back(l.type);
        Check(rl.algorithm == cyxwiz::RLAlgorithm::SAC && q == mlp && rl.value_layers.empty() &&
                  rl.policy_layers.size() == 4 && rl.policy_outputs == 1,
              "SAC: a policy chain, a Q chain, no value chain, 1 action");
        Check(rl.learner_node_id == id.ppo && rl.q_head_node_id == id.vhead && rl.value_head_node_id == -1,
              "the SAC and Q Head ids are kept");
        const auto& c = rl.sac;
        Check(c.total_timesteps == 1000000 && c.buffer_size == 1000000 && c.learning_starts == 100 &&
                  c.batch_size == 256 && c.learning_rate == 3e-4f && c.gamma == 0.99f && c.tau == 0.005f &&
                  c.train_freq == 1 && c.gradient_steps == 1 && c.target_update_interval == 1 && c.ent_coef_auto &&
                  c.ent_coef == 1.0f && c.target_entropy_auto && c.target_entropy == -1.0f &&
                  !c.normalize_observations && std::isnan(c.target_return),
              "SAC's defaults are Stable-Baselines3's, the target entropy minus the actions");
        // The actor and the Q chain on [observation | action], at SAC's batch
        Check(!cyxwiz::ForecastRLNetworks(rl, cyxwiz::DeviceType::CPU, 0).fused, "SAC: no fused kernels on the CPU");
        const bool cuda_provider =
            !cyxwiz::NeuralProviderRegistry::Instance().ListServing({cyxwiz::DeviceType::CUDA, 0}).empty();
        Check(cyxwiz::ForecastRLNetworks(rl, cyxwiz::DeviceType::CUDA, 0).fused == cuda_provider,
              "SAC's actor and Q networks are expected fused on CUDA exactly when a provider serves CUDA");
        if (cuda_provider) {
            auto huge = rl;  // a batch past the backward's rows
            huge.sac.batch_size = 70000;
            Check(!cyxwiz::ForecastRLNetworks(huge, cyxwiz::DeviceType::CUDA, 0).fused,
                  "a SAC batch past the backward's 65,536 rows is not expected fused");
        }
        // A HalfCheetah-sized SAC (17 observations, 6 actions, 256-wide
        // networks, batch 256): fused on CUDA; on OpenCL above the provider's
        // ceiling, so on ArrayFire, the actor named with the provider's detail
        auto cheetah = rl;
        cheetah.observation_size = 17;
        cheetah.policy_outputs = 6;
        const auto [policy_units, q_units] = cyxwiz::RLNetworkUnits(cheetah);
        for (const auto device : {cyxwiz::DeviceType::OPENCL, cyxwiz::DeviceType::CUDA}) {
            const bool opencl = device == cyxwiz::DeviceType::OPENCL;
            if (cyxwiz::NeuralProviderRegistry::Instance().ListServing({device, 0}).empty()) {
                std::printf("SAC 17-256-256-6 at 256 on %s: no provider serves it here; not checked\n",
                            opencl ? "OpenCL" : "CUDA");
                continue;
            }
            const auto forecast = cyxwiz::ForecastRLNetworks(cheetah, device, 0);
            std::printf("Compile, SAC 17-256-256-6 at 256 on %s: %s\n", opencl ? "OpenCL" : "CUDA",
                        cyxwiz::rl_device::CompileAdvice(opencl ? "OpenCL" : "CUDA", policy_units, q_units, forecast,
                                                         false)
                            .c_str());
            if (!opencl) {
                Check(forecast.fused, "a HalfCheetah-sized SAC is expected fused on CUDA: " + forecast.why);
                continue;
            }
            Check(!forecast.fused && forecast.reason == "opencl_provider_above_retention_ceiling" &&
                      forecast.why.rfind("actor: cyxwiz.opencl-cell declined this network: this call is 18,677,760 "
                                         "rows x weights; above 5,000,000",
                                         0) == 0,
                  "a HalfCheetah-sized SAC on OpenCL is above the provider's ceiling, the actor first: " +
                      forecast.why);
        }

        g.At(id.ppo).parameters["ent_coef_mode"] = "fixed";
        g.At(id.ppo).parameters["ent_coef"] = "0.2";
        g.At(id.ppo).parameters["target_entropy_mode"] = "typed";
        g.At(id.ppo).parameters["target_entropy"] = "-3";
        g.At(id.ppo).parameters["stop_at_return"] = "true";
        g.At(id.ppo).parameters["target_return"] = "950";
        const auto fixed = Compile(g);
        Check(fixed.rl && !fixed.rl->sac.ent_coef_auto && fixed.rl->sac.ent_coef == 0.2f &&
                  !fixed.rl->sac.target_entropy_auto && fixed.rl->sac.target_entropy == -3.0f &&
                  fixed.rl->sac.target_return == 950.0f,
              "a fixed entropy weight, a typed target entropy and a target return are read");
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);  // CartPole: a choice of actions
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "SAC learns continuous actions"),
              "SAC on a choice of actions is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.Unlink(id.vhead, id.ppo);
        g.Unlink(id.va2, id.vhead);
        const int value = g.Add(NodeType::ValueHead, "Value Head");
        g.Link(id.va2, value);
        g.Link(value, id.ppo, 0, 2);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "Connect a Q Head to SAC's Q"),
              "a Value Head into SAC's Q is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.At(id.ppo).parameters["buffer_size"] = "100";
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error,
                                           "Batch size 256 is larger than the replay buffer (100 steps)"),
              "a batch larger than the buffer is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.Unlink(id.env, id.v1);
        const int norm = g.Add(NodeType::LayerNorm, "Layer Norm");
        g.Link(id.env, norm);
        g.Link(norm, id.v1);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "Start the Q layers with a Dense"),
              "a Q branch not starting with a Dense is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.At(id.ppo).parameters["tau"] = "0";
        g.At(id.ppo).parameters["learning_starts"] = "-5";
        const auto config = Compile(g);
        Check(!config.is_valid &&
                  HasIssue(config, cyxwiz::IssueLevel::Error,
                           "The discount and the target update must each be in (0, 1]") &&
                  HasIssue(config, cyxwiz::IssueLevel::Error, "the random steps first at least 0"),
              "a target update of 0 and negative random steps are refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.Add(NodeType::PPO, "PPO");
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "keep one PPO, SAC, TD3 or DQN node"),
              "two learners are refused:" + Issues(config));
    }

    // Presentation
    const auto q = QHeadFacts(256, 6);
    Check(q.size() == 3 && q[0].value == "256 -> 1 (added)" && q[1].value.find("6 values") != std::string::npos,
          "the Q Head adds 256 -> 1 and takes the 6 actions at the first Q layer");
    const auto squashed = PolicyHeadFacts(Pendulum(), 256, NodeType::SAC);
    Check(squashed.size() == 3 && squashed[0].value == "Gaussian squashed by tanh, 1 action" &&
              squashed[1].value == "256 -> 1 mean and 256 -> 1 log std (added)",
          "a SAC Policy Head adds a mean and a log std per action");
    {
        cyxwiz::RLTrainingConfiguration huge;
        huge.algorithm = cyxwiz::RLAlgorithm::SAC;
        huge.keeping.keep = 2;
        huge.sac.buffer_size = huge.sac.total_timesteps = std::numeric_limits<int64_t>::max();
        huge.sac.report_every = 2;
        Check(RunDiskText(RunDiskFor(huge)) == "Checkpoint storage exceeds the supported size range.",
              "oversized checkpoint estimates do not wrap");
        huge.sac.total_timesteps = 20;
        huge.sac.buffer_size = 20;
        huge.observation_size = std::numeric_limits<size_t>::max();
        huge.policy_outputs = 2;
        Check(RunDiskFor(huge).total == std::numeric_limits<uint64_t>::max(),
              "oversized networks do not wrap the checkpoint estimate");
    }
    Check(ReplayMemoryText(cyxwiz::rl::ReplayBuffer::BytesFor(1000000, 17, 6)) == "about 168 MB" &&
              ReplayMemoryText(cyxwiz::rl::ReplayBuffer::BytesFor(10000000, 17, 6)) == "about 1.7 GB" &&
              cyxwiz::rl::ReplayBuffer::BytesFor(0, 17, 6) == 0,
          "HalfCheetah's replay buffer of 1M steps is about 168 MB");
    {
        const uint64_t gpu = 4294967296ull;  // a 4 GiB card
        const auto fits =
            ReplayFitText(cyxwiz::rl::ReplayBuffer::BytesFor(1000000, 17, 6), "NVIDIA GeForce GTX 1050 Ti", gpu);
        Check(fits.text == "about 168 MB, 4 % of the NVIDIA GeForce GTX 1050 Ti's 4.3 GB" && fits.advice.empty(),
              "the buffer against the device's memory");
        const auto tight = ReplayFitText(cyxwiz::rl::ReplayBuffer::BytesFor(20000000, 17, 6), "GPU", gpu);
        Check(tight.text == "about 3.4 GB, 78 % of the GPU's 4.3 GB" && !tight.advice.empty(),
              "a buffer that leaves the networks little room says so");
        const auto over = ReplayFitText(cyxwiz::rl::ReplayBuffer::BytesFor(30000000, 17, 6), "", gpu);
        Check(over.text == "about 5 GB, more than the training device's 4.3 GB" &&
                  over.advice == "The replay buffer does not fit the training device: lower Buffer size.",
              "a buffer the device cannot hold");
        Check(ReplayFitText(1000, "x", 0).text == "about 1 MB on the training device" &&
                  ReplayFitText(1000, "x", 0).advice.empty(),
              "the device's memory not known");
    }
    Check(AutoTargetEntropyText(6) == "-6 (minus the 6 actions)" &&
              AutoTargetEntropyText(1) == "-1 (minus the 1 action)",
          "the automatic target entropy reads as minus the actions");
    const auto preset = TunedSacSettings("HalfCheetah-v5");
    Check(preset && preset->learner.at("learning_starts") == "10000" && preset->environment.at("copies") == "1" &&
              !TunedSacSettings("InvertedPendulum-v5") && !TunedSacSettings("CartPole-v1"),
          "SAC is tuned for HalfCheetah only (RL Zoo)");
    if (preset) {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::SAC);
        g.At(id.env).parameters["environment"] = pendulum_key;
        for (const auto& [k, v] : preset->learner) g.At(id.ppo).parameters[k] = v;
        const auto config = Compile(g);
        Check(config.rl && config.rl->sac.learning_starts == 10000 && config.rl->sac.buffer_size == 1000000,
              "the HalfCheetah preset's values compile:" + Issues(config));
    }
}

// TD3 (TOFIX216 TD3 U1): the node compiles to a Td3Config with SB3's names
// and defaults (RL Zoo's noise), the Q branch as SAC's, and its refusals
void CheckTd3() {
    using namespace cyxwiz::rl_graph;
    const std::string pendulum_key = "test.continuous:InvertedPendulum-v5";
    Ids id{};
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::TD3);
        g.At(id.env).parameters["environment"] = pendulum_key;
        Check(cyxwiz::HasTrainingGraphStructure(g.nodes), "the toolbar sees a TD3 graph as a training graph");
        const auto config = Compile(g);
        Check(config.is_valid && config.rl, "the TD3 graph compiles:" + Issues(config));
        if (!config.rl) return;
        const auto& rl = *config.rl;
        Check(rl.algorithm == cyxwiz::RLAlgorithm::TD3 && rl.q_layers.size() == 4 && rl.value_layers.empty() &&
                  rl.policy_layers.size() == 4 && rl.policy_outputs == 1 && rl.learner_node_id == id.ppo &&
                  rl.q_head_node_id == id.vhead,
              "TD3: a policy chain, a Q chain, no value chain, 1 action");
        Check(std::string(cyxwiz::RLAlgorithmName(rl.algorithm)) == "TD3" && cyxwiz::UsesTwinQ(rl.algorithm) &&
                  !cyxwiz::UsesTwinQ(cyxwiz::RLAlgorithm::PPO),
              "TD3 is named and trains Q networks");
        const auto& c = rl.td3;
        Check(c.total_timesteps == 1000000 && c.buffer_size == 1000000 && c.learning_starts == 100 &&
                  c.batch_size == 256 && c.learning_rate == 1e-3f && c.gamma == 0.99f && c.tau == 0.005f &&
                  c.train_freq == 1 && c.gradient_steps == 1 && c.policy_delay == 2 && c.actor_warmup_updates == 0 &&
                  c.action_noise &&
                  c.action_noise_std == 0.1f && c.target_policy_noise == 0.2f && c.target_noise_clip == 0.5f &&
                  !c.normalize_observations && std::isnan(c.target_return),
              "TD3's defaults are Stable-Baselines3's, with RL Zoo's Gaussian noise 0.1");
        Check(!cyxwiz::ForecastRLNetworks(rl, cyxwiz::DeviceType::CPU, 0).fused, "TD3: no fused kernels on the CPU");
        const bool cuda_provider =
            !cyxwiz::NeuralProviderRegistry::Instance().ListServing({cyxwiz::DeviceType::CUDA, 0}).empty();
        Check(cyxwiz::ForecastRLNetworks(rl, cyxwiz::DeviceType::CUDA, 0).fused == cuda_provider,
              "TD3's 256-unit actor and Q networks are expected fused on CUDA exactly when a provider serves CUDA");
        {
            // HalfCheetah's TD3 (17 observations, 6 actions, 400-300, batch
            // 256): each critic 33,152,000 rows x weights per call, above the
            // fused networks' size limit on CUDA, whether or not a provider
            // serves it: ArrayFire by design, said without a refusal
            auto cheetah = rl;
            cheetah.observation_size = 17;
            cheetah.policy_outputs = 6;
            for (auto* layers : {&cheetah.policy_layers, &cheetah.q_layers}) {
                int dense = 0;
                for (auto& layer : *layers)
                    if (layer.type == NodeType::Dense) layer.units = dense++ == 0 ? 400 : 300;
            }
            const auto forecast = cyxwiz::ForecastRLNetworks(cheetah, cyxwiz::DeviceType::CUDA, 0);
            const auto [policy_units, q_units] = cyxwiz::RLNetworkUnits(cheetah);
            const std::string advice =
                cyxwiz::rl_device::CompileAdvice("CUDA", policy_units, q_units, forecast, true);
            std::printf("Compile, TD3 17-400-300-6 at 256 on CUDA: %s\n", advice.c_str());
            Check(forecast.above_limit && !forecast.fused && forecast.reason == "dense_chain_above_ceiling" &&
                      forecast.why ==
                          "critic, twin critic, target critic and twin target critic: 33,152,000 rows x weights per "
                          "call each. The fused small-network kernels are faster up to 20,000,000 rows x weights (a "
                          "reference figure from a GTX 1050 Ti; Verify measures your GPU)" &&
                      advice.rfind("The networks run as ArrayFire operations on CUDA by design: " + forecast.why + ".",
                                   0) == 0 &&
                      advice.find("refuse") == std::string::npos && advice.find("Small networks") == std::string::npos,
                  "a HalfCheetah-sized TD3 is above the size limit on CUDA, by design: " + advice);
            Check(!cyxwiz::ForecastRLNetworks(cheetah, cyxwiz::DeviceType::CPU, 0).above_limit,
                  "the CPU has no fused kernels, so no limit");
        }

        g.At(id.ppo).parameters["action_noise"] = "none";
        g.At(id.ppo).parameters["action_noise_std"] = "0";  // moot without noise
        g.At(id.ppo).parameters["policy_delay"] = "3";
        for (const char* value : {"-1", "1.5", "1e30"}) {
            g.At(id.ppo).parameters["actor_warmup_updates"] = value;
            Check(!Compile(g).is_valid, "invalid TD3 actor warm-up rejected");
        }
        g.At(id.ppo).parameters["actor_warmup_updates"] = "0";
        const auto export_td3 = [&]() {
            return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch).code;
        };
        Check(export_td3().find("warm_up_actor") == std::string::npos, "constant actor rate needs no hook");
        g.At(id.ppo).parameters["actor_warmup_updates"] = "64";
        const auto script = export_td3();
        const auto hook = script.find("model.actor.optimizer.register_step_pre_hook");
        Check(script.find("actor_warmup_updates = 64") != std::string::npos &&
                  hook != std::string::npos && hook < script.find("model.learn("),
              "TD3 Python export applies warm-up only to the actor before learning");
        g.At(id.ppo).parameters["target_policy_noise"] = "0.1";
        g.At(id.ppo).parameters["target_noise_clip"] = "0.3";
        g.At(id.ppo).parameters["stop_at_return"] = "true";
        g.At(id.ppo).parameters["target_return"] = "950";
        const auto typed = Compile(g);
        Check(typed.rl && !typed.rl->td3.action_noise && typed.rl->td3.policy_delay == 3 &&
                  typed.rl->td3.actor_warmup_updates == 64 && typed.rl->td3.target_policy_noise == 0.1f && typed.rl->td3.target_noise_clip == 0.3f &&
                  typed.rl->td3.target_return == 950.0f,
              "no noise, a policy delay, the target smoothing and a target return are read:" + Issues(typed));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::TD3);  // CartPole: a choice of actions
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "TD3 learns continuous actions"),
              "TD3 on a choice of actions is refused:" + Issues(config));
    }
    for (const NodeType learner : {NodeType::SAC, NodeType::TD3}) {
        Graph g = Pattern(id, 64, NodeType::ReLU, learner);
        g.At(id.env).parameters["environment"] = "test.unbounded:Pendulum";
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "needs bounded actions"),
              "an environment without action bounds is refused at Compile, as Train refuses it:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::TD3);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.Unlink(id.vhead, id.ppo);
        g.Unlink(id.va2, id.vhead);
        const int value = g.Add(NodeType::ValueHead, "Value Head");
        g.Link(id.va2, value);
        g.Link(value, id.ppo, 0, 2);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "Connect a Q Head to TD3's Q"),
              "a Value Head into TD3's Q is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::TD3);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.At(id.ppo).parameters["policy_delay"] = "0";
        g.At(id.ppo).parameters["action_noise_std"] = "0";
        g.At(id.ppo).parameters["buffer_size"] = "100";
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "policy every must each be at least 1") &&
                  HasIssue(config, cyxwiz::IssueLevel::Error, "The noise std must be above 0") &&
                  HasIssue(config, cyxwiz::IssueLevel::Error,
                           "Batch size 256 is larger than the replay buffer (100 steps)"),
              "a policy delay of 0, Gaussian noise of std 0 and a batch past the buffer are refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 256, NodeType::ReLU, NodeType::TD3);
        g.At(id.env).parameters["environment"] = pendulum_key;
        g.Add(NodeType::SAC, "SAC");
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "keep one PPO, SAC, TD3 or DQN node"),
              "TD3 beside SAC is refused:" + Issues(config));
    }

    // Presentation
    {
        Graph g = Pattern(id, 300, NodeType::ReLU, NodeType::TD3);
        Check(LearnerFed(g.nodes, g.links, id.phead) == NodeType::TD3 &&
                  LearnerFed(g.nodes, g.links, id.vhead) == NodeType::TD3 &&
                  LearnerFed(g.nodes, g.links, id.p1) == NodeType::Unknown,
              "the heads know they feed TD3");
    }
    const auto action = PolicyHeadFacts(Pendulum(), 300, NodeType::TD3);
    Check(action.size() == 4 &&
              action[0].value == "deterministic: tanh of the layer, 1 action, scaled to the action bounds" &&
              action[1].value == "300 -> 1 action (added)",
          "a TD3 Policy Head adds one tanh action per action");
    const auto q = QHeadFacts(300, 6, NodeType::TD3);
    Check(q.size() == 4 && q[2].value == "2 Q networks and a target copy of each (built by TD3)" &&
              q[3].label == "Policy",
          "the Q Head under TD3 says the policy learns from Q network 1");
    Check(ExplorationNoiseText(true, "0.1") == "Gaussian noise, std 0.1 of the action range, after the random steps" &&
              ExplorationNoiseText(false, "0.1") == "None: the policy's own actions after the random steps",
          "TD3's exploration reads as its noise");
    const auto preset = TunedTd3Settings("HalfCheetah-v5");
    Check(preset && preset->learner.at("learning_starts") == "10000" && preset->learner.at("action_noise_std") == "0.1" &&
              preset->learner.at("learning_rate") == "0.001" && preset->environment.at("copies") == "1" &&
              !TunedTd3Settings("InvertedPendulum-v5") && !TunedTd3Settings("CartPole-v1"),
          "TD3 is tuned for HalfCheetah only (RL Zoo's mujoco defaults)");
    if (preset) {
        Graph g = Pattern(id, 400, NodeType::ReLU, NodeType::TD3);
        g.At(id.env).parameters["environment"] = pendulum_key;
        for (const auto& [k, v] : preset->learner) g.At(id.ppo).parameters[k] = v;
        const auto config = Compile(g);
        Check(config.rl && config.rl->td3.learning_starts == 10000 && config.rl->td3.action_noise,
              "the HalfCheetah preset's values compile:" + Issues(config));
        if (config.rl) {
            // Each 400-400 critic is 41,472,000 rows x weights per call at
            // 256 rows: above the fused networks' size limit, so ArrayFire
            // on CUDA by design, whether or not a provider serves CUDA
            const auto forecast = cyxwiz::ForecastRLNetworks(*config.rl, cyxwiz::DeviceType::CUDA, 0);
            Check(forecast.above_limit && !forecast.fused && forecast.reason == "dense_chain_above_ceiling",
                  "RL Zoo's 400-unit TD3 networks are above the size limit on CUDA: " + forecast.why);
        }
    }
    Check(gui::ResolveNodeTypeImportName("TD3") == NodeType::TD3, "a saved graph names the node TD3");
}

// DQN (TOFIX216 DQN V1): a Q Head and the Environment into DQN, one Q value
// per choice, SB3's settings and defaults
void CheckDqn() {
    using namespace cyxwiz::rl_graph;
    const std::string pendulum_key = "test.continuous:InvertedPendulum-v5";
    Ids id{};
    {
        Graph g = DqnPattern(id);  // CartPole: 2 choices
        Check(cyxwiz::HasTrainingGraphStructure(g.nodes), "the toolbar sees a DQN graph as a training graph");
        const auto config = Compile(g);
        Check(config.is_valid && config.rl, "the DQN pattern compiles:" + Issues(config));
        if (!config.rl) return;
        const auto& rl = *config.rl;
        Check(rl.algorithm == cyxwiz::RLAlgorithm::DQN && rl.q_layers.size() == 4 && rl.policy_layers.empty() &&
                  rl.value_layers.empty() && rl.policy_outputs == 2 && rl.learner_node_id == id.ppo &&
                  rl.q_head_node_id == id.vhead && rl.policy_head_node_id == -1,
              "DQN: a Q chain only, one value for each of the 2 choices");
        Check(std::string(cyxwiz::RLAlgorithmName(rl.algorithm)) == "DQN" && !cyxwiz::UsesTwinQ(rl.algorithm) &&
                  cyxwiz::IsOffPolicy(rl.algorithm) && cyxwiz::IsOffPolicy(cyxwiz::RLAlgorithm::TD3) &&
                  !cyxwiz::IsOffPolicy(cyxwiz::RLAlgorithm::PPO) && cyxwiz::RLSeed(rl) == 1,
              "DQN is named, off-policy, without twin Q networks");
        const auto& c = rl.dqn;
        Check(c.total_timesteps == 1000000 && c.buffer_size == 1000000 && c.learning_starts == 100 &&
                  c.batch_size == 32 && c.learning_rate == 1e-4f && c.gamma == 0.99f && c.tau == 1.0f &&
                  c.train_freq == 4 && c.gradient_steps == 1 && c.target_update_interval == 10000 &&
                  c.exploration_fraction == 0.1f && c.exploration_initial_eps == 1.0f &&
                  c.exploration_final_eps == 0.05f && c.max_grad_norm == 10.0f && !c.normalize_observations &&
                  std::isnan(c.target_return),
              "DQN's defaults are Stable-Baselines3's");
        const auto [first, second] = cyxwiz::RLNetworkUnits(rl);
        Check(first == std::vector<int>{64, 64} && second == first, "DQN's networks for the device notes: Q and target");
        Check(!cyxwiz::ForecastRLNetworks(rl, cyxwiz::DeviceType::CPU, 0).fused, "DQN: no fused kernels on the CPU");
        const bool cuda_provider =
            !cyxwiz::NeuralProviderRegistry::Instance().ListServing({cyxwiz::DeviceType::CUDA, 0}).empty();
        Check(cyxwiz::ForecastRLNetworks(rl, cyxwiz::DeviceType::CUDA, 0).fused == cuda_provider,
              "DQN's Q network is expected fused on CUDA exactly when a provider serves CUDA");

        g.At(id.ppo).parameters["exploration_fraction"] = "0.16";
        g.At(id.ppo).parameters["exploration_final_eps"] = "0.04";
        g.At(id.ppo).parameters["target_update_interval"] = "10";
        g.At(id.ppo).parameters["max_grad_norm"] = "5";
        g.At(id.ppo).parameters["tau"] = "0.5";
        g.At(id.ppo).parameters["stop_at_return"] = "true";
        const auto typed = Compile(g);
        Check(typed.rl && typed.rl->dqn.exploration_fraction == 0.16f && typed.rl->dqn.exploration_final_eps == 0.04f &&
                  typed.rl->dqn.target_update_interval == 10 && typed.rl->dqn.max_grad_norm == 5.0f &&
                  typed.rl->dqn.tau == 0.5f && typed.rl->dqn.target_return == 475.0f,
              "the exploration, the target, the clip and the target return 475 are read:" + Issues(typed));
    }
    {
        Graph g = DqnPattern(id);
        g.At(id.env).parameters["environment"] = pendulum_key;
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error,
                                           "DQN chooses among actions, and InvertedPendulum-v5 has continuous actions"),
              "DQN on continuous actions is refused:" + Issues(config));
    }
    {
        Graph g = Pattern(id, 64, NodeType::ReLU, NodeType::SAC);  // CartPole
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "train it with PPO or DQN"),
              "SAC on a choice of actions points to PPO or DQN:" + Issues(config));
    }
    {
        Graph g = DqnPattern(id);
        g.Unlink(id.vhead, id.ppo);
        g.Unlink(id.va2, id.vhead);
        const int policy = g.Add(NodeType::PolicyHead, "Policy Head");
        g.Link(id.va2, policy);
        g.Link(policy, id.ppo, 0, 0);
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "Connect a Q Head to DQN's Q"),
              "a Policy Head into DQN's Q is refused:" + Issues(config));
    }
    {
        Graph g = DqnPattern(id);  // a Q network may start with any allowed layer: no action joins it
        g.Unlink(id.env, id.v1);
        const int norm = g.Add(NodeType::LayerNorm, "Layer Norm");
        g.Link(id.env, norm);
        g.Link(norm, id.v1);
        const auto config = Compile(g);
        Check(config.is_valid, "DQN's Q layers may start with a Layer Norm:" + Issues(config));
    }
    {
        Graph g = DqnPattern(id);
        g.At(id.ppo).parameters["target_update_interval"] = "0";
        g.At(id.ppo).parameters["exploration_final_eps"] = "1.5";
        g.At(id.ppo).parameters["max_grad_norm"] = "0";
        g.At(id.ppo).parameters["buffer_size"] = "10";
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "target every must each be at least 1") &&
                  HasIssue(config, cyxwiz::IssueLevel::Error, "must each be from 0 to 1") &&
                  HasIssue(config, cyxwiz::IssueLevel::Error, "largest gradient norm must each be above 0") &&
                  HasIssue(config, cyxwiz::IssueLevel::Error,
                           "Batch size 32 is larger than the replay buffer (10 steps)"),
              "a target interval of 0, an end above 1, a clip of 0 and a batch past the buffer are refused:" +
                  Issues(config));
    }
    {
        Graph g = DqnPattern(id);
        g.Add(NodeType::PPO, "PPO");
        const auto config = Compile(g);
        Check(!config.is_valid && HasIssue(config, cyxwiz::IssueLevel::Error, "keep one PPO, SAC, TD3 or DQN node"),
              "DQN beside PPO is refused:" + Issues(config));
    }

    // Presentation
    {
        Graph g = DqnPattern(id, 256);
        Check(LearnerFed(g.nodes, g.links, id.vhead) == NodeType::DQN, "the Q Head knows it feeds DQN");
    }
    const auto q = QHeadFacts(256, 2, NodeType::DQN);
    Check(q.size() == 3 &&
              q[0].value == "256 -> 2 (added): one Q value per choice of action, from the observation alone" &&
              q[1].value == "1 Q network and a target copy (built by DQN; it moves at each Target every)",
          "the Q Head under DQN gives one value per choice");
    Check(ExplorationScheduleText(1.0f, 0.04f, 0.16f, 50000) ==
                  "random 100 % of the time at first, down to 4 % after 8,000 steps (16 %)" &&
              ExplorationScheduleText(1.0f, 0.05f, 0.1f, 1000000) ==
                  "random 100 % of the time at first, down to 5 % after 100,000 steps (10 %)" &&
              ExplorationScheduleText(1.0f, 0.025f, 0.1f, 0) ==
                  "random 100 % of the time at first, down to 2.5 % after 10 % of the run" &&
              ExplorationScheduleText(0.1f, 0.1f, 0.5f, 1000) == "random 10 % of the time" &&
              ExplorationScheduleText(1.0f, 0.05f, 0.0f, 1000) == "random 5 % of the time",
          "DQN's exploration reads as its epsilon schedule");
    const auto preset = TunedDqnSettings("CartPole-v1");
    Check(preset && preset->learner.at("total_timesteps") == "50000" && preset->learner.at("learning_rate") == "0.0023" &&
              preset->learner.at("train_freq") == "256" && preset->learner.at("gradient_steps") == "128" &&
              preset->learner.at("exploration_final_eps") == "0.04" && preset->environment.at("copies") == "1" &&
              !TunedDqnSettings("HalfCheetah-v5"),
          "DQN is tuned for CartPole (RL Zoo's)");
    if (preset) {
        Graph g = DqnPattern(id, 256);
        for (const auto& [k, v] : preset->learner) g.At(id.ppo).parameters[k] = v;
        const auto config = Compile(g);
        Check(config.rl && config.rl->dqn.total_timesteps == 50000 && config.rl->dqn.batch_size == 64 &&
                  config.rl->dqn.target_update_interval == 10 && config.rl->dqn.target_return == 475.0f,
              "the CartPole preset's values compile:" + Issues(config));
    }
    Check(gui::ResolveNodeTypeImportName("DQN") == NodeType::DQN, "a saved graph names the node DQN");
}

// A task from the graph (rl_graph_task.h): the task nodes wired into the Environment node become the
// task document its environment takes as a setting; what the Engine can see is wrong is said on the
// node it is about; an environment with a task of its own ignores the task nodes, with a warning.
const char* const kGraphEnvironment = "test.graph:Task";

struct TaskIds {
    int observations, rewards, ends, start, actions;
};

// The pattern on the environment that takes its task from the graph, with a small task wired in
Graph TaskPattern(Ids& id, TaskIds& task) {
    Graph g = Pattern(id);
    g.At(id.env).parameters["environment"] = kGraphEnvironment;
    g.At(id.env).parameters[cyxwiz::rl_graph::kTaskModelParam] = "builtin:hopper.xml";
    g.At(id.env).parameters[cyxwiz::rl_graph::kTaskFieldsParam] = R"({"frame_skip":{"setting":"frame_skip","times":1.0}})";
    g.At(id.env).parameters[cyxwiz::rl_graph::kTaskSettingsParam] =
        R"([{"key":"frame_skip","label":"Frame skip","value":4.0,"integer":true},{"key":"forward","label":"Forward weight","value":2.0}])";
    task.observations = g.Add(NodeType::TaskObservations, "Observations");
    task.rewards = g.Add(NodeType::TaskRewards, "Rewards");
    task.ends = g.Add(NodeType::TaskEnds, "Ends");
    task.start = g.Add(NodeType::TaskStart, "Start");
    task.actions = g.Add(NodeType::TaskActions, "Actions");
    g.At(task.observations).parameters["terms"] =
        R"([{"kind":"joint_positions","name":"joints","params":{}},{"kind":"joint_velocities","name":"speeds","params":{"clip":10.0}}])";
    g.At(task.rewards).parameters["terms"] =
        R"([{"kind":"travel_speed","name":"forward","params":{"body":"torso","weight":{"setting":"forward","times":1.0}}}])";
    g.At(task.ends).parameters["terms"] = R"([{"kind":"tilt_beyond","name":"fell","params":{"body":"torso","angle":1.0}}])";
    g.Link(task.observations, id.env, 0, 0);
    g.Link(task.rewards, id.env, 0, 1);
    g.Link(task.ends, id.env, 0, 2);
    g.Link(task.start, id.env, 0, 3);
    g.Link(task.actions, id.env, 0, 4);
    return g;
}

const cyxwiz::ValidationIssue* IssueWith(const cyxwiz::TrainingConfiguration& config, const std::string& text) {
    for (const auto& i : config.issues)
        if (i.message.find(text) != std::string::npos) return &i;
    return nullptr;
}

void CheckGraphTask() {
    using cyxwiz::IssueLevel;
    namespace rl = cyxwiz::rl;
    {
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        g.At(id.env).parameters["setting.threads"] = "2";
        const auto config = Compile(g);
        Check(config.is_valid && config.rl && config.issues.empty(), "a task wired from five nodes compiles:" + Issues(config));
        if (config.rl) {
            const auto& settings = config.rl->environment_settings;
            rl::TaskDocument document;
            std::string error;
            Check(settings.size() == 2 && settings.count("threads") == 1 && settings.count("task") == 1 &&
                      rl::ReadTaskDocument(settings.at("task"), document, error),
                  "the environment's settings carry the task beside its stored ones: " + error);
            Check(document.model == "builtin:hopper.xml" && document.settings.size() == 2 && document.fields.size() == 1 &&
                      document.groups[0].size() == 2 && document.groups[1].size() == 1 && document.groups[2].size() == 1 &&
                      document.groups[3].empty() && document.groups[4].empty() && document.groups[1][0].name == "forward" &&
                      document.groups[1][0].Find("weight") && *document.groups[1][0].Find("weight") == rl::TaskValue::Setting("forward", 1.0),
                  "the task document has the Environment node's model, numbers and settings and each node's terms");
            // The fake plugin sizes the observation from the task it was handed
            Check(config.rl->observation_size == 6 && config.rl->environment.ObservationSize() == 6,
                  "the networks are sized from the environment as the task makes it: " +
                      std::to_string(config.rl->observation_size));
        }
        // A third observation term: the same graph, a wider observation
        g.At(task.observations).parameters["terms"] =
            R"([{"kind":"joint_positions","name":"a","params":{}},{"kind":"joint_velocities","name":"b","params":{}},{"kind":"sensors","name":"c","params":{}}])";
        const auto wider = Compile(g);
        Check(wider.rl && wider.rl->observation_size == 9, "a term added on a task node changes what is compiled:" + Issues(wider));
    }
    {   // Only what is wired counts; the plugin says what the task lacks
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        g.Unlink(task.observations, id.env);
        const auto config = Compile(g);
        const auto* said = IssueWith(config, "The task observes nothing");
        Check(!config.is_valid && said && said->level == IssueLevel::Error && said->node_id == id.env,
              "a task the plugin refuses is an error on the Environment node, in the plugin's words:" + Issues(config));
        Check(HasIssue(config, IssueLevel::Warning, "Observations is not wired into the Environment that is trained on"),
              "a task node left unwired is warned about:" + Issues(config));
    }
    {   // A second Environment node that nothing trains on: a task node may feed both
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        const int other = g.Add(NodeType::RLEnvironment, "Spare");
        g.At(other).parameters["environment"] = kGraphEnvironment;
        // Linked to the spare first: the trained Environment is still found among the ones it feeds
        g.Unlink(task.rewards, id.env);
        g.Link(task.rewards, other, 0, 1);
        g.Link(task.rewards, id.env, 0, 1);
        const auto config = Compile(g);
        Check(config.rl && !HasIssue(config, IssueLevel::Warning, "Rewards is not wired into the Environment that is trained on"),
              "a task node that feeds two Environment nodes is not called unwired:" + Issues(config));
        const auto fed = cyxwiz::rl_graph::TaskEnvironments(g.nodes, g.links, g.At(task.rewards));
        Check(fed.size() == 2 && fed[0]->id == other && fed[1]->id == id.env, "both Environment nodes it feeds are found");
        if (config.rl) {
            cyxwiz::CompiledNodeInputs inputs;
            inputs.state = cyxwiz::LiveCompileState::Compiled;
            inputs.config = &config;
            Check(cyxwiz::BuildCompiledNodeCard(g.nodes, g.links, task.rewards, inputs).role ==
                      "Part of the task of the environment PPO trains in",
                  "and its compiled card says it is part of the trained task");
        }
    }
    {   // The plugin of the picked environment is not loaded: nothing is said about a task of its own
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        g.At(id.env).parameters["environment"] = "gone.plugin:Task";
        const auto config = Compile(g);
        Check(!config.is_valid && !IssueWith(config, "has a task of its own"),
              "an environment that is not loaded is not said to have its own task:" + Issues(config));
    }
    {   // An environment with a task of its own: the wired task nodes are not used, and that is said
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        g.At(id.env).parameters["environment"] = "cyxwiz.builtin:CartPole-v1";
        const auto config = Compile(g);
        Check(HasIssue(config, IssueLevel::Warning, "has a task of its own"),
              "task nodes wired into an environment with its own task are warned about:" + Issues(config));
    }
    {   // A setting without its prefix is not read: said, with the name that is
        Ids id;
        Graph g = Pattern(id);
        g.At(id.env).parameters["environment"] = "test.continuous:InvertedPendulum-v5";
        Check(!IssueWith(Compile(g), "is not used"), "a graph without stray settings has no such warning");
        g.At(id.env).parameters["grounds"] = "rough";
        const auto config = Compile(g);
        Check(HasIssue(config, IssueLevel::Warning, "\"grounds\" is not used: Grounds is read from \"setting.grounds\""),
              "a setting under the wrong name is warned about:" + Issues(config));
    }
    {   // What the Engine can see is wrong, on the node it is about
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        g.At(task.rewards).parameters["terms"] = "[{\"kind\":";
        auto config = Compile(g);
        const auto* damaged = IssueWith(config, "cannot be read");
        Check(!config.is_valid && damaged && damaged->node_id == task.rewards, "damaged terms are an error on their node:" + Issues(config));

        g = TaskPattern(id, task);
        g.At(task.rewards).parameters["terms"] =
            R"([{"kind":"alive","name":"same","params":{}},{"kind":"control_cost","name":"same","params":{}}])";
        config = Compile(g);
        const auto* twice = IssueWith(config, "another term of the group has this name");
        Check(!config.is_valid && twice && twice->node_id == task.rewards, "two terms of one name:" + Issues(config));

        g = TaskPattern(id, task);
        g.At(task.ends).parameters["terms"] = R"([{"kind":"tilt_beyond","name":"fell","params":{"angle":{"setting":"gone","times":1.0}}}])";
        config = Compile(g);
        const auto* setting = IssueWith(config, "takes the task setting 'gone', which is not there");
        Check(!config.is_valid && setting && setting->node_id == task.ends, "a term that names a setting that is gone:" + Issues(config));

        g = TaskPattern(id, task);
        g.At(id.env).parameters.erase(cyxwiz::rl_graph::kTaskModelParam);
        config = Compile(g);
        const auto* model = IssueWith(config, "Pick the model the task is about.");
        Check(!config.is_valid && model && model->node_id == id.env, "no model picked is the Environment node's:" + Issues(config));

        g = TaskPattern(id, task);
        g.At(id.env).parameters[cyxwiz::rl_graph::kTaskSettingsParam] = "{";
        config = Compile(g);
        Check(!config.is_valid && IssueWith(config, "cannot be read") && IssueWith(config, "cannot be read")->node_id == id.env,
              "damaged task settings are the Environment node's:" + Issues(config));

        // A node of another kind on a task pin (a graph file edited by hand: the canvas refuses the link)
        g = TaskPattern(id, task);
        g.Unlink(task.observations, id.env);
        g.Unlink(task.rewards, id.env);
        g.Link(task.rewards, id.env, 0, 0);
        config = Compile(g);
        const auto* wrong = IssueWith(config, "Environment's Observations takes an Observations node, not Rewards.");
        Check(!config.is_valid && wrong && wrong->node_id == task.rewards, "a Rewards node on the Observations pin:" + Issues(config));

        g = TaskPattern(id, task);
        const int second = g.Add(NodeType::TaskRewards, "Rewards 2");
        g.Link(second, id.env, 0, 1);
        config = Compile(g);
        const auto* two = IssueWith(config, "Two nodes feed Environment's Rewards: keep one.");
        Check(!config.is_valid && two && two->node_id == second, "two nodes on one task pin:" + Issues(config));
    }
    {   // An environment with a task of its own
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        g.At(id.env).parameters["environment"] = "cyxwiz.builtin:CartPole-v1";
        const auto config = Compile(g);
        Check(config.is_valid && config.rl && config.rl->environment_settings.empty() &&
                  HasIssue(config, IssueLevel::Warning, "has a task of its own: the task nodes wired into it are not used"),
              "task nodes on an environment with its own task: a warning, and no task handed over:" + Issues(config));
        Ids plain;
        const auto untouched = Compile(Pattern(plain));
        Check(untouched.is_valid && untouched.issues.empty(), "a graph without task nodes compiles as before:" + Issues(untouched));
    }
    {   // The links the canvas allows
        Ids id;
        TaskIds task;
        Graph g = TaskPattern(id, task);
        const auto& env = g.At(id.env);
        const auto problem = [&](int from, int to, size_t input) {
            return cyxwiz::rl_graph::TaskLinkProblem(g.At(from), g.At(from).outputs.at(0), g.At(to), input);
        };
        Check(env.inputs.size() == 5 && env.inputs[1].name == "Rewards" && env.inputs[1].type == gui::PinType::Task &&
                  env.outputs.size() == 2 && g.At(task.rewards).outputs.size() == 1 &&
                  g.At(task.rewards).outputs[0].type == gui::PinType::Task && g.At(task.rewards).inputs.empty(),
              "the Environment node has five task pins before its two outputs; a task node has one Terms pin");
        Check(problem(task.rewards, id.env, 1).empty() && problem(task.actions, id.env, 4).empty(),
              "a task node goes to the pin of its kind");
        Check(problem(task.rewards, id.env, 0) == "Environment's Observations takes an Observations node." &&
                  problem(id.p1, id.env, 2) == "Environment's Ends takes an Ends node.",
              "a pin takes its own kind only: " + problem(task.rewards, id.env, 0));
        Check(problem(task.start, id.p1, 0) == "Start goes to an Environment node's Start pin.",
              "terms go nowhere else (a layer's Tensor input): " + problem(task.start, id.p1, 0));
        Check(problem(id.p1, id.pa1, 0).empty(), "links that are not about tasks are not this rule's");
        Check(cyxwiz::rl_graph::HasTaskNodes(g.links, env) &&
                  cyxwiz::rl_graph::TaskEnvironments(g.nodes, g.links, g.At(task.ends)) == std::vector<const gui::MLNode*>{&env} &&
                  cyxwiz::rl_graph::FeedsEnvironment(g.links, g.At(task.ends), id.env) &&
                  !cyxwiz::rl_graph::FeedsEnvironment(g.links, g.At(task.ends), id.p1),
              "the Environment a task node feeds is found");
        cyxwiz::rl_graph::GraphTask read;
        cyxwiz::rl_graph::GraphTaskProblem none;
        Check(cyxwiz::rl_graph::ReadGraphTask(g.nodes, g.links, env, read, none) && read.node_ids[1] == task.rewards &&
                  cyxwiz::rl_graph::GraphTaskNode(read, env, 1) == task.rewards && cyxwiz::rl_graph::GraphTaskNode(read, env, -1) == id.env,
              "the task read from the graph remembers which node gave each group");
    }
    {
        // A task document put into a graph (a task file opened as nodes): the Environment node alone
        // gets a node for each group that has terms, wired in; read back it is the same task
        Ids id;
        TaskIds task;
        Graph full = TaskPattern(id, task);
        cyxwiz::rl_graph::GraphTask wanted;
        cyxwiz::rl_graph::GraphTaskProblem none;
        Check(cyxwiz::rl_graph::ReadGraphTask(full.nodes, full.links, full.At(id.env), wanted, none), "the pattern's task reads");
        wanted.document.about = {{"name", "Hop"}};
        Ids bare_id;
        Graph bare = Pattern(bare_id);
        bare.At(bare_id.env).parameters["environment"] = kGraphEnvironment;
        const size_t nodes_before = bare.nodes.size();
        const size_t links_before = bare.links.size();
        cyxwiz::rl_graph::GraphTaskEdit edit;
        Check(cyxwiz::rl_graph::WriteGraphTask(bare.nodes, bare.links, bare_id.env, wanted.document, edit),
              "a task is written into a graph that has the Environment node only");
        Check(bare.nodes.size() == nodes_before + 3 && bare.links.size() == links_before + 3 && edit.added[0] >= 0 &&
                  edit.added[1] >= 0 && edit.added[2] >= 0 && edit.added[3] == -1 && edit.added[4] == -1,
              "each group with terms gets a node, wired in; a group without terms gets none");
        std::set<int> ids, pins, link_ids;
        size_t pin_count = 0;
        for (const auto& node : bare.nodes) {
            ids.insert(node.id);
            for (const auto& pin : node.inputs) pins.insert(pin.id);
            for (const auto& pin : node.outputs) pins.insert(pin.id);
            pin_count += node.inputs.size() + node.outputs.size();
        }
        for (const auto& link : bare.links) link_ids.insert(link.id);
        Check(ids.size() == bare.nodes.size() && pins.size() == pin_count && link_ids.size() == bare.links.size(),
              "the new nodes, their pins and their links have ids of their own");
        cyxwiz::rl_graph::GraphTask back;
        Check(cyxwiz::rl_graph::ReadGraphTask(bare.nodes, bare.links, bare.At(bare_id.env), back, none) &&
                  rl::WriteTaskDocument(back.document) == rl::WriteTaskDocument(wanted.document) &&
                  back.node_ids[1] == edit.added[1],
              "read back from the graph it is the same task: " + none.message);
        const auto compiled = Compile(bare);
        Check(compiled.is_valid, "and the graph compiles with it:" + Issues(compiled));
        {
            // The compiled card of a task node says it is part of the task, not left out of the run
            cyxwiz::CompiledNodeInputs inputs;
            inputs.state = cyxwiz::LiveCompileState::Compiled;
            inputs.config = &compiled;
            const auto card = cyxwiz::BuildCompiledNodeCard(bare.nodes, bare.links, edit.added[1], inputs);
            Check(card.role == "Part of the task of the environment PPO trains in", "a task node's compiled card: " + card.role);
            const auto layer = cyxwiz::BuildCompiledNodeCard(bare.nodes, bare.links, bare_id.p1, inputs);
            Check(layer.role.rfind("Layer 1 of ", 0) == 0, "a layer's compiled card is as before: " + layer.role);
        }
        // Written again over the nodes that are there: no new node; a group the document leaves
        // empty keeps its node, with no terms
        rl::TaskDocument fewer = wanted.document;
        fewer.groups[2].clear();
        fewer.groups[1][0].name = "ahead";
        const size_t nodes_after = bare.nodes.size();
        Check(cyxwiz::rl_graph::WriteGraphTask(bare.nodes, bare.links, bare_id.env, fewer, edit) &&
                  bare.nodes.size() == nodes_after && edit.added[1] == -1 &&
                  cyxwiz::rl_graph::ReadGraphTask(bare.nodes, bare.links, bare.At(bare_id.env), back, none) &&
                  back.document.groups[1][0].name == "ahead" && back.document.groups[2].empty() && back.node_ids[2] >= 0,
              "a second task goes onto the nodes that are there");
        // The dashboard finds a reward by its name, on the Rewards node that is part of a task
        int place = -1;
        rl::TaskTerm found;
        const int rewards = back.node_ids[1];
        gui::MLNode aside = bare.At(rewards);  // a copy of the node, wired to nothing
        aside.id = 100000;
        bare.nodes.insert(bare.nodes.begin(), aside);
        Check(cyxwiz::rl_graph::FindGraphTerm(bare.nodes, bare.links, 1, "ahead", place, found) == rewards && place == 0 &&
                  found.name == "ahead" &&
                  cyxwiz::rl_graph::FindGraphTerm(bare.nodes, bare.links, 1, "nowhere", place, found) == -1 &&
                  cyxwiz::rl_graph::FindGraphTerm(bare.nodes, bare.links, 0, "ahead", place, found) == -1,
              "a reward is found by its name on the node that feeds the environment");
        bare.nodes.erase(bare.nodes.begin());
        Check(!cyxwiz::rl_graph::WriteGraphTask(bare.nodes, bare.links, bare_id.p1, fewer, edit),
              "a node that is no Environment takes no task");
    }
    for (const char* name : {"TaskObservations", "TaskRewards", "TaskEnds", "TaskStart", "TaskActions"})
        Check(gui::ResolveNodeTypeImportName(name).has_value(), std::string("a saved graph names the node ") + name);
}

// A page's row, as one text: "name: text | name: text"
std::string RowText(const cyxwiz::rl_rules::Page& page, const std::string& label) {
    std::string all;
    for (const auto& row : page.rows)
        if (row.label == label)
            for (const auto& line : row.lines) all += (all.empty() ? "" : " | ") + line.name + ": " + line.text;
    return all;
}

void CheckRulesPage() {
    using namespace cyxwiz::rl_rules;
    using cyxwiz::RLAlgorithm;
    using cyxwiz::plugin::PluginEnvironmentRules;
    using cyxwiz::plugin::PluginRuleKind;
    const std::string dot = " \xC2\xB7 ";
    const auto row = [](const Page& page, const char* label, const std::string& wanted) {
        const std::string got = RowText(page, label);
        Check(got == wanted, std::string(label) + ": wanted '" + wanted + "', got '" + got + "'");
    };

    // A plugin that gives its rules
    Inputs in;
    in.key = "sim:Arm";
    in.info = Cheetah();
    in.info.id = "Arm";
    in.info.description = "An arm.";
    in.info.actions = {{.low = -1.0f, .high = 1.0f}, {.low = -1.0f, .high = 1.0f}, {.low = -2.0f, .high = 2.0f},
                       {.low = -3.0f, .high = 2.0f}, {},                          {.low = 0.0f}};
    in.rules = PluginEnvironmentRules{"Rigid bodies 2.0",
                                      "arm.xml",
                                      {{PluginRuleKind::Start, "At rest", "Hanging down", "", 1},
                                       {PluginRuleKind::Observation, "Joints", "Each joint's angle", "rad", 16},
                                       {PluginRuleKind::Observation, "Height", "", "1", 1},
                                       {PluginRuleKind::Action, "Lift", "The shoulder", "N m", 2},
                                       {PluginRuleKind::Action, "Turn", "", "", 2},
                                       {PluginRuleKind::Action, "Slide", "", "m/s", 1},
                                       {PluginRuleKind::Action, "Grip", "", "", 1},
                                       {PluginRuleKind::Reward, "Reach", "Nearer is better", "", 1},
                                       {PluginRuleKind::Ending, "Fallen", "Below 0.2 m", "", 1}}};
    in.learner = RLAlgorithm::PPO;
    Page page = BuildPage(in);
    Check(page.title == "Arm" && page.subtitle == "Rigid bodies 2.0" + dot + "0.05 s per action" && page.empty.empty() &&
              page.problem.empty() && page.description.empty(),
          "the title and what simulates it: " + page.subtitle);
    Check(page.flow[0].value == "17 observations" && page.flow[1].value == "6 actions" &&
              page.flow[2].value == "Reward + state",
          "what goes round");
    Check(page.rows.size() == 5, "a row for each kind, and none for disturbances it does not have");
    row(page, "Start", "At rest: Hanging down");
    row(page, "Observations", "Joints (16 values, rad): Each joint's angle | Height: ");
    row(page, "Action", "Lift (2 values, N m): -1 to 1" + dot + "The shoulder | Turn (2 values): each value has its own bounds | "
                        "Slide (m/s): without bounds | Grip: 0 or more");
    row(page, "Reward", "Reach: Nearer is better");
    row(page, "Episode end", "Fallen: Below 0.2 m | Step limit: Cut after 1000 actions");
    Check(page.source.size() == 2 && page.source[0].value == "sim:Arm" && page.source[1].value == "arm.xml", "its source");
    in.rules->rules.push_back({PluginRuleKind::During, "Pushes", "Every 2 to 6 s"});
    page = BuildPage(in);
    Check(page.rows.size() == 6 && page.rows[3].label == "During the episode", "what disturbs an episode has its own row");
    row(page, "During the episode", "Pushes: Every 2 to 6 s");
    const std::string of_graph = page.from;
    in.from = From::Run;
    Check(BuildPage(in).from != of_graph, "a run's rules are told from the graph's");

    // Without rules: the description's own facts, and nothing made up
    in = {};
    in.key = "old:Line";
    in.info = Pendulum();
    in.info.description = "A pole on a cart.";
    in.info.reward_terms = {{"alive", "+1"}, {"effort", ""}};
    in.info.endings = {"fell"};
    page = BuildPage(in);
    Check(page.subtitle == "Physics: not described by the plugin" + dot + "0.04 s per action" &&
              page.description == "A pole on a cart.",
          "an older plugin's own words are shown: " + page.subtitle);
    row(page, "Start", ": Not described by the plugin");
    row(page, "Observations", "State (4 values): ");
    row(page, "Action", "1 value: -3 to 3" + dot + "Not described by the plugin");
    row(page, "Reward", "alive: +1 | effort: ");
    row(page, "Episode end", "fell:  | Step limit: Cut after 1000 actions");
    Check(page.source[1].value == kNotDescribed, "nor is a source made up");
    in.info.step_seconds = 2.0 / 60.0;
    Check(BuildPage(in).subtitle == "Physics: not described by the plugin" + dot + "0.0333 s per action", "a short step time");
    in.info.reward_terms.clear();
    in.info.endings.clear();
    in.info.max_episode_steps = 0;
    in.info.step_seconds = 0.0;
    in.rules_problem = "The plugin old failed.";
    page = BuildPage(in);
    Check(page.problem == in.rules_problem && page.subtitle == "Physics: not described by the plugin",
          "why the rules are not here is shown, and no step time is made up");
    row(page, "Reward", ": Not described by the plugin");
    row(page, "Episode end", "Before the step limit: Not described by the plugin | Step limit: None");

    // The description's names, units and ranges, where it gives them
    in.info.observation = {{"Angle", 1, "rad"}, {"Speeds", 2, "rad/s"}, {.name = "Load", .unit = "kg", .policy_sees = false}};
    in.info.actions = {{.name = "Voltage", .unit = "V", .low = -12.0f, .high = 12.0f},
                       {.name = "Gear", .choices = 2, .choice_names = {"low", "high"}},
                       {.choices = 9}};
    page = BuildPage(in);
    row(page, "Observations", "Angle (rad):  | Speeds (2 values, rad/s):  | "
                              "Load (kg): only a value network sees it, while it trains");
    row(page, "Action", "Voltage (V): -12 to 12 | Gear: one of low, high | Action 3: one of 9 choices");
    Check(page.flow[0].value == "3 observations", "the policy gets what it sees: " + page.flow[0].value);
    in.rules = PluginEnvironmentRules{"", "", {{PluginRuleKind::Observation, "Motor", "Angle and speeds", "", 3},
                                               {PluginRuleKind::Observation, "Load", "Its weight", "kg", 1}}};
    row(BuildPage(in), "Observations", "Motor (3 values): Angle and speeds | Load (kg): Its weight" + dot +
                                           "only a value network sees it, while it trains");

    // Rules that leave a kind out fall back for that kind alone
    in.rules = PluginEnvironmentRules{"", "", {{PluginRuleKind::Reward, "Alive", "+1 a step", "", 1}}};
    in.rules_problem.clear();
    page = BuildPage(in);
    row(page, "Reward", "Alive: +1 a step");
    row(page, "Start", ": Not described by the plugin");

    // A choice of actions
    in = {};
    in.info = CartPole();
    in.rules = PluginEnvironmentRules{"", "", {{PluginRuleKind::Action, "Push", "Left or right", "", 1}}};
    page = BuildPage(in);
    Check(page.flow[1].value == "1 of 2 choices", "a choice is no number of actions");
    row(page, "Action", "Push: one of 2 choices" + dot + "Left or right");

    // The task's Python terms are the Engine's
    const auto python = [](int group, const char* name, int size, double weight) {
        cyxwiz::rl::EngineTerm term;
        term.kind.group = group;
        term.kind.label = "Upright";
        term.kind.size = size;
        term.name = name;
        term.weight = weight;
        return term;
    };
    in.info = Pendulum();
    in.rules.reset();
    in.engine_terms = {python(0, "lean", 2, 1.0), python(1, "up", 1, 0.5), python(2, "down", 1, 1.0)};
    page = BuildPage(in);
    Check(page.flow[0].value == "6 observations", "the policy sees the Python observations too: " + page.flow[0].value);
    row(page, "Observations", "State (4 values):  | lean: Upright, a Python term the Engine runs" + dot +
                                  "2 values");
    row(page, "Reward", ": Not described by the plugin | up: Upright, a Python term the Engine runs" + dot + "weight 0.5");
    in.info.task_setting = "task";
    page = BuildPage(in);
    row(page, "Reward", "up: Upright, a Python term the Engine runs" + dot + "weight 0.5");
    row(page, "Episode end", "down: Upright, a Python term the Engine runs | Step limit: Cut after 1000 actions");

    // Each learner: its own words, and an end told from a cut
    std::set<std::string> texts;
    for (const auto learner : {RLAlgorithm::PPO, RLAlgorithm::SAC, RLAlgorithm::TD3, RLAlgorithm::DQN}) {
        in.learner = learner;
        const std::string learns = BuildPage(in).learns;
        const std::string name = cyxwiz::RLAlgorithmName(learner);
        texts.insert(learns);
        Check(learns.find(name) != std::string::npos, name + " is named: " + learns);
        Check(learns.find("A terminal state ends the return.") != std::string::npos &&
                  learns.find("could have gone on") != std::string::npos,
              name + " tells an end from a cut: " + learns);
        Check((learns.find("replay buffer") != std::string::npos) == (learner != RLAlgorithm::PPO),
              name + " learns from a replay buffer, except PPO");
        Check((learns.find("Two Q networks") != std::string::npos) ==
                  (learner == RLAlgorithm::SAC || learner == RLAlgorithm::TD3),
              name + "'s Q networks");
    }
    Check(texts.size() == 4, "each learner has its own words");
    in.learner.reset();
    Check(BuildPage(in).learns.find("No learner") == 0, "without a learner the page says what to wire");

    Check(!NoEnvironment().empty.empty() && NoEnvironment().rows.empty(), "no environment: one line");
    page = Unavailable("sim:Gone", "Its plugin is not loaded.");
    Check(page.title == "sim:Gone" && page.problem == "Its plugin is not loaded." && page.rows.empty() && page.empty.empty(),
          "an environment that is not here: its key and the reason, no rules");
}

// The Check task card: each state's words, its button and its rows
void CheckTaskCard() {
    using namespace cyxwiz::rl_check;
    using namespace cyxwiz::rl;
    Facts facts;
    facts.shown = {"sim:Hop", {{"speed", "1"}}, 3, 1};
    Card card = BuildCard(facts);
    Check(card.headline == "Check task" && card.button == "Check task" && card.action == Action::Check &&
              card.disabled_reason.empty() && card.rows.empty() && card.progress < 0.0f,
          "before a check: what it does, and the button");

    facts.checked = facts.shown;
    facts.checked_name = "Hop";
    facts.running = true;
    facts.steps = 550;
    card = BuildCard(facts);
    Check(card.text == "Step 550 of at most 1100" && card.progress == 0.5f && card.action == Action::Cancel,
          "running: how far, and Cancel: " + card.text);
    facts.stopping = true;
    card = BuildCard(facts);
    Check(card.headline == "Stopping..." && !card.disabled_reason.empty(), "asked to stop: it waits for the simulator");
    facts.stopping = false;
    facts.shown.key = "sim:Other";
    Check(BuildCard(facts).headline == "Checking Hop...", "another task on the tab: the one being checked is named");
    facts.running = false;
    Check(BuildCard(facts).headline == "Check task", "and its result is not shown for this one");
    facts.shown.key = "sim:Hop";
    Check(BuildCard(facts).headline == "Check cancelled", "a check that never began");

    TaskCheckResult result;
    for (const auto id : {TaskCheckId::Starts, TaskCheckId::Steps, TaskCheckId::Finite, TaskCheckId::SameSeed,
                          TaskCheckId::Actions, TaskCheckId::Ends})
        result.findings.push_back({id, "check " + std::to_string(static_cast<int>(id)), TaskCheckOutcome::Passed, "Fine."});
    result.findings.push_back({TaskCheckId::RewardTerms, "Reward terms", TaskCheckOutcome::NotNeeded, "None."});
    result.steps = 100;
    result.first_end_text = "Copy 0 ended first, at step 35: Leaning.";
    facts.result = result;
    card = BuildCard(facts);
    Check(card.tone == Tone::Good && card.headline == "Task checked" && !card.open && card.rows.size() == 7 &&
              card.text == "No problems in 100 steps. Copy 0 ended first, at step 35: Leaning." && card.button == "Check again",
          "passed: closed, with how the first episode ended: " + card.text);

    auto partly = result;
    partly.findings[5] = {TaskCheckId::Ends, "Episode ends", TaskCheckOutcome::NotChecked, "No episode ended."};
    facts.result = partly;
    card = BuildCard(facts);
    Check(card.tone == Tone::Caution && card.open && card.rows[0].checked == "Episode ends" && card.text == "No episode ended.",
          "partly: what was not checked comes first");

    auto failed = partly;
    failed.findings[3] = {TaskCheckId::SameSeed, "Same seed, same run", TaskCheckOutcome::Failed, "They differ."};
    facts.result = failed;
    card = BuildCard(facts);
    Check(card.tone == Tone::Bad && card.open && card.headline == "Problem found: Same seed, same run" &&
              card.text == "They differ. You can still train, but results will not repeat." &&
              card.rows[0].tone == Tone::Bad && card.rows[1].checked == "Episode ends",
          "a problem first, then what was not checked: " + card.text);
    failed.findings[1] = {TaskCheckId::Steps, "Steps", TaskCheckOutcome::Failed, "Step 3 failed."};
    facts.result = failed;
    card = BuildCard(facts);
    Check(card.headline == "2 problems found" && card.text == "Steps: Step 3 failed. You can still train.",
          "two problems: how many, and the first: " + card.text);

    // A check cut short that had found a problem still tells it
    failed.stopped = TaskCheckStop::Cancelled;
    facts.result = failed;
    Check(BuildCard(facts).tone == Tone::Bad, "cancelled after a problem: the problem");
    partly.stopped = TaskCheckStop::Cancelled;
    partly.steps = 12;
    facts.result = partly;
    card = BuildCard(facts);
    Check(card.headline == "Check cancelled" && card.text == "Stopped after 12 steps." && card.rows.empty(), "cancelled");

    facts.result = result;
    facts.shown.settings["speed"] = "2";
    card = BuildCard(facts);
    Check(card.headline == "The settings changed since this check" && card.rows.empty() && card.button == "Check again",
          "an old result is not shown as this task's");
    facts.shown = facts.checked;
    facts.shown.engine_terms = 9;
    Check(BuildCard(facts).headline.find("Python terms changed") != std::string::npos, "nor after a term's code changed");
    facts.training = true;
    card = BuildCard(facts);
    Check(!card.disabled_reason.empty() && card.text == "Available when training ends.", "not beside a training run");
}

// Which Environment node the page is about
void CheckEnvironmentToShow() {
    using cyxwiz::rl_graph::EnvironmentToShow;
    Check(EnvironmentToShow({}, {}).node == nullptr, "an empty graph has none");
    Ids id{};
    Graph g = Pattern(id);
    auto shown = EnvironmentToShow(g.nodes, g.links);
    Check(shown.node && shown.node->id == id.env && shown.learner == NodeType::PPO, "the one PPO trains on");
    const int spare = g.Add(NodeType::RLEnvironment, "Spare");
    shown = EnvironmentToShow(g.nodes, g.links);
    Check(shown.node && shown.node->id == id.env, "a spare Environment is not picked over it");
    shown = EnvironmentToShow(g.nodes, g.links, spare);
    Check(shown.node && shown.node->id == spare && shown.learner == NodeType::Unknown,
          "the one asked for is shown, without a learner");
    shown = EnvironmentToShow(g.nodes, g.links, id.ppo);
    Check(shown.node && shown.node->id == id.env, "a node that is no Environment is not taken for one");
    Graph sac = Pattern(id, 64, NodeType::ReLU, NodeType::SAC);
    Check(EnvironmentToShow(sac.nodes, sac.links, id.env).learner == NodeType::SAC, "SAC's");
    Graph alone;
    const int only = alone.Add(NodeType::RLEnvironment, "Environment");
    shown = EnvironmentToShow(alone.nodes, alone.links);
    Check(shown.node && shown.node->id == only && shown.learner == NodeType::Unknown, "one without a learner is still shown");
}

}  // namespace

// The learner's Checkpoints settings (rl/run_keeping.h): what a run keeps of
// itself as each learner compiles it, what is refused, and what the node says
// it takes on disk
void CheckRunKeeping() {
    using namespace cyxwiz::rl_graph;
    namespace keeping = cyxwiz::rl_keeping;
    const std::string cheetah = "test.continuous:HalfCheetah-v5";
    const auto graph = [&](NodeType learner, Ids& id, int units = 64) {
        Graph g = learner == NodeType::DQN ? rl_graph_test::DqnPattern(id, units)
                                           : Pattern(id, units, NodeType::ReLU, learner);
        if (learner == NodeType::SAC || learner == NodeType::TD3) g.At(id.env).parameters["environment"] = cheetah;
        return g;
    };
    const auto kept = [](const cyxwiz::TrainingConfiguration& config, double seconds, int keep, int starts) {
        return config.is_valid && config.rl && config.rl->keeping.save_every_seconds == seconds &&
               config.rl->keeping.keep == keep && config.rl->keeping.compare_starts == starts;
    };
    for (const NodeType learner : {NodeType::PPO, NodeType::SAC, NodeType::TD3, NodeType::DQN}) {
        Ids id{};
        Graph g = graph(learner, id);
        auto& node = g.At(id.ppo).parameters;
        const std::string name = g.At(id.ppo).name;
        Check(node.count(keeping::kSaveEveryMinutes) && node.at(keeping::kSaveEveryMinutes) == "5" &&
                  node.at(keeping::kKeep) == "2" && node.at(keeping::kCompare) == "true" &&
                  node.at(keeping::kCompareStarts) == "100",
              name + ": a new node starts with a checkpoint every 5 minutes, two kept, best against last on 100 starts");
        auto config = Compile(g);
        Check(kept(config, 300.0, 2, 100), name + ": which a run takes as 300 seconds, 2 and 100:" + Issues(config));
        // A graph saved before the settings were there
        for (const char* key : {keeping::kSaveEveryMinutes, keeping::kKeep, keeping::kCompare, keeping::kCompareStarts})
            node.erase(key);
        config = Compile(g);
        Check(kept(config, 300.0, 2, 100), name + ": a graph without the settings keeps the same:" + Issues(config));
        node[keeping::kSaveEveryMinutes] = "0";
        node[keeping::kKeep] = "0";
        node[keeping::kCompare] = "false";
        node[keeping::kCompareStarts] = "9";  // not read while best and last are not compared
        config = Compile(g);
        Check(kept(config, 0.0, 0, 0),
              name + ": 0 minutes, none kept and no comparison, whatever its starts say:" + Issues(config));
        node[keeping::kSaveEveryMinutes] = "1440";
        node[keeping::kKeep] = "100";
        node[keeping::kCompare] = "true";
        node[keeping::kCompareStarts] = "1000";
        config = Compile(g);
        Check(kept(config, 86400.0, 100, 1000), name + ": the largest of each:" + Issues(config));
        node[keeping::kSaveEveryMinutes] = "12";
        node[keeping::kKeep] = "7";
        node[keeping::kCompareStarts] = "10";
        config = Compile(g);
        Check(kept(config, 720.0, 7, 10), name + ": 12 minutes are 720 seconds; 7 kept; 10 starts:" + Issues(config));
        const auto refused = [&](const char* key, const char* value, const std::string& words) {
            const std::string before = node[key];
            node[key] = value;
            const auto bad = Compile(g);
            Check(!bad.is_valid && !bad.rl && HasIssue(bad, cyxwiz::IssueLevel::Error, words),
                  name + ": " + key + " = " + value + " is refused:" + Issues(bad));
            node[key] = before;
        };
        refused(keeping::kSaveEveryMinutes, "-1", "Save every must be from 0 to 1440 minutes");
        refused(keeping::kSaveEveryMinutes, "1441", "Save every must be from 0 to 1440 minutes");
        refused(keeping::kSaveEveryMinutes, "soon", "'save_every_minutes' is not a number: soon");
        refused(keeping::kKeep, "-1", "Keep resume checkpoints must be from 0 to 100");
        refused(keeping::kKeep, "101", "Keep resume checkpoints must be from 0 to 100");
        refused(keeping::kKeep, "two", "'keep_resume_checkpoints' is not a number: two");
        refused(keeping::kCompareStarts, "9", "Best and last are compared on 10 to 1000 starts");
        refused(keeping::kCompareStarts, "1001", "Best and last are compared on 10 to 1000 starts");
        refused(keeping::kCompareStarts, "many", "'compare_starts' is not a number: many");
        config = Compile(g);
        Check(kept(config, 720.0, 7, 10), name + ": and compiles again with each put back:" + Issues(config));
    }

    // ---- What that takes on disk
    // The numbers of the networks each learner builds (the run's test compares them with built ones)
    const auto numbers = [&](NodeType learner, int units, const char* environment = nullptr) {
        Ids id{};
        Graph g = graph(learner, id, units);
        if (environment) g.At(id.env).parameters["environment"] = environment;
        const auto config = Compile(g);
        return config.rl ? LearnerNetworkNumbers(*config.rl) : NetworkNumbers{};
    };
    const auto are = [](const NetworkNumbers& n, uint64_t saved, uint64_t trained) {
        return n.saved == saved && n.trained == trained;
    };
    // PPO on CartPole's choice of 2: 4 -> 64 -> 64 -> 2 and 4 -> 64 -> 64 -> 1
    Check(are(numbers(NodeType::PPO, 64), 4610 + 4545, 4610 + 4545), "PPO's policy and value networks, no deviation on a choice");
    // ... and with one continuous action: 4 -> 64 -> 64 -> 1 twice and its log standard deviation
    Check(are(numbers(NodeType::PPO, 64, "test.continuous:InvertedPendulum-v5"), 4545 + 1 + 4545, 4545 + 1 + 4545),
          "PPO's deviation is one number for each action");
    // SAC on HalfCheetah: 17 -> 256 -> 256 -> 12, two of 23 -> 256 -> 256 -> 1 with their targets, the entropy weight
    Check(are(numbers(NodeType::SAC, 256), 73484 + 4 * 72193 + 1, 73484 + 2 * 72193 + 1),
          "SAC's policy, twin Q networks, their targets and its entropy weight");
    // TD3: 17 -> 256 -> 256 -> 6 and the twin Q networks, each with a target
    Check(are(numbers(NodeType::TD3, 256), 2 * (71942 + 2 * 72193), 71942 + 2 * 72193),
          "TD3's policy and twin Q networks, each with its target");
    // DQN on CartPole: 4 -> 64 -> 64 -> 2 and its target
    Check(are(numbers(NodeType::DQN, 64), 2 * 4610, 4610), "DQN's Q network and its target");
    // A Layer Norm holds a scale and a shift for each value it takes: 128 more after the policy's first 64
    {
        Ids id{};
        Graph g = graph(NodeType::PPO, id);
        const int norm = g.Add(NodeType::LayerNorm, "Policy Norm");
        g.Unlink(id.p1, id.pa1);
        g.Link(id.p1, norm);
        g.Link(norm, id.pa1);
        const auto config = Compile(g);
        Check(config.rl && are(LearnerNetworkNumbers(*config.rl), 4610 + 128 + 4545, 4610 + 128 + 4545),
              "a Layer Norm's scale and shift are counted:" + Issues(config));
    }

    const auto disk = [&](NodeType learner, int units, const std::map<std::string, std::string>& settings) {
        Ids id{};
        Graph g = graph(learner, id, units);
        for (const auto& [key, value] : settings) g.At(id.ppo).parameters[key] = value;
        const auto config = Compile(g);
        return config.rl ? RunDiskText(RunDiskFor(*config.rl)) : "does not compile:" + Issues(config);
    };
    // Two checkpoints, each of the networks' numbers four times over (146 kB), 7 rollouts' reports and the rest
    Check(disk(NodeType::PPO, 64, {}) == "About 1 MB on disk for this run.", "PPO's two checkpoints: " + disk(NodeType::PPO, 64, {}));
    // Never shown as less than 1 MB: one checkpoint here is a quarter of one
    Check(disk(NodeType::PPO, 64, {{keeping::kKeep, "1"}}) == "About 1 MB on disk for this run.",
          "PPO's one checkpoint: " + disk(NodeType::PPO, 64, {{keeping::kKeep, "1"}}));
    // Each policy file holds the run's reports, one for each rollout of 4 copies x 128 steps: 19,532 of them
    // here, at 600 bytes, in two files of two checkpoints
    Ids rollouts{};
    Graph many = graph(NodeType::PPO, rollouts);
    many.At(rollouts.env).parameters["copies"] = "4";
    many.At(rollouts.ppo).parameters["n_steps"] = "128";
    many.At(rollouts.ppo).parameters["total_timesteps"] = "10000000";
    const auto long_run = Compile(many);
    const std::string reports = long_run.rl ? RunDiskText(RunDiskFor(*long_run.rl)) : "does not compile:" + Issues(long_run);
    Check(reports == "About 47 MB on disk for this run.", "a long run of short rollouts keeps its many reports: " + reports);
    // Two checkpoints of 1M transitions of 168 bytes each, of 4.6 MB of networks and of 3,000 reports twice
    const std::string sac = disk(NodeType::SAC, 256, {{"total_timesteps", "3000000"}});
    Check(sac == "About 353 MB on disk for this run: the replay buffer is saved too, 168 MB each time. Only its new "
                 "part is written after the first.",
          "SAC's on HalfCheetah, with a buffer of 1M steps in a run of 3M: " + sac);
    // The kept ones share what they have in common: a run of 1M steps holds 1M transitions in all
    const std::string shared = disk(NodeType::SAC, 256, {{"total_timesteps", "1000000"}});
    Check(shared == "About 180 MB on disk for this run: the replay buffer is saved too, 168 MB each time. Only its new "
                    "part is written after the first.",
          "a run as long as its buffer writes each transition once: " + shared);
    // A run shorter than its buffer never fills it
    const std::string brief = disk(NodeType::TD3, 256, {{"total_timesteps", "100000"}});
    Check(brief == "About 28 MB on disk for this run: the replay buffer is saved too, 17 MB each time. Only its new "
                   "part is written after the first.",
          "a run of 100k steps saves 100k transitions: " + brief);
    const std::string one = disk(NodeType::SAC, 256, {{"total_timesteps", "3000000"}, {keeping::kKeep, "1"}});
    Check(one == "About 176 MB on disk for this run: the replay buffer is saved too, 168 MB each time. Only its new "
                 "part is written after the first.",
          "one kept: " + one);
    const std::string large =
        disk(NodeType::SAC, 256, {{"total_timesteps", "100000000"}, {"buffer_size", "10000000"}, {keeping::kKeep, "3"}});
    Check(large == "About 5.4 GB on disk for this run: the replay buffer is saved too, 1.7 GB each time. Only its new "
                   "part is written after the first.",
          "three of a buffer of 10M steps: " + large);
    // DQN keeps each step's choice as one value: CartPole's 4 + 4 + 1 + 2 numbers a step. Its 5,000 reports
    // are 12 MB of the rest
    const std::string dqn = disk(NodeType::DQN, 64, {{"total_timesteps", "5000000"}});
    Check(dqn == "About 100 MB on disk for this run: the replay buffer is saved too, 44 MB each time. Only its new "
                 "part is written after the first.",
          "DQN's on CartPole: " + dqn);
    for (const NodeType learner : {NodeType::PPO, NodeType::SAC})
        Check(disk(learner, 64, {{keeping::kKeep, "0"}}) == "No checkpoint is written: a run that is cut off cannot go on.",
              "with none kept the node says that none is written: " + disk(learner, 64, {{keeping::kKeep, "0"}}));
}

int main() {
    cyxwiz::SetRLTaskSettingLookup([](const std::string& key) { return key == kGraphEnvironment ? std::string("task") : std::string(); });
    cyxwiz::SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>& settings,
                                      cyxwiz::plugin::PluginEnvironmentInfo& info, std::string& error) {
        if (key == kGraphEnvironment) {  // as a plugin would: sized from the task it is handed
            const auto task = settings.find("task");
            cyxwiz::rl::TaskDocument document;
            if (task == settings.end() || !cyxwiz::rl::ReadTaskDocument(task->second, document, error)) {
                if (error.empty()) error = "The environment was handed no task.";
                return false;
            }
            if (document.groups[0].empty()) {
                error = "The task observes nothing: add a term to Observations.";
                return false;
            }
            info = Pendulum();
            info.id = "Task";
            info.task_setting = "task";
            info.observation = {{"State", static_cast<int>(3 * document.groups[0].size())}};
            return true;
        }
        if (key == "test.continuous:InvertedPendulum-v5") {
            info = Pendulum();
            return true;
        }
        if (key == "test.continuous:HalfCheetah-v5") {
            info = Cheetah();
            return true;
        }
        if (key == "test.unbounded:Pendulum") {  // an actuator without a control range
            info = Pendulum();
            info.actions[0].high = std::numeric_limits<float>::infinity();
            return true;
        }
        if (key != "cyxwiz.builtin:CartPole-v1") return false;
        info = CartPole();
        return true;
    });
    CheckValid();
    CheckErrors();
    CheckRateSchedule();
    CheckGraphTask();
    CheckPresentation();
    CheckRulesPage();
    CheckTaskCard();
    CheckEnvironmentToShow();
    CheckReference();
    CheckSacReference();
    CheckTd3Reference();
    CheckDqnReference();
    CheckSac();
    CheckTd3();
    CheckDqn();
    CheckRunKeeping();
    CheckExamples();
    if (failures == 0) std::printf("test_rl_graph_compile: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
