// A training run's checkpoints, its resume from them and its best policy
// against its last one (core/rl/rl_training_run.h). The lanes are a scripted
// environment behind the plugin door. PPO, SAC, TD3 and DQN: a run that is
// stopped and then goes on from its checkpoint folder ends with the networks,
// optimizers, statistics and reports of a trainer continued in memory, so its
// files hold the whole run. With PPO then: checkpoints on time and on request,
// how many are kept, a run without a folder, what is refused (another graph,
// no steps left, a run that trains now), a changed file and a cut write, a
// run that fails, the best policy kept and gone on with, and the best policy
// against the last one at the run's end, each way it can come out. Lanes
// that save their copies: a run that goes on in the same episodes ends as
// the run that was never stopped; copies that are refused back, and those of
// a run that failed, start new episodes.

#include "../src/core/execution_device_preferences.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/rl/rl_checkpoint.h"
#include "../src/core/rl/rl_training_run.h"
#include "../src/core/rl/trained_policy.h"
#include "../src/core/rl_graph_compile.h"
#include "../src/core/rl_graph_presentation.h"
#include "../src/plugin/environment_plugin.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "computation_truth/test_device_selection.h"
#include "route_qualification_test_fixture.h"
#include "rl_graph_test_support.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace cyxwiz;
using namespace cyxwiz::rl;
namespace fs = std::filesystem;
using gui::NodeType;
using Run = RLTrainingRun;
using Compared = RLTrainingRun::BestOrLast::State;

constexpr const char* kPlugin = "com.example.fake";
constexpr const char* kLane = "com.example.fake:Lane-v0";
constexpr const char* kLaneChoice = "com.example.fake:LaneChoice-v0";
// The same lanes, which save their copies (plugin/interfaces/i_environment_batch_state.h)
constexpr const char* kLaneKept = "com.example.fake:LaneKept-v0";
int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---------------------------------------------------------------- the environment

// What the lanes do, set by each check. Batches are numbered as they are made
// since the script was set: in a run, 1 is the one it trains on; at its end,
// 2 is the one its best policy plays and 3 the one its last policy plays.
struct Script {
    // What a step pays each copy, by the batch, the batch's step (from 1) and the copy
    std::function<float(int batch, int step, int copy)> pay = [](int, int, int) { return 1.0f; };
    // How much the action adds to that (0: the pay is the script's alone)
    std::function<float(int batch)> action_part = [](int) { return 0.1f; };
    std::function<void(int batch, int step)> before_step{};
    // What a batch's observations are multiplied by after its step (0: at its reset); none: by 1
    std::function<float(int batch, int step)> stretch{};
    int fails_batch = 0, fails_at = 0;  // a batch's step that fails; 0: none
    bool no_lanes = false;              // no batch can be made
    bool refuses_copies = false;        // no batch takes saved copies back
    bool forgot_copies = false;         // no batch offers its copies any more, as after a plugin dropped it
    bool fails_saving = false;          // no batch saves its copies when it is asked to
    int saves = 0;                      // the times a batch was asked to save its copies
    int restored = 0;                   // the times a batch took saved copies back
    int batches = 0;
    std::vector<uint64_t> seeds;  // what each batch was last reset with
};
Script g_script;
std::atomic<int> g_live{0};  // the batches there are now

// Copy i of a batch reset with a seed is 3 + (seed + i) % 4 steps from the end
// of its lane and comes one closer a step. At the end its episode ends
// ("arrived") and the next one starts a step longer, or at 3 after 6. The
// kept ones save their copies: the steps the batch has made, and each lane.
class LaneBatch final : public plugin::IEnvironmentBatch, public plugin::IEnvironmentBatchState,
                        public plugin::IEnvironmentBatchWorld {
public:
    LaneBatch(int count, bool choice, bool kept)
        : number_(++g_script.batches), choice_(choice), kept_(kept), left_(static_cast<size_t>(count)),
          length_(left_.size()) {
        ++g_live;
    }
    ~LaneBatch() { --g_live; }
    int Count() const override { return static_cast<int>(left_.size()); }
    int ObservationSize() const override { return 2; }
    int ActionSize() const override { return 1; }
    int EndingCount() const override { return 1; }
    std::string LastError() const override { return error_; }
    std::string_view TrainingWorld() const noexcept override { return "lane-fixture-v1"; }
    bool CanSaveState() const override { return kept_ && !g_script.forgot_copies; }
    bool SaveState(std::vector<uint8_t>& state) override {
        ++g_script.saves;
        if (g_script.fails_saving) {
            error_ = "The lanes are being repainted.";
            return false;
        }
        std::vector<int32_t> numbers{step_};
        numbers.insert(numbers.end(), left_.begin(), left_.end());
        numbers.insert(numbers.end(), length_.begin(), length_.end());
        state.resize(numbers.size() * sizeof(int32_t));
        std::memcpy(state.data(), numbers.data(), state.size());
        return true;
    }
    bool RestoreState(const uint8_t* state, size_t size) override {
        std::vector<int32_t> numbers(1 + 2 * left_.size());
        if (g_script.refuses_copies || size != numbers.size() * sizeof(int32_t)) {
            error_ = "The lanes were repainted.";
            return false;
        }
        std::memcpy(numbers.data(), state, size);
        step_ = numbers[0];
        for (size_t i = 0; i < left_.size(); ++i) {
            left_[i] = numbers[1 + i];
            length_[i] = numbers[1 + left_.size() + i];
        }
        ++g_script.restored;
        return true;
    }
    void Release() override { delete this; }
    bool Reset(uint64_t seed, float* observations) override {
        if (g_script.seeds.size() < static_cast<size_t>(number_)) g_script.seeds.resize(static_cast<size_t>(number_));
        g_script.seeds[static_cast<size_t>(number_) - 1] = seed;
        for (size_t i = 0; i < left_.size(); ++i) {
            length_[i] = 3 + static_cast<int>((seed + i) % 4);
            left_[i] = length_[i];
            Observe(i, observations);
        }
        return true;
    }
    bool Step(const float* actions, const plugin::PluginEnvironmentStepBuffers& out) override {
        ++step_;
        if (g_script.before_step) g_script.before_step(number_, step_);
        if (number_ == g_script.fails_batch && step_ == g_script.fails_at) {
            error_ = "The lane is closed.";
            return false;
        }
        for (size_t i = 0; i < left_.size(); ++i) {
            const float action = choice_ ? (actions[i] == 2.0f ? 1.0f : 0.0f) : actions[i];
            out.rewards[i] = g_script.pay(number_, step_, static_cast<int>(i)) + g_script.action_part(number_) * action;
            --left_[i];
            const bool ends = left_[i] <= 0;
            out.terminated[i] = ends ? 1 : 0;
            out.truncated[i] = 0;
            if (out.ended_by) out.ended_by[i] = ends ? 0 : -1;
            if (ends) {
                Observe(i, out.final_observations);
                length_[i] = length_[i] >= 6 ? 3 : length_[i] + 1;
                left_[i] = length_[i];
            }
            Observe(i, out.observations);
        }
        return true;
    }

private:
    void Observe(size_t i, float* observations) const {
        const float stretch = g_script.stretch ? g_script.stretch(number_, step_) : 1.0f;
        observations[2 * i] = stretch * static_cast<float>(left_[i]) / 6.0f;
        observations[2 * i + 1] = stretch * static_cast<float>(length_[i]) / 6.0f;
    }

    const int number_;
    const bool choice_, kept_;
    int step_ = 0;
    std::vector<int> left_, length_;
    std::string error_ = "The lane is closed.";
};

class LaneProvider final : public plugin::IEnvironmentProvider {
public:
    std::vector<plugin::PluginEnvironmentInfo> GetEnvironments() override {
        plugin::PluginEnvironmentInfo lane;
        lane.id = "Lane-v0";
        lane.name = "Lane";
        lane.observation = {{"State", 2}};
        lane.max_episode_steps = 8;
        lane.actions = {{.low = -1.0f, .high = 1.0f}};
        lane.endings = {"arrived"};
        plugin::PluginEnvironmentInfo choice = lane;
        choice.id = "LaneChoice-v0";
        choice.name = "Lane of choices";
        choice.actions = {{.choices = 3}};
        plugin::PluginEnvironmentInfo kept = lane;
        kept.id = "LaneKept-v0";
        kept.name = "Kept lane";
        return {lane, choice, kept};
    }
    plugin::PluginEnvironmentCreateResult CreateEnvironments(const std::string& id, const std::map<std::string, std::string>&,
                                                             int count) override {
        if (g_script.no_lanes) return {nullptr, "No lane is free."};
        return {new LaneBatch(count, Has(id, "Choice"), Has(id, "Kept")), {}};
    }
};
LaneProvider g_provider;

// A step of the training pays more with each rollout of 16 up to the sixth,
// then little: the mean return is highest after update 6
float RisesThenFalls(int batch, int step, int) {
    if (batch != 1) return 1.0f;
    return step <= 96 ? 1.0f + 0.2f * static_cast<float>((step - 1) / 16) : 0.3f;
}
float Rises(int batch, int step, int) { return batch != 1 ? 1.0f : 1.0f + 0.2f * static_cast<float>((step - 1) / 16); }
// At the run's end the pay is the script's alone: what the two policies make is known
float NoActionPart(int batch) { return batch == 1 ? 0.1f : 0.0f; }

// Holds the thread that trains where a check wants to look at the run
struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    bool reached = false, open = false;
    void Reach() {  // the thread that trains
        std::unique_lock<std::mutex> lock(mutex);
        reached = true;
        changed.notify_all();
        changed.wait(lock, [this] { return open; });
    }
    void WaitUntilReached() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [this] { return reached; });
    }
    void Open() {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            open = true;
        }
        changed.notify_all();
    }
};

// ---------------------------------------------------------------- graphs and runs

struct Graph {
    std::shared_ptr<RLTrainingConfiguration> config;  // with what no node sets yet: `keeping`, the report interval
    std::string json;
};

Graph Compile(const rl_graph_test::Graph& g) {
    GraphCompiler compiler;
    const auto compiled = compiler.Compile(g.nodes, g.links, true);
    if (!compiled.is_valid || !compiled.rl) throw std::runtime_error("the graph does not compile: " + compiled.error_message);
    return {std::make_shared<RLTrainingConfiguration>(*compiled.rl), rl_graph_test::Json(g)};
}

// PPO on 8 lanes: rollouts of 16 steps (128 a update), ten updates
Graph PpoGraph(int total_steps = 1280, int batch_size = 64, const char* lane = kLane) {
    rl_graph_test::Ids id;
    auto g = rl_graph_test::Pattern(id, 16);
    g.At(id.env).parameters["environment"] = lane;
    g.At(id.env).parameters["copies"] = "8";
    auto& ppo = g.At(id.ppo).parameters;
    ppo["n_steps"] = "16";
    ppo["batch_size"] = std::to_string(batch_size);
    ppo["n_epochs"] = "2";
    ppo["total_timesteps"] = std::to_string(total_steps);
    ppo["stop_at_return"] = "false";
    ppo["normalize_observations"] = "true";
    ppo["normalize_rewards"] = "true";
    ppo["seed"] = "3";
    Graph out = Compile(g);
    out.config->keeping = {0.0, 2, 0};  // a checkpoint at a Stop and at the end, two kept, no comparison
    return out;
}

// SAC, TD3 or DQN on 2 lanes: 240 steps, learning after 40, a report every 30
// and a replay buffer of 150, which has gone round after 150. TD3's networks
// have a Layer Norm each, whose scale and shift are trained, saved and kept
// in the target copies as a layer's weights are.
Graph OffPolicyGraph(NodeType learner, bool normalize = false, const char* lane = kLane) {
    rl_graph_test::Ids id;
    const bool dqn = learner == NodeType::DQN;
    auto g = dqn ? rl_graph_test::DqnPattern(id, 16) : rl_graph_test::Pattern(id, 16, NodeType::ReLU, learner);
    if (learner == NodeType::TD3) {
        const int policy_norm = g.Add(NodeType::LayerNorm, "Policy Norm"), q_norm = g.Add(NodeType::LayerNorm, "Q Norm");
        g.Unlink(id.p1, id.pa1);
        g.Link(id.p1, policy_norm);
        g.Link(policy_norm, id.pa1);
        g.Unlink(id.v1, id.va1);
        g.Link(id.v1, q_norm);
        g.Link(q_norm, id.va1);
    }
    g.At(id.env).parameters["environment"] = dqn ? kLaneChoice : lane;
    g.At(id.env).parameters["copies"] = "2";
    auto& node = g.At(id.ppo).parameters;
    node["total_timesteps"] = "240";
    node["buffer_size"] = "150";
    node["learning_starts"] = "40";
    node["batch_size"] = "16";
    node["seed"] = "3";
    node["stop_at_return"] = "false";
    node["normalize_observations"] = normalize ? "true" : "false";
    if (dqn) node["target_update_interval"] = "20";
    Graph out = Compile(g);
    out.config->sac.report_every = out.config->td3.report_every = out.config->dqn.report_every = 30;
    out.config->keeping = {0.0, 2, 0};
    return out;
}

void SelectCpu() {
    ClearPendingExecutionDeviceSelection();
    SetPendingExecutionDeviceSelection(DeviceType::CPU, 0);
    ClearSessionExecutionPolicy();
    SetSessionExecutionPolicy(ExecutionPolicy::Strict);
}

// Starts the run and waits for its end; the state it ended in
Run::State Train(Run& run, const Graph& g, const Run::Storage& storage) {
    std::string error;
    if (!run.Start(g.config, g.json, storage, error)) {
        Check(false, "the run starts: " + error);
        return Run::State::Failed;
    }
    while (run.Active()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    Check(!Run::AnyActive(), "a terminal state releases the process training claim");
    return run.GetState();
}

// Trains the run to its end and checks the state it ended in, with why it ended; true when that is `as`
bool Ends(Run& run, const Graph& g, const Run::Storage& storage, Run::State as, const std::string& what) {
    const Run::State state = Train(run, g, storage);
    const std::string message = run.Message();
    Check(state == as, what + (message.empty() ? "" : ": " + message));
    return state == as;
}

// A start that must be taken
bool Starts(Run& run, const Graph& g, const Run::Storage& storage, const std::string& what) {
    std::string error;
    const bool ok = run.Start(g.config, g.json, storage, error);
    Check(ok, what + (error.empty() ? "" : ": " + error));
    return ok;
}

// A start that must be refused, in words that hold each of `parts`
void Refused(Run& run, const Graph& g, const Run::Storage& storage, std::initializer_list<const char*> parts,
             const std::string& what) {
    std::string error;
    bool ok = !run.Start(g.config, g.json, storage, error);
    if (!ok) run.StopAndWait();
    for (const char* part : parts) ok = ok && Has(error, part);
    Check(ok, what + ": " + error);
}

// Two numbers that are one but for the rounding of a mean
bool Near(double a, double b) { return std::abs(a - b) < 1e-9; }

// The updates (reports) a policy's run made
size_t Reports(const std::shared_ptr<TrainedPolicy>& policy) {
    return !policy ? 0 : policy->IsOffPolicy() ? policy->reports.size() : policy->updates.size();
}

std::string Name(const fs::path& checkpoint) { return checkpoint.filename().string(); }

// ---------------------------------------------------------------- a trainer continued in memory

std::shared_ptr<plugin::EnvironmentBatch> NewBatch(const RLTrainingConfiguration& c) {
    std::string error;
    std::shared_ptr<plugin::EnvironmentBatch> batch(
        plugin::PluginEnvironmentRegistry::Instance().Create(c.environment_key, c.environment_settings, c.copies, error));
    if (!batch) throw std::runtime_error(error);
    return batch;
}

// The environment as a run hands it to its trainer
TrainingEnvironment Environment(const std::shared_ptr<plugin::EnvironmentBatch>& batch) {
    TrainingEnvironment env;
    env.info = batch->Info();
    env.count = batch->Count();
    env.reset = [batch](uint64_t seed, float* obs, std::string& e) { return batch->Reset(seed, obs, e); };
    env.step = [batch](const float* actions, const plugin::PluginEnvironmentStepBuffers& out, std::string& e) {
        return batch->Step(actions, out, e);
    };
    return env;
}

// PPO stopped at the training batch's step `stop_at` and continued by
// ContinueFrom with what the trainer itself gives: no file is written
std::unique_ptr<TrainedPolicy> PpoContinuedInMemory(const Graph& g, int stop_at) {
    const auto& c = *g.config;
    std::string error;
    std::vector<PpoUpdateMetrics> history;
    const auto report = [&history](const PpoUpdateMetrics& m) { history.push_back(m); };
    g_script = {};
    SeedCurrentArrayFireRandomEngine(RLSeed(c));
    std::unique_ptr<IExecutableModel> policy, value;
    if (!BuildRLNetworks(c, policy, value, error)) throw std::runtime_error(error);
    RunProgress progress;
    PpoTrainedState state;
    {
        PpoTrainer first(Environment(NewBatch(c)), std::move(policy), std::move(value), c.ppo);
        first.KeepProgress();
        g_script.before_step = [&first, stop_at](int batch, int step) {
            if (batch == 1 && step == stop_at) first.Stop();
        };
        if (!first.Train(report, error) || !first.Progress()) throw std::runtime_error("the first part: " + error);
        progress = *first.Progress();
        if (!first.TakeTrained(state, error)) throw std::runtime_error(error);
    }
    g_script = {};
    PpoTrainer second(Environment(NewBatch(c)), std::move(state.policy), std::move(state.value), c.ppo);
    if (!second.ContinueFrom(std::move(state), std::move(progress), error) || !second.Train(report, error))
        throw std::runtime_error("the second part: " + error);
    PpoTrainedState end;
    if (!second.TakeTrained(end, error)) throw std::runtime_error(error);
    return MakeTrainedPolicy(c, g.json, std::move(end), std::move(history));
}

// The same for SAC, TD3 and DQN: the replay buffer's rows go from the first trainer into the second
template <class Trainer, class Networks, class State, class Config>
std::unique_ptr<TrainedPolicy> ContinuedInMemory(
    const Graph& g, const Config& config, bool (*build)(const RLTrainingConfiguration&, Networks&, std::string&),
    std::unique_ptr<TrainedPolicy> (*make)(const RLTrainingConfiguration&, std::string, State,
                                           std::vector<OffPolicyUpdateMetrics>),
    int stop_at) {
    const auto& c = *g.config;
    std::string error;
    std::vector<OffPolicyUpdateMetrics> history;
    const auto report = [&history](const OffPolicyUpdateMetrics& m) { history.push_back(m); };
    g_script = {};
    SeedCurrentArrayFireRandomEngine(RLSeed(c));
    Networks networks;
    if (!build(c, networks, error)) throw std::runtime_error(error);
    RunProgress progress;
    State state;
    std::vector<float> rows;
    int64_t first_row = 0, row_count = 0;
    {
        Trainer first(Environment(NewBatch(c)), std::move(networks), config);
        first.Loop().KeepProgress();
        g_script.before_step = [&first, stop_at](int batch, int step) {
            if (batch == 1 && step == stop_at) first.Stop();
        };
        if (!first.Train(report, error) || !first.Loop().Progress()) throw std::runtime_error("the first part: " + error);
        progress = *first.Loop().Progress();
        const ReplayBuffer& buffer = *first.Loop().Buffer();
        row_count = buffer.Size();
        first_row = buffer.Added() - row_count;
        rows = buffer.Read(first_row, row_count);
        if (!first.TakeTrained(state, error)) throw std::runtime_error(error);
    }
    g_script = {};
    Trainer second(Environment(NewBatch(c)), std::move(state.networks), config);
    const auto fill = [&](ReplayBuffer& buffer, std::string&) {
        buffer.Write(first_row, rows.data(), row_count);
        return true;
    };
    if (!second.ContinueFrom(std::move(state), std::move(progress), fill, error) || !second.Train(report, error))
        throw std::runtime_error("the second part: " + error);
    State end;
    if (!second.TakeTrained(end, error)) throw std::runtime_error(error);
    return make(c, g.json, std::move(end), std::move(history));
}

// What of two policies' numbers differs: a weight or the observation
// statistics, which playing needs, and with `training` what only training
// goes on with: the optimizers' states (both must hold them) and the return
// statistics. Empty: none.
std::string NumbersDiffer(const TrainedPolicy& a, const TrainedPolicy& b, bool training = true) {
    PolicySnapshot of_a, of_b;
    std::string error;
    if (!SnapshotTrainedPolicy(a, of_a, error) || !SnapshotTrainedPolicy(b, of_b, error)) return "no copy: " + error;
    if (of_a.weights.size() != of_b.weights.size() || of_a.weights.empty()) return "the count of weights";
    for (const auto& [name, bytes] : of_a.weights) {
        const auto other = of_b.weights.find(name);
        if (other == of_b.weights.end() || other->second != bytes) return "the weight " + name;
    }
    if (training) {
        if (of_a.optimizers.size() != of_b.optimizers.size() || of_a.optimizers.empty())
            return "the count of optimizer states";
        for (const auto& [name, bytes] : of_a.optimizers) {
            const auto other = of_b.optimizers.find(name);
            if (other == of_b.optimizers.end() || other->second != bytes) return "the optimizer state " + name;
        }
    }
    if (of_a.normalizer.has_value() != of_b.normalizer.has_value()) return "the observation statistics";
    if (of_a.normalizer) {
        const auto same = [](const RunningMeanStd& x, const RunningMeanStd& y) {
            return x.mean == y.mean && x.var == y.var && x.count == y.count;
        };
        if (!same(of_a.normalizer->ObservationStats(), of_b.normalizer->ObservationStats()))
            return "the observation statistics";
        if (training && (!same(of_a.normalizer->ReturnStats(), of_b.normalizer->ReturnStats()) ||
                         of_a.normalizer->Returns() != of_b.normalizer->Returns()))
            return "the return statistics";
    }
    return {};
}

bool Same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

// Which report of two runs differs in what a policy file keeps of it (not its speed). Empty: none.
std::string ReportsDiffer(const TrainedPolicy& a, const TrainedPolicy& b) {
    if (a.updates.size() != b.updates.size() || a.reports.size() != b.reports.size())
        return std::to_string(a.updates.size() + a.reports.size()) + " reports against " +
               std::to_string(b.updates.size() + b.reports.size());
    for (size_t i = 0; i < a.updates.size(); ++i) {
        const PpoUpdateMetrics& x = a.updates[i];
        const PpoUpdateMetrics& y = b.updates[i];
        if (x.update != y.update || x.timesteps != y.timesteps || x.episodes != y.episodes ||
            !Same(x.mean_episode_return, y.mean_episode_return) || !Same(x.loss, y.loss) ||
            !Same(x.learning_rate, y.learning_rate) || !Same(x.policy_loss, y.policy_loss) ||
            !Same(x.value_loss, y.value_loss) || !Same(x.approx_kl, y.approx_kl) ||
            !Same(x.std, y.std))
            return "update " + std::to_string(x.update);
    }
    for (size_t i = 0; i < a.reports.size(); ++i) {
        const OffPolicyUpdateMetrics& x = a.reports[i];
        const OffPolicyUpdateMetrics& y = b.reports[i];
        if (x.report != y.report || x.timesteps != y.timesteps || x.updates != y.updates || x.episodes != y.episodes ||
            x.learning != y.learning || !Same(x.mean_episode_return, y.mean_episode_return) ||
            !Same(x.learning_rate, y.learning_rate) || !Same(x.critic_loss, y.critic_loss) ||
            !Same(x.actor_loss, y.actor_loss) || !Same(x.mean_q, y.mean_q) || !Same(x.ent_coef, y.ent_coef) ||
            !Same(x.exploration_rate, y.exploration_rate) || x.buffer_size != y.buffer_size)
            return "report " + std::to_string(x.report);
    }
    return {};
}

// ---------------------------------------------------------------- a run that goes on

// A run stopped at its training batch's step `stop_at`, then gone on from its
// folder, against `in_memory`: the same learner continued without any file
void CheckGoesOn(const std::string& name, const Graph& g, int stop_at, int64_t stops_at_steps, const fs::path& root,
                 const std::function<std::unique_ptr<TrainedPolicy>()>& in_memory) {
    Run::Storage storage{root / name, {}};
    g_script = {};
    Run first;
    g_script.before_step = [&first, stop_at](int batch, int step) {
        if (batch == 1 && step == stop_at) first.Stop();
    };
    Ends(first, g, storage, Run::State::Stopped, name + ": the run is stopped");
    const Run::Saved saved = first.SavedSoFar();
    Check(saved.on && saved.error.empty() && !saved.saving && saved.steps == stops_at_steps &&
              saved.run_folder.parent_path() == storage.checkpoints && saved.folder.parent_path() == saved.run_folder &&
              Name(saved.folder) == RunCheckpointName(stops_at_steps),
          name + ": its Stop wrote a checkpoint of step " + std::to_string(saved.steps) + " in its own folder " +
              saved.folder.string());
    const double first_seconds = first.Seconds();
    auto runs = ListCheckpointedRuns(storage.checkpoints);
    Check(runs.size() == 1 && runs[0].ended == "stopped" && !runs[0].training && runs[0].steps == stops_at_steps &&
              runs[0].seconds > 0.0 && runs[0].seconds <= first_seconds,
          name + ": the folder says the run was stopped, where, and how long it trained");
    const size_t reports_before = Reports(first.Trained());

    g_script = {};
    Run second;
    // At its first step: the time it trained before, and what its folder says of it
    auto seconds_at_start = std::make_shared<double>(-1.0);
    auto listed_at_start = std::make_shared<std::string>("not looked at");
    g_script.before_step = [&second, &storage, seconds_at_start, listed_at_start](int batch, int step) {
        if (batch != 1 || step != 1) return;
        *seconds_at_start = second.Seconds();
        const auto now = ListCheckpointedRuns(storage.checkpoints);
        *listed_at_start = now.size() != 1 ? "not one run" : !now[0].training ? "not training" : now[0].ended;
    };
    storage.resume = saved.run_folder;
    Ends(second, g, storage, Run::State::Finished, name + ": it goes on to its end");
    Check(*seconds_at_start >= first_seconds && *seconds_at_start < first_seconds + 5.0 && listed_at_start->empty(),
          name + ": while it goes on its time counts on from before, and its folder says it trains, not how it ended " +
              *listed_at_start);
    const Run::ResumedFrom from = second.Resumed();
    Check(from.resumed && from.steps == stops_at_steps && !from.same_copies && from.note.empty(),
          name + ": it says where it went on from, with new episodes " + from.note);
    const auto trained = second.Trained();
    // What the dashboard is handed: the reports from before, then the new ones
    const size_t shown = second.TakeUpdates().size() + second.TakeOffPolicyReports().size();
    Check(trained && Reports(trained) > reports_before && shown == Reports(trained),
          name + ": its reports start with the ones from before (" + std::to_string(reports_before) + " of " +
              std::to_string(shown) + ")");
    runs = ListCheckpointedRuns(storage.checkpoints);
    Check(runs.size() == 1 && runs[0].folder.parent_path() == saved.run_folder && runs[0].run_id == Name(saved.run_folder) &&
              runs[0].ended == "finished" && runs[0].steps == runs[0].total_steps && runs[0].seconds > first_seconds &&
              second.Seconds() >= runs[0].seconds,
          name + ": it wrote into the same folder, which says it finished after both parts' time");

    std::unique_ptr<TrainedPolicy> expected;
    try {
        expected = in_memory();
    } catch (const std::exception& e) {
        Check(false, name + ": the trainer continued in memory trains: " + e.what());
    }
    if (!trained || !expected) return;
    // What its node counts for the disk (rl_graph_presentation.h) is what the
    // learner built: every number its policy file holds, and two moments of
    // each number an optimizer steps (Adam's state; its step counts beside
    // them are one number for each tensor)
    {
        const rl_graph::NetworkNumbers counted = rl_graph::LearnerNetworkNumbers(*g.config);
        PolicySnapshot copy;
        std::string why;
        uint64_t moments = 0;
        for (const auto& [key, state] : trained->optimizers)
            for (const auto& [tensor_name, tensor] : state.tensors)
                if (tensor_name.rfind("first_moment/", 0) == 0 || tensor_name.rfind("second_moment/", 0) == 0)
                    moments += tensor.NumElements();
        const bool copied = SnapshotTrainedPolicy(*trained, copy, why);
        Check(copied && static_cast<uint64_t>(copy.parameters) == counted.saved && moments == 2 * counted.trained,
              name + ": the numbers its node counts for the disk are the ones it built: " +
                  std::to_string(copy.parameters) + " saved against " + std::to_string(counted.saved) + ", " +
                  std::to_string(moments) + " moments against twice " + std::to_string(counted.trained) + " " + why);
    }
    const std::string numbers = NumbersDiffer(*trained, *expected);
    Check(numbers.empty(), name + ": it ends with the weights, optimizers and statistics of a trainer continued in memory " + numbers);
    const std::string reports = ReportsDiffer(*trained, *expected);
    Check(reports.empty(), name + ": and with its reports " + reports);
}

void CheckLearnersGoOn(const fs::path& root) {
    // PPO, with observation and reward statistics: stopped in its fifth
    // rollout, so it is as its fourth update left it
    const Graph ppo = PpoGraph();
    CheckGoesOn("ppo", ppo, 69, 512, root, [&] { return PpoContinuedInMemory(ppo, 69); });
    // SAC, with observation statistics and a checkpoint at every report it can
    // write: stopped at its 100th step of two lanes, between two reports, when
    // its replay buffer has gone round and its files hold it in pieces. The
    // Stop cuts the training call of that step, which the run makes first
    // when it goes on.
    Graph sac = OffPolicyGraph(NodeType::SAC, true);
    sac.config->keeping.save_every_seconds = 1e-6;
    CheckGoesOn("sac", sac, 100, 200, root, [&] {
        return ContinuedInMemory<SacTrainer, SacNetworks, SacTrainedState, SacConfig>(sac, sac.config->sac, &BuildSacNetworks,
                                                                                      &MakeSacTrainedPolicy, 100);
    });
    // TD3: stopped at its 55th step, before its replay buffer is full
    const Graph td3 = OffPolicyGraph(NodeType::TD3);
    CheckGoesOn("td3", td3, 55, 110, root, [&] {
        return ContinuedInMemory<Td3Trainer, Td3Networks, Td3TrainedState, Td3Config>(td3, td3.config->td3, &BuildTd3Networks,
                                                                                      &MakeTd3TrainedPolicy, 55);
    });
    // DQN, which trains every fourth step: stopped at its 87th, between two training calls
    const Graph dqn = OffPolicyGraph(NodeType::DQN);
    CheckGoesOn("dqn", dqn, 87, 174, root, [&] {
        return ContinuedInMemory<DqnTrainer, DqnNetworks, DqnTrainedState, DqnConfig>(dqn, dqn.config->dqn, &BuildDqnNetworks,
                                                                                      &MakeDqnTrainedPolicy, 87);
    });
}

// ---------------------------------------------------------------- the same episodes

// A run stopped at its training batch's step `stop_at`, then gone on from its folder to its end: what it
// trained and how it went on. Null when a part does not end as meant. `second`: set on the script before
// the second part.
std::shared_ptr<TrainedPolicy> StoppedAndGoneOn(const std::string& name, const Graph& g, int stop_at, const fs::path& folder,
                                                Run::ResumedFrom& from, const std::function<void()>& second = {}) {
    Run::Storage storage{folder, {}};
    g_script = {};
    Run first;
    g_script.before_step = [&first, stop_at](int batch, int step) {
        if (batch == 1 && step == stop_at) first.Stop();
    };
    if (!Ends(first, g, storage, Run::State::Stopped, name + ": the run is stopped")) return nullptr;
    storage.resume = first.SavedSoFar().run_folder;
    g_script = {};
    if (second) second();
    Run goes_on;
    if (!Ends(goes_on, g, storage, Run::State::Finished, name + ": it goes on to its end")) return nullptr;
    from = goes_on.Resumed();
    return goes_on.Trained();
}

std::shared_ptr<TrainedPolicy> NeverStopped(const std::string& name, const Graph& g, const fs::path& folder) {
    g_script = {};
    Run run;
    if (!Ends(run, g, {folder, {}}, Run::State::Finished, name + ": the run that is never stopped finishes")) return nullptr;
    return run.Trained();
}

// At the start of a rollout of the training: the checkpoint in hand is
// written before the next update is due, so each one that is due is written
void LetItWrite(Run& run, int batch, int step) {
    if (batch != 1 || step % 16 != 1) return;
    while (run.SavedSoFar().saving) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// Lanes that save their copies: a run that goes on takes them back, and ends as the run that was never
// stopped. Copies that are refused back, and those of a run that failed, start new episodes.
void CheckSameEpisodes(const fs::path& root) {
    // PPO, stopped in its fifth rollout: its checkpoint is as its fourth update left it, the copies too
    const Graph ppo = PpoGraph(1280, 64, kLaneKept);
    {
        Run::ResumedFrom from;
        const auto went_on = StoppedAndGoneOn("ppo on kept lanes", ppo, 69, root / "same-ppo", from);
        const int restored = g_script.restored;
        const auto whole = NeverStopped("ppo on kept lanes", ppo, root / "whole-ppo");
        Check(went_on && from.resumed && from.steps == 512 && from.same_copies && from.copies_note.empty() && restored == 1,
              "ppo: a run whose environment saves its copies goes on in the same episodes " + from.copies_note);
        if (went_on && whole) {
            const std::string numbers = NumbersDiffer(*went_on, *whole), reports = ReportsDiffer(*went_on, *whole);
            Check(numbers.empty() && reports.empty(),
                  "ppo: stopped and gone on in the same episodes, it ends as the run that was never stopped " + numbers + " " +
                      reports);
        }
    }
    // The lanes refuse their copies back: the run goes on all the same, as one whose lanes never saved does
    {
        Run::ResumedFrom from, plain_from;
        const auto refused = StoppedAndGoneOn("ppo, copies refused", ppo, 69, root / "refused-ppo", from,
                                              [] { g_script.refuses_copies = true; });
        const int restored = g_script.restored;
        const Graph plain_graph = PpoGraph();
        const auto plain = StoppedAndGoneOn("ppo on lanes that do not save", plain_graph, 69, root / "plain-ppo", plain_from);
        Check(refused && from.resumed && from.steps == 512 && !from.same_copies &&
                  from.copies_note == "The lanes were repainted." && restored == 0,
              "ppo: copies that are refused back start new episodes, and the run says why: " + from.copies_note);
        Check(plain && plain_from.resumed && !plain_from.same_copies && plain_from.copies_note.empty(),
              "ppo: lanes that do not save start new episodes, with nothing to say " + plain_from.copies_note);
        if (refused && plain) {
            const std::string numbers = NumbersDiffer(*refused, *plain), reports = ReportsDiffer(*refused, *plain);
            Check(numbers.empty() && reports.empty(),
                  "ppo: with its copies refused the run ends as one whose lanes never saved " + numbers + " " + reports);
        }
    }
    // The lanes save their copies no more (their plugin dropped it): the run goes on with new episodes, and says so
    {
        Run::ResumedFrom from;
        const auto forgot = StoppedAndGoneOn("ppo, lanes that save no more", ppo, 69, root / "forgot-ppo", from,
                                             [] { g_script.forgot_copies = true; });
        Check(forgot && from.resumed && from.steps == 512 && !from.same_copies && g_script.restored == 0 &&
                  from.copies_note == "Kept lane does not take saved copies back.",
              "ppo: lanes that save no more start new episodes, and the run says so: " + from.copies_note);
    }
    // A run that failed holds its copies, and the run that goes on from it starts new episodes all the
    // same: with the saved ones it would come to the same step again
    {
        // A checkpoint at every update, each written before the next rollout: the folder holds the last
        // update before the step that fails
        Graph often = PpoGraph(1280, 64, kLaneKept);
        often.config->keeping.save_every_seconds = 1e-6;
        Run run;
        g_script = {};
        g_script.fails_batch = 1;
        g_script.fails_at = 100;  // in its seventh rollout
        g_script.before_step = [&run](int batch, int step) { LetItWrite(run, batch, step); };
        Run::Storage storage{root / "failed-kept", {}};
        const bool failed = Ends(run, often, storage, Run::State::Failed, "ppo on kept lanes: the run fails at a step");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(failed && runs.size() == 1 && runs[0].ended == "failed" && runs[0].steps == 768 && runs[0].same_copies,
              "ppo: a run that failed keeps its last update with its copies (" + std::to_string(runs.size()) + " runs" +
                  (runs.empty() ? "" : ", " + std::to_string(runs[0].steps) + " steps, " + runs[0].ended) + ")");
        storage.resume = run.SavedSoFar().run_folder;
        g_script = {};
        Run goes_on;
        const bool finished = Ends(goes_on, often, storage, Run::State::Finished, "ppo on kept lanes: a run goes on from it");
        const Run::ResumedFrom from = goes_on.Resumed();
        Check(finished && from.resumed && from.steps == 768 && !from.same_copies && g_script.restored == 0 &&
                  from.copies_note == "The run ended on a failure: with the same copies it would meet it again at the same step.",
              "ppo: the run that goes on from a failed one starts new episodes, and says why: " + from.copies_note);
    }
    // SAC with observation statistics, stopped at its 100th step of two lanes, between two reports: the
    // Stop cuts the training call of that step, and its copies are the ones that step left
    {
        Graph sac = OffPolicyGraph(NodeType::SAC, true, kLaneKept);
        sac.config->keeping.save_every_seconds = 1e-6;
        Run::ResumedFrom from;
        const auto went_on = StoppedAndGoneOn("sac on kept lanes", sac, 100, root / "same-sac", from);
        const int restored = g_script.restored;
        const auto whole = NeverStopped("sac on kept lanes", sac, root / "whole-sac");
        Check(went_on && from.resumed && from.steps == 200 && from.same_copies && from.copies_note.empty() && restored == 1,
              "sac: a run whose environment saves its copies goes on in the same episodes " + from.copies_note);
        if (went_on && whole && !went_on->reports.empty() && !whole->reports.empty()) {
            const std::string numbers = NumbersDiffer(*went_on, *whole);
            const OffPolicyUpdateMetrics& a = went_on->reports.back();
            const OffPolicyUpdateMetrics& b = whole->reports.back();
            Check(numbers.empty() && a.timesteps == b.timesteps && a.updates == b.updates && a.episodes == b.episodes &&
                      Same(a.mean_episode_return, b.mean_episode_return) && Same(a.critic_loss, b.critic_loss),
                  "sac: stopped and gone on in the same episodes, it ends as the run that was never stopped " + numbers);
        }
    }
}

// ---------------------------------------------------------------- when it writes

void CheckWhenItWrites(const fs::path& root) {
    // ---- No folder, or none kept: nothing is written
    {
        g_script = {};
        Run run;
        Check(Ends(run, PpoGraph(), {}, Run::State::Finished, "a run without a folder finishes") && !run.SavedSoFar().on &&
                  run.SavedSoFar().run_folder.empty() && !run.Resumed().resumed && run.Seconds() > 0.0 &&
                  Reports(run.Trained()) == 10,
              "a run without a folder trains and writes nothing");
        Graph none = PpoGraph();
        none.config->keeping.keep = 0;
        Run second;
        Check(Ends(second, none, {root / "none", {}}, Run::State::Finished, "a run that keeps no checkpoint finishes") &&
                  !second.SavedSoFar().on && !fs::exists(root / "none"),
              "a run that keeps no checkpoint makes no folder");
    }
    // ---- A run stopped before its first update wrote nothing: it leaves no folder of its own
    {
        g_script = {};
        Run run;
        g_script.before_step = [&run](int batch, int step) {
            if (batch == 1 && step == 3) run.Stop();
        };
        const Run::Storage storage{root / "nothing", {}};
        Check(Ends(run, PpoGraph(), storage, Run::State::Stopped, "a run is stopped before its first update") &&
                  !run.Trained() && run.SavedSoFar().run_folder.empty() && fs::exists(storage.checkpoints) &&
                  fs::is_empty(storage.checkpoints),
              "a run stopped before its first update leaves no folder of its own");
        const Run::Saved saved = run.SavedSoFar();
        Check(saved.on && saved.folder.empty() && saved.error.empty() && saved.steps == 0,
              "and still says that it was to write checkpoints, with none written");
    }
    // ---- A run that will write checkpoints says so from its start, before its folder is made
    {
        g_script = {};
        Run run;
        const bool started = Starts(run, PpoGraph(), {root / "from-the-start", {}}, "the run to ask at its start starts");
        const bool on = run.SavedSoFar().on;
        run.StopAndWait();
        Check(started && on, "a run that will write checkpoints says so from its start");
    }
    // ---- Only at the end: one checkpoint, none while it trains; Save now makes one at the next update
    {
        g_script = {};
        Run run;
        auto seen = std::make_shared<std::vector<int64_t>>();
        auto asked = std::make_shared<std::vector<bool>>();
        g_script.before_step = [&run, seen, asked](int batch, int step) {
            LetItWrite(run, batch, step);
            if (batch != 1 || step % 16 != 1 || step == 1) return;
            if (step == 49) run.SaveNow();  // the fourth rollout: update 4 is the next
            seen->push_back(run.SavedSoFar().steps);
            asked->push_back(run.SavedSoFar().asked);
        };
        const Run::Storage storage{root / "asked", {}};
        Ends(run, PpoGraph(), storage, Run::State::Finished, "the run with Save now finishes");
        Check(*seen == std::vector<int64_t>{0, 0, 0, 512, 512, 512, 512, 512, 512},
              "without an interval nothing is written while it trains, but what Save now asks for, at the next update");
        Check(*asked == std::vector<bool>{false, false, true, false, false, false, false, false, false},
              "the run says that a checkpoint was asked for until the update that writes it");
        const auto checkpoints = ListRunCheckpoints(run.SavedSoFar().run_folder);
        Check(checkpoints.size() == 2 && checkpoints[0].steps == 1280 && checkpoints[1].steps == 512 &&
                  run.SavedSoFar().steps == 1280 && checkpoints[0].ended == "finished",
              "and its end writes the last one");
    }
    // ---- An interval: a checkpoint at each update that is due, the newest three kept
    {
        g_script = {};
        Run run;
        auto seen = std::make_shared<std::vector<int64_t>>();
        g_script.before_step = [&run, seen](int batch, int step) {
            LetItWrite(run, batch, step);
            if (batch == 1 && step % 16 == 1 && step != 1) seen->push_back(run.SavedSoFar().steps);
        };
        Graph often = PpoGraph();
        often.config->keeping.save_every_seconds = 1e-6;
        often.config->keeping.keep = 3;
        const Run::Storage storage{root / "often", {}};
        Ends(run, often, storage, Run::State::Finished, "the run with an interval finishes");
        Check(*seen == std::vector<int64_t>{128, 256, 384, 512, 640, 768, 896, 1024, 1152},
              "with an interval a checkpoint is written at each update that is due");
        const auto checkpoints = ListRunCheckpoints(run.SavedSoFar().run_folder);
        Check(checkpoints.size() == 3 && checkpoints[0].steps == 1280 && checkpoints[1].steps == 1152 &&
                  checkpoints[2].steps == 1024,
              "and the newest three are kept");
        if (!checkpoints.empty()) {
            std::string why_not;
            const auto best = LoadTrainedPolicy(checkpoints[0].folder / "best" / "policy.cyxmodel", why_not);
            const auto last = LoadTrainedPolicy(checkpoints[0].folder / "model" / "policy.cyxmodel", why_not);
            Check(checkpoints[0].best_update > 0 && best && best->optimizers.empty() && last && !last->optimizers.empty(),
                  "a best policy copied at an update that was also written holds no optimizer; the checkpoint's policy does " +
                      why_not);
        }
        // A long interval: none is due in a run this short
        g_script = {};
        Run slow;
        auto slow_seen = std::make_shared<std::vector<int64_t>>();
        g_script.before_step = [&slow, slow_seen](int batch, int step) {
            if (batch == 1 && step % 16 == 1 && step != 1) slow_seen->push_back(slow.SavedSoFar().steps);
        };
        often.config->keeping.save_every_seconds = 3600.0;
        Check(Ends(slow, often, {root / "slow", {}}, Run::State::Finished, "the run with a long interval finishes") &&
                  *slow_seen == std::vector<int64_t>(9, 0) && ListRunCheckpoints(slow.SavedSoFar().run_folder).size() == 1,
              "an interval that has not passed writes none");
    }
    // ---- A run that ends on a gradient that is not a number keeps its last good update, on disk
    // too, and the best policy it had
    {
        g_script = {};
        g_script.pay = [](int batch, int step, int copy) {
            // Infinite from the ninth rollout on; before it the mean return is highest after update 6
            return batch == 1 && step > 128 ? std::numeric_limits<float>::infinity() : RisesThenFalls(batch, step, copy);
        };
        Run run;
        const Run::Storage storage{root / "nan", {}};
        const bool failed = Ends(run, PpoGraph(), storage, Run::State::Failed, "the run ends on that gradient");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(failed && Reports(run.Trained()) == 8 && runs.size() == 1 && runs[0].ended == "failed" &&
                  runs[0].update == 8 && runs[0].steps == 1024 && !runs[0].training && run.SavedSoFar().steps == 1024,
              "a run that ends on a gradient that is not a number keeps its last good update, and its folder says it failed");
        Check(run.BestSoFar().update == 6 && runs.size() == 1 && runs[0].best_update == 6 && run.KeepBest(true) &&
                  Reports(run.Trained()) == 6 && run.KeepBest(false) && Reports(run.Trained()) == 8,
              "and the best policy it had, to take");
    }
    // ---- A run whose environment fails a step ends there with its last update: the policy stays to
    // play and save, its folder holds it though no checkpoint was due, and a run goes on from it
    {
        g_script = {};
        g_script.fails_batch = 1;
        g_script.fails_at = 100;  // in its seventh rollout, after update 6
        Run run;
        Run::Storage storage{root / "closed", {}};
        const bool failed = Ends(run, PpoGraph(), storage, Run::State::Failed, "the run ends on the step its lanes fail");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(failed && Has(run.Message(), "The lane is closed.") && Reports(run.Trained()) == 6 && runs.size() == 1 &&
                  runs[0].ended == "failed" && runs[0].update == 6 && runs[0].steps == 768 && !runs[0].training &&
                  run.SavedSoFar().steps == 768 && run.SavedSoFar().error.empty(),
              "a run whose environment fails a step keeps its last update, on disk too, and its folder says it failed: " +
                  run.Message());
        storage.resume = run.SavedSoFar().run_folder;
        g_script = {};
        Run goes_on;
        const bool finished = Ends(goes_on, PpoGraph(), storage, Run::State::Finished, "a run goes on from it to its end");
        Check(finished && goes_on.Resumed().resumed && goes_on.Resumed().steps == 768 && Reports(goes_on.Trained()) == 10,
              "and a run goes on from that update to its end");
    }
    // ---- So does a SAC run: it reports where it is, as at a Stop, and ends with its networks as they
    // were before that step
    {
        g_script = {};
        g_script.fails_batch = 1;
        g_script.fails_at = 53;  // after 104 steps: it reported at 30, 60 and 90, and reports where it ended
        Run run;
        const Run::Storage storage{root / "closed-sac", {}};
        const bool failed = Ends(run, OffPolicyGraph(NodeType::SAC), storage, Run::State::Failed,
                                 "the SAC run ends on the step its lanes fail");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(failed && Has(run.Message(), "The lane is closed.") && Reports(run.Trained()) == 4 && runs.size() == 1 &&
                  runs[0].ended == "failed" && runs[0].update == 4 && runs[0].steps == 104 && !runs[0].same_copies &&
                  run.SavedSoFar().steps == 104,
              "a SAC run whose environment fails a step keeps its policy as it was before that step, on disk too: " +
                  run.Message());
    }
    // ---- A run that goes on and cannot start (its lanes refuse their copies back, and the reset that
    // follows gives a number that is not finite) leaves the folder as the run before left it: that one is
    // still a run that was stopped, and the next one takes its copies back
    {
        const Graph sac = OffPolicyGraph(NodeType::SAC, false, kLaneKept);
        Run::Storage storage{root / "cannot-start", {}};
        g_script = {};
        Run first;
        g_script.before_step = [&first](int batch, int step) {
            if (batch == 1 && step == 100) first.Stop();
        };
        const bool stopped = Ends(first, sac, storage, Run::State::Stopped, "the run to go on with is stopped");
        storage.resume = first.SavedSoFar().run_folder;
        g_script = {};
        g_script.refuses_copies = true;
        g_script.stretch = [](int, int step) { return step == 0 ? std::numeric_limits<float>::infinity() : 1.0f; };
        Run cannot;
        const bool ended = Ends(cannot, sac, storage, Run::State::Failed, "the run that goes on ends before its first step");
        const auto after = ListCheckpointedRuns(storage.checkpoints);
        Check(stopped && ended && after.size() == 1 && after[0].ended == "stopped" && after[0].steps == 200 &&
                  after[0].same_copies,
              "a run that goes on and ends before its first step leaves the folder as it was: the run before is "
              "still one that was stopped (it says: " + (after.empty() ? std::string("no run") : after[0].ended) + ")");
        g_script = {};
        Run goes_on;
        const bool finished = Ends(goes_on, sac, storage, Run::State::Finished, "the next run goes on to its end");
        Check(finished && goes_on.Resumed().same_copies && g_script.restored == 1,
              "and the next one takes its copies back " + goes_on.Resumed().copies_note);
    }
    // ---- Lanes that fail to save their copies are asked once: the run trains to its end, and its
    // checkpoint holds no copies
    {
        g_script = {};
        g_script.fails_saving = true;
        Run run;
        const Run::Storage storage{root / "no-copies", {}};
        const bool finished = Ends(run, PpoGraph(1280, 64, kLaneKept), storage, Run::State::Finished,
                                   "a run whose lanes fail to save their copies finishes");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(finished && g_script.saves == 1 && runs.size() == 1 && runs[0].steps == 1280 && !runs[0].same_copies,
              "lanes that fail to save their copies are asked once, and the run's checkpoint holds none (asked " +
                  std::to_string(g_script.saves) + " times)");
    }
    // ---- The checkpoint before the last one is removed by hand. The last one needs its replay files:
    // it is not written, the writer asks for the whole buffer, and the run's end brings it at once
    {
        g_script = {};
        Run run;
        g_script.before_step = [&run](int batch, int step) {
            if (batch != 1) return;
            if (step == 100) run.SaveNow();  // written at the next report, after 210 steps
            if (step == 112) {               // it is written: it goes
                while (run.SavedSoFar().saving || run.SavedSoFar().asked) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                const fs::path checkpoint = run.SavedSoFar().folder;
                std::error_code ec;
                if (!checkpoint.empty()) fs::remove_all(checkpoint, ec);
            }
        };
        const Run::Storage storage{root / "gone-before", {}};
        const bool finished = Ends(run, OffPolicyGraph(NodeType::SAC), storage, Run::State::Finished,
                                   "the run whose checkpoint was removed finishes");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        const Run::Saved saved = run.SavedSoFar();
        OpenedRunCheckpoint opened;
        std::string why;
        Check(finished && runs.size() == 1 && runs[0].steps == 240 && runs[0].ended == "finished" && saved.steps == 240 &&
                  saved.error.empty() && OpenRunCheckpoint(runs[0].folder, opened, why),
              "a last checkpoint whose checkpoint before was removed is written whole at the second try: " + saved.error +
                  " " + why);
    }
    // ---- A SAC run whose environment pays a reward that is not finite ends there with its networks as
    // they were before that step: its policy stays, its folder holds it, and a run goes on from it
    {
        g_script = {};
        // The 53rd step of its two lanes, after 104 steps: it reported at 30, 60 and 90, and reports where it ended
        g_script.pay = [](int batch, int step, int) {
            return batch == 1 && step == 53 ? std::numeric_limits<float>::infinity() : 1.0f;
        };
        const Graph sac = OffPolicyGraph(NodeType::SAC);
        Run run;
        Run::Storage storage{root / "bad-reward", {}};
        const bool failed = Ends(run, sac, storage, Run::State::Failed, "the run ends on that reward");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(failed && Has(run.Message(), "Lane: copy 0's reward is infinite after 104 steps") &&
                  Reports(run.Trained()) == 4 && runs.size() == 1 && runs[0].ended == "failed" && runs[0].update == 4 &&
                  runs[0].steps == 104 && !runs[0].training && run.SavedSoFar().steps == 104,
              "a SAC run that ends on a reward that is not finite keeps its policy as it was before that step, on disk "
              "too, and its folder says it failed: " + run.Message());
        // A run that goes on from it starts new episodes, with a reset. A reset whose numbers are not
        // finite ends that run before a step, and the folder stays as it was
        storage.resume = run.SavedSoFar().run_folder;
        {
            g_script = {};
            g_script.stretch = [](int, int step) { return step == 0 ? std::numeric_limits<float>::infinity() : 1.0f; };
            Run bad_start;
            const bool ended = Ends(bad_start, sac, storage, Run::State::Failed, "the run that goes on ends at its reset");
            const auto after = ListCheckpointedRuns(storage.checkpoints);
            std::string listed;
            for (const auto& r : after)
                listed += " [" + r.ended + ", update " + std::to_string(r.update) + ", " + std::to_string(r.steps) + " steps]";
            Check(ended && Has(bad_start.Message(), "Lane: copy 0's observation[") &&
                      Has(bad_start.Message(), " at the reset the run goes on with") && !bad_start.Trained() &&
                      after.size() == 1 && after[0].update == 4 && after[0].steps == 104,
                  "a run that goes on with new episodes ends at a reset whose numbers are not finite, and leaves the "
                  "folder as it was: " + bad_start.Message() + listed);
        }
        g_script = {};
        Run goes_on;
        const bool finished = Ends(goes_on, sac, storage, Run::State::Finished, "a run goes on from it to its end");
        const Run::ResumedFrom from = goes_on.Resumed();
        Check(finished && from.resumed && from.steps == 104 && !from.same_copies && Reports(goes_on.Trained()) > 4,
              "and a run goes on from that step to its end, with new episodes " + from.note);
    }
    // ---- A TD3 run whose learning rate blows its weights up, once it learns (after its first report),
    // ends without a second one and leaves no policy of its own. Its folder holds what it wrote at its
    // first report; a run that wrote at none leaves no folder (nothing is written from such weights).
    for (const bool writes : {true, false}) {
        g_script = {};
        Graph td3 = OffPolicyGraph(NodeType::TD3);
        td3.config->td3.learning_rate = 1e30f;
        if (writes) td3.config->keeping.save_every_seconds = 1e-6;  // a checkpoint at every report it can write
        Run run;
        const Run::Storage storage{root / (writes ? "weights" : "weights-unsaved"), {}};
        const bool failed = Ends(run, td3, storage, Run::State::Failed, "the run ends on its weights");
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        const bool kept = writes ? runs.size() == 1 && runs[0].ended == "failed" && runs[0].update == 1 &&
                                       runs[0].steps == 30 && run.SavedSoFar().steps == 30
                                 : runs.empty() && run.SavedSoFar().steps == 0;
        Check(failed && Has(run.Message(), "The networks became NaN/inf after report 1 (") && !run.Trained() && kept,
              std::string("a TD3 run whose weights are no longer finite ends without another report: nothing after its "
                          "last one is kept, in memory or on disk (") +
                  (writes ? "a checkpoint at each report" : "no checkpoint at a report") + "): " + run.Message());
    }
    // ---- A SAC run whose observations become too large for its networks, finite as they are, after it
    // has learned and reported twice: its weights blow up, and it ends without a third report. It wrote
    // at no report, so nothing of it is on disk; and the networks it has are not left as a policy.
    {
        g_script = {};
        g_script.stretch = [](int batch, int step) { return batch == 1 && step > 30 ? 1e30f : 1.0f; };
        const Graph sac = OffPolicyGraph(NodeType::SAC);
        Run run;
        const Run::Storage storage{root / "too-large", {}};
        const bool failed = Ends(run, sac, storage, Run::State::Failed, "the run ends on its weights");
        Check(failed && Has(run.Message(), "The networks became NaN/inf after report 2 (") && !run.Trained() &&
                  ListCheckpointedRuns(storage.checkpoints).empty() && run.SavedSoFar().steps == 0,
              "a SAC run whose weights are no longer finite after reports with gradient steps leaves no policy of "
              "its own and writes nothing at its end: " + run.Message());
    }
    // ---- A pause is not time trained
    {
        g_script = {};
        Run run;
        Gate gate;
        g_script.before_step = [&gate](int batch, int step) {
            if (batch == 1 && step == 40) gate.Reach();
        };
        const auto start = std::chrono::steady_clock::now();
        Starts(run, PpoGraph(), {}, "the run to pause starts");
        gate.WaitUntilReached();
        run.Pause();
        const double at_pause = run.Seconds();
        gate.Open();
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        const double still = run.Seconds();
        run.Resume();
        while (run.Active()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        Check(run.GetState() == Run::State::Finished && at_pause > 0.0 && still == at_pause && run.Seconds() > still &&
                  run.Seconds() < wall - 0.55,
              "the time a run is paused is not time it trains (" + std::to_string(run.Seconds()) + " s of " +
                  std::to_string(wall) + " s)");
    }
}

// ---------------------------------------------------------------- what is refused, and files that are not whole

void CheckRefusalsAndFiles(const fs::path& root) {
    const Graph g = PpoGraph();
    Graph often = PpoGraph();
    often.config->keeping.save_every_seconds = 1e-6;

    // ---- A run that trains: listed as training, and no other run goes on from it
    fs::path run_folder;
    {
        g_script = {};
        Run run;
        Gate gate;
        g_script.before_step = [&run, &gate](int batch, int step) {
            LetItWrite(run, batch, step);
            if (batch == 1 && step == 33) gate.Reach();  // the third rollout: update 2 is written
        };
        const Run::Storage storage{root / "busy", {}};
        Starts(run, often, storage, "the run to look at starts");
        gate.WaitUntilReached();
        run_folder = run.SavedSoFar().run_folder;
        const auto runs = ListCheckpointedRuns(storage.checkpoints);
        Check(runs.size() == 1 && runs[0].training && runs[0].ended.empty() && runs[0].steps == 256,
              "a run that trains is listed as training, with its last checkpoint");
        Run other;
        Refused(other, g, {storage.checkpoints, run_folder}, {"training now"}, "no other run goes on from it");
        Check(other.GetState() == Run::State::Idle, "and that one has not started");
        gate.Open();
        while (run.Active()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto after = ListCheckpointedRuns(storage.checkpoints);
        Check(run.GetState() == Run::State::Finished && after.size() == 1 && !after[0].training &&
                  after[0].ended == "finished",
              "once it has ended its folder is free and says how it ended");
    }
    // ---- What Start refuses, in words
    {
        Run run;
        const Run::Storage finished{root / "busy", run_folder};
        Refused(run, g, finished, {"trained all its steps", "Raise Total steps on the PPO node"},
                "a run that trained all its steps does not go on");
        Refused(run, PpoGraph(1280, 32), finished, {"not the one this run was trained with", "batch_size", "64", "32"},
                "nor one whose graph has changed, which is named");
        fs::create_directories(root / "empty");
        Refused(run, g, {root / "busy", root / "empty"}, {"holds no checkpoint"}, "nor from a folder without a checkpoint");
        Check(ListCheckpointedRuns(root / "busy").front().ended == "finished" && run.GetState() == Run::State::Idle,
              "a refused start leaves the run's folder as it was");
        // More steps: it goes on, with the settings a run may change
        Graph longer = PpoGraph(1536);
        longer.config->keeping.keep = 5;
        g_script = {};
        Check(Ends(run, longer, finished, Run::State::Finished, "with more total steps the finished run goes on") &&
                  Reports(run.Trained()) == 12 && run.Trained()->steps == 1536 && run.Resumed().steps == 1280,
              "from where it ended, to the new total");
        const auto checkpoints = ListRunCheckpoints(run_folder);
        Check(checkpoints.size() == 3 && checkpoints[0].steps == 1536 && checkpoints[0].total_steps == 1536,
              "and keeps what it had (the two of the first part, and its own)");
    }
    // ---- A newest checkpoint with a changed byte, and a write that was cut: the one before is used, and said
    {
        g_script = {};
        Run run;
        g_script.before_step = [&run](int batch, int step) {
            LetItWrite(run, batch, step);
            if (batch == 1 && step == 85) run.Stop();  // in the sixth rollout: as update 5 left it
        };
        Run::Storage storage{root / "changed", {}};
        Ends(run, often, storage, Run::State::Stopped, "the run to damage is stopped");
        run_folder = run.SavedSoFar().run_folder;
        auto checkpoints = ListRunCheckpoints(run_folder);
        Check(checkpoints.size() == 2 && checkpoints[0].steps == 640 && checkpoints[1].steps == 512,
              "it left the checkpoints of its last two updates");
        const fs::path newest = run_folder / RunCheckpointName(640);
        {
            std::fstream file(newest / "model" / "policy.cyxmodel", std::ios::in | std::ios::out | std::ios::binary);
            file.seekg(100);
            char byte = 0;
            file.read(&byte, 1);
            byte = static_cast<char>(byte ^ 0x40);
            file.seekp(100);
            file.write(&byte, 1);
        }
        const fs::path cut = run_folder / RunCheckpointName(704);  // a write the power cut: no manifest
        fs::create_directories(cut / "model");
        std::ofstream(cut / "model" / "policy.cyxmodel") << "half";

        // That checkpoint alone: the run fails, and the folder stays as it was
        g_script = {};
        Run only;
        storage.resume = newest;
        Starts(only, g, storage, "a start from the changed checkpoint is taken");
        while (only.Active()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        Check(only.GetState() == Run::State::Failed && Has(only.Message(), "No checkpoint of this run can be used") &&
                  Has(only.Message(), "policy.cyxmodel") && g_script.batches == 0,
              "from the changed checkpoint alone the run fails before it makes anything: " + only.Message());
        Check(ListCheckpointedRuns(storage.checkpoints).front().ended == "stopped" && fs::exists(cut) &&
                  !ListCheckpointedRuns(storage.checkpoints).front().training,
              "and the run's folder is as it was, and free");

        // The run's folder, but no lanes to train on: the run trained nothing, so the folder stays the stopped run's
        g_script = {};
        g_script.no_lanes = true;
        Run no_lanes;
        storage.resume = run_folder;
        const bool no_lanes_failed =
            Ends(no_lanes, g, storage, Run::State::Failed, "a run that goes on without lanes to train on fails");
        Check(no_lanes_failed && Has(no_lanes.Message(), "No lane is free") && no_lanes.Resumed().steps == 512 &&
                  ListCheckpointedRuns(storage.checkpoints).front().ended == "stopped" &&
                  !ListCheckpointedRuns(storage.checkpoints).front().training && fs::exists(newest / "manifest.json") &&
                  fs::exists(cut),
              "and leaves the folder as the stopped run left it");

        // The run's folder: the checkpoint before is used
        g_script = {};
        Run goes_on;
        g_script.before_step = [&goes_on](int batch, int step) { LetItWrite(goes_on, batch, step); };
        Graph keeps_all = PpoGraph();
        keeps_all.config->keeping = {1e-6, 10, 0};
        storage.resume = run_folder;
        Ends(goes_on, keeps_all, storage, Run::State::Finished, "from its folder the run goes on");
        const Run::ResumedFrom from = goes_on.Resumed();
        Check(from.resumed && from.steps == 512 && from.update == 4 && Has(from.note, Name(newest)) &&
                  Has(from.note, "policy.cyxmodel"),
              "from the checkpoint before, and it says why: " + from.note);
        OpenedRunCheckpoint again;
        std::string why;
        const bool whole = OpenRunCheckpoint(newest, again, why);
        Check(fs::exists(run_folder / ("older-" + Name(newest))) && !fs::exists(cut) && whole && again.info.update == 5 &&
                  Reports(goes_on.Trained()) == 10 && ListRunCheckpoints(run_folder).size() == 7,
              "the changed one is set aside, the cut one is gone, and the run wrote those steps again " + why);
    }
}

// ---------------------------------------------------------------- the best policy

// The best policy against the last one at the end of a run whose best is update 6 and whose last is
// update 10. `at_end`: what a step pays a copy of the batch the best one plays (2) and of the one the last plays (3).
Run::BestOrLast CompareWith(Run& run, const fs::path& folder,
                            const std::function<float(int batch, int step, int copy)>& at_end,
                            const std::function<void(int batch, int step)>& before_step = {}) {
    g_script = {};
    g_script.pay = [at_end](int batch, int step, int copy) {
        return batch == 1 ? RisesThenFalls(batch, step, copy) : at_end(batch, step, copy);
    };
    g_script.action_part = NoActionPart;
    g_script.before_step = before_step;
    Graph g = PpoGraph();
    g.config->keeping.compare_starts = 20;
    Ends(run, g, {folder, {}}, Run::State::Finished, "the run with a comparison finishes");
    return run.Compared();
}

// Every step pays the best policy `best_pays` and the last one `last_pays`
Run::BestOrLast Compare(Run& run, const fs::path& folder, float best_pays, float last_pays,
                        const std::function<void(int batch, int step)>& before_step = {}) {
    return CompareWith(
        run, folder, [best_pays, last_pays](int batch, int, int) { return batch == 2 ? best_pays : last_pays; }, before_step);
}

// A start pays once, at its first step: the best policy 2 on `better` of the twenty starts and 1 on
// the others, the last policy 1 on all
Run::BestOrLast CompareOnSome(Run& run, int better) {
    return CompareWith(run, {}, [better](int batch, int step, int copy) {
        return step != 1 ? 0.0f : batch == 2 && copy < better ? 2.0f : 1.0f;
    });
}

void CheckBestPolicy(const fs::path& root) {
    // ---- Kept while it trains, written, and gone on with
    fs::path run_folder;
    {
        g_script = {};
        g_script.pay = RisesThenFalls;
        Run run;
        auto seen = std::make_shared<std::vector<int>>();
        g_script.before_step = [&run, seen](int batch, int step) {
            if (batch == 1 && step % 16 == 1 && step != 1) seen->push_back(run.BestSoFar().update);
            if (batch == 1 && step == 133) run.Stop();  // in the ninth rollout: as update 8 left it
        };
        const Run::Storage storage{root / "best", {}};
        Graph compares = PpoGraph();
        compares.config->keeping.compare_starts = 20;
        Ends(run, compares, storage, Run::State::Stopped, "the run with a best policy is stopped");
        const Run::Best best = run.BestSoFar();
        // A mean over fewer than 100 episodes is none: the first updates have no best
        Check(seen->size() == 8 && seen->front() == 0 && seen->back() == 6 && best.update == 6 && best.steps == 768 &&
                  std::isfinite(best.mean_return),
              "the best policy is the one of the highest mean return over 100 episodes: update " +
                  std::to_string(best.update) + ", " + std::to_string(best.mean_return));
        bool rose = true;
        for (size_t i = 1; i < seen->size(); ++i) rose = rose && (*seen)[i] >= (*seen)[i - 1];
        Check(rose && Reports(run.Trained()) == 8 && run.Compared().state == Compared::None && g_script.batches == 1,
              "it only moves to a later update, and a stopped run compares nothing");
        run_folder = run.SavedSoFar().run_folder;
        const auto checkpoints = ListRunCheckpoints(run_folder);
        Check(checkpoints.size() == 1 && checkpoints[0].best_update == 6 && checkpoints[0].best_mean_return == best.mean_return,
              "the checkpoint says which one it holds");
        std::string error;
        const auto file = LoadTrainedPolicy(checkpoints[0].folder / "best" / "policy.cyxmodel", error);
        Check(file && file->updates.size() == 6 && file->steps == 768 && file->optimizers.empty() &&
                  PolicyActions(*file, {0.5f, 0.5f}, 1, true, 0).size() == 1,
              "its file is a policy to play, with the run up to its update and no optimizer: " + error);
        // The stopped run gives the last policy, and the best one when asked
        const auto last = run.Trained();
        Check(run.KeepBest(true) && run.Trained() != last && Reports(run.Trained()) == 6 && run.Trained()->steps == 768 &&
                  run.Compared().keeps_best && NumbersDiffer(*run.Trained(), *last) != "" &&
                  PolicyActions(*run.Trained(), {0.5f, 0.5f}, 1, true, 0).size() == 1,
              "the stopped run gives its best policy when asked");
        Check(file && NumbersDiffer(*run.Trained(), *file, false).empty(),
              "which is the one in the file " + (file ? NumbersDiffer(*run.Trained(), *file, false) : std::string()));
        Check(run.KeepBest(false) && run.Trained() == last, "and its last one again");

        // It goes on: the best so far stays the one to beat
        g_script = {};
        g_script.pay = [](int, int, int) { return 0.3f; };
        Run goes_on;
        auto first_seen = std::make_shared<int>(-1);
        g_script.before_step = [&goes_on, first_seen](int batch, int step) {
            if (batch == 1 && step == 1) *first_seen = goes_on.BestSoFar().update;
        };
        Check(Ends(goes_on, PpoGraph(), {root / "best", run_folder}, Run::State::Finished, "that run goes on to its end") &&
                  *first_seen == 6 && goes_on.BestSoFar().update == 6 &&
                  goes_on.BestSoFar().mean_return == best.mean_return && goes_on.Resumed().note.empty(),
              "a run that goes on keeps the best policy it had");
        Check(goes_on.KeepBest(true) && Reports(goes_on.Trained()) == 6 && goes_on.Trained()->steps == 768 &&
                  ListRunCheckpoints(run_folder).front().best_update == 6,
              "and gives and writes it");

        // Its file gone: the next best one is of the part that goes on
        g_script = {};
        g_script.pay = [](int, int, int) { return 0.3f; };
        Run stopped_again;
        g_script.before_step = [&stopped_again](int batch, int step) {
            if (batch == 1 && step == 5) stopped_again.Stop();
        };
        Graph longer = PpoGraph(1536);
        Ends(stopped_again, longer, {root / "best", run_folder}, Run::State::Stopped, "the longer run is stopped");
        const Run::Saved kept = stopped_again.SavedSoFar();
        Check(kept.error.empty() && kept.steps == 1280 && ListRunCheckpoints(run_folder).front().steps == 1280 &&
                  ListCheckpointedRuns(root / "best").front().ended == "stopped",
              "stopped before it trained further, it keeps the checkpoint it went on from " + kept.error);
        fs::remove(ListRunCheckpoints(run_folder).front().folder / "best" / "policy.cyxmodel");
        g_script = {};
        g_script.pay = [](int, int, int) { return 0.3f; };
        Run without;
        auto without_first = std::make_shared<int>(-1);
        g_script.before_step = [&without, without_first](int batch, int step) {
            if (batch == 1 && step == 1) *without_first = without.BestSoFar().update;
        };
        const bool went_on = Ends(without, longer, {root / "best", run_folder}, Run::State::Finished,
                                  "without the best policy's file the run goes on");
        Check(went_on && *without_first == 0 && without.BestSoFar().update > 10 &&
                  Has(without.Resumed().note, "best policy"),
              "and says so: " + without.Resumed().note);
    }

    // ---- The best one against the last one at the run's end
    {
        // The best one makes twice the last one's on every start: it is kept
        Run run;
        auto during = std::make_shared<std::string>();
        const auto look = [&run, during, &root](int batch, int step) {
            if (batch != 2 || step != 1) return;
            const auto runs = ListCheckpointedRuns(root / "wins");
            const Run::BestOrLast now = run.Compared();
            if (!run.Comparing() || !run.Active() || run.Trained() || now.state != Compared::Playing || now.total != 40 ||
                now.played != 0 || now.best.update != 6 || now.last.update != 10)
                *during = "the run does not say that it compares";
            else if (run.Policies().two)
                *during = "the run offers its two policies before it has compared them";
            else if (run.SavedSoFar().asked)
                *during = "the run says a checkpoint was asked for, and none was";
            else if (g_live.load() != 1)
                *during = "the lanes it trained on are still there while it compares";
            else if (runs.size() != 1 || runs[0].ended != "finished" || runs[0].training)
                *during = "the run's folder is not closed while it compares";
            else
                *during = "ok";
        };
        const Run::BestOrLast wins = Compare(run, root / "wins", 2.0f, 1.0f, look);
        Check(*during == "ok",
              "while it compares the run says so, its folder has ended and the lanes it trained on are gone: " + *during);
        Check(g_script.seeds.size() == 3 && g_script.seeds[1] == g_script.seeds[2] && g_script.seeds[1] != g_script.seeds[0],
              "the two play starts of their own: the same for both, and not the ones the training began with");
        // Twenty starts: five each of 3, 4, 5 and 6 steps
        Check(wins.state == Compared::Done && wins.played == 40 && wins.total == 40 && wins.difference.starts == 20 &&
                  Near(wins.best.mean, 9.0) && Near(wins.last.mean, 4.5) && Near(wins.difference.mean, -4.5) &&
                  Near(wins.best.lowest, 6.0) && Near(wins.best.quarter, 7.5) && Near(wins.best.median, 9.0) &&
                  Near(wins.best.three_quarters, 10.5) && Near(wins.best.highest, 12.0) && Near(wins.last.median, 4.5) &&
                  wins.best.update == 6 && wins.best.steps == 768 && wins.last.update == 10 && wins.last.steps == 1280,
              "both play the same 20 starts: what each made, with its quartiles, and the difference start by start (" +
                  std::to_string(wins.best.mean) + ", " + std::to_string(wins.last.mean) + ", " +
                  std::to_string(wins.difference.mean) + ")");
        // The run's folder says which one was kept, for a later session
        const auto kept = [&root](const char* folder) {
            const auto runs = ListCheckpointedRuns(root / folder);
            return runs.size() == 1 ? runs[0].kept : std::string("not one run");
        };
        Check(!wins.within_chance && wins.keeps_best && !run.Comparing() && Reports(run.Trained()) == 6 &&
                  run.Trained()->steps == 768 && kept("wins") == "best",
              "the best policy did better than chance allows: it is the one the run gives, and its folder says so (" +
                  kept("wins") + ")");
        const auto best = run.Trained();
        // The two as the training saw them, for the screen that offers the choice
        const Run::TwoPolicies both = run.Policies();
        Check(both.two && both.keeps_best && both.best.update == 6 && both.best.steps == 768 && both.last.update == 10 &&
                  both.last.steps == 1280 && both.best.mean_return > both.last.mean_return,
              "after the run it names its two policies: where each was and its mean return in training (" +
                  std::to_string(both.best.mean_return) + " at update " + std::to_string(both.best.update) + ", " +
                  std::to_string(both.last.mean_return) + " at update " + std::to_string(both.last.update) + ")");
        const bool follows = run.KeepBest(false) && Reports(run.Trained()) == 10 && !run.Compared().keeps_best &&
                             !run.Policies().keeps_best && kept("wins") == "last" && run.KeepBest(true) &&
                             run.Trained() == best && run.Compared().keeps_best && run.Policies().keeps_best &&
                             kept("wins") == "best";
        Check(follows, "and the user may take the last one, or the best one again: the folder follows (" + kept("wins") + ")");
        {
            // Both policies are files of the run's last checkpoint
            const auto runs = ListCheckpointedRuns(root / "wins");
            Check(runs.size() == 1 && fs::is_regular_file(rl::RunCheckpointPolicyFile(runs[0].folder)) &&
                      fs::is_regular_file(rl::RunCheckpointPolicyFile(runs[0].folder, true)) &&
                      rl::RunCheckpointPolicyFile(runs[0].folder, true) != rl::RunCheckpointPolicyFile(runs[0].folder),
                  "the checkpoint holds both policies as files");
        }

        // Both make the same: the last one, which has trained longer, is kept
        Run same;
        const Run::BestOrLast equal = Compare(same, root / "same", 1.0f, 1.0f);
        Check(equal.state == Compared::Done && Near(equal.difference.mean, 0.0) && equal.within_chance && !equal.keeps_best &&
                  Reports(same.Trained()) == 10 && kept("same") == "last" && same.KeepBest(true) &&
                  Reports(same.Trained()) == 6 && kept("same") == "best",
              "a difference within chance keeps the last policy; the best one can still be taken (" + kept("same") + ")");

        // The last one makes more: it is kept
        Run later;
        const Run::BestOrLast loses = Compare(later, root / "loses", 1.0f, 2.0f);
        Check(loses.state == Compared::Done && Near(loses.difference.mean, 4.5) && !loses.within_chance &&
                  !loses.keeps_best && Reports(later.Trained()) == 10,
              "a last policy that did better is kept (" + std::to_string(loses.difference.mean) + ")");

        // The best one makes 1 more on three of the twenty starts: 1.8 standard errors of the
        // difference, which is within chance. On four of them: 2.2, which is not.
        const auto errors = [](const Run::BestOrLast& c) {
            return std::abs(c.difference.mean) / (c.difference.deviation / std::sqrt(20.0));
        };
        Run three;
        const Run::BestOrLast on_three = CompareOnSome(three, 3);
        Check(on_three.state == Compared::Done && Near(on_three.difference.mean, -0.15) && errors(on_three) > 1.5 &&
                  errors(on_three) < 2.0 && on_three.within_chance && !on_three.keeps_best && Reports(three.Trained()) == 10,
              "a difference inside two standard errors is within chance, and the last policy is kept (" +
                  std::to_string(errors(on_three)) + " standard errors)");
        Run four;
        const Run::BestOrLast on_four = CompareOnSome(four, 4);
        Check(on_four.state == Compared::Done && Near(on_four.difference.mean, -0.2) && errors(on_four) > 2.0 &&
                  errors(on_four) < 2.5 && !on_four.within_chance && on_four.keeps_best && Reports(four.Trained()) == 6,
              "one outside them is not, and the best policy is kept (" + std::to_string(errors(on_four)) +
                  " standard errors)");
    }
    // ---- A comparison that is ended, or fails: the last policy is kept, and the run has finished
    {
        Run skipped;
        const Run::BestOrLast skip = Compare(skipped, root / "skipped", 2.0f, 1.0f, [&skipped](int batch, int step) {
            if (batch == 2 && step == 2) skipped.SkipComparison();
        });
        const auto kept_in = [&root](const char* folder) { return ListCheckpointedRuns(root / folder).front().kept; };
        Check(skip.state == Compared::Skipped && !skip.keeps_best && skip.total == 40 && skip.played < 40 &&
                  Reports(skipped.Trained()) == 10 && kept_in("skipped") == "last" && skipped.KeepBest(true),
              "Skip ends the comparison and keeps the last policy");
        Run stopped;
        const Run::BestOrLast stop = Compare(stopped, root / "stopped", 2.0f, 1.0f, [&stopped](int batch, int step) {
            if (batch == 3 && step == 2) stopped.Stop();
        });
        Check(stop.state == Compared::Skipped && !stop.keeps_best && stop.played >= 20 && Reports(stopped.Trained()) == 10 &&
                  ListCheckpointedRuns(root / "stopped").front().ended == "finished",
              "Stop while it compares does the same: the run had finished");
        Run failed;
        g_script = {};
        g_script.pay = RisesThenFalls;
        g_script.fails_batch = 3;
        g_script.fails_at = 2;
        Graph g = PpoGraph();
        g.config->keeping.compare_starts = 20;
        Ends(failed, g, {}, Run::State::Finished, "the run whose comparison fails finishes");
        const Run::BestOrLast fail = failed.Compared();
        Check(fail.state == Compared::Failed && Has(fail.message, "The lane is closed") && !fail.keeps_best &&
                  Reports(failed.Trained()) == 10,
              "a comparison that fails keeps the last policy and says why: " + fail.message);
        // Skip asked while it trains is not kept for later
        Run early;
        const Run::BestOrLast not_skipped = Compare(early, root / "early", 2.0f, 1.0f, [&early](int batch, int step) {
            if (batch == 1 && step == 3) early.SkipComparison();
        });
        Check(not_skipped.state == Compared::Done && not_skipped.keeps_best, "Skip asked while the run trains skips nothing");
    }
    // ---- Nothing to compare: the last policy is the best one, or the run asks for none
    {
        g_script = {};
        g_script.pay = Rises;
        g_script.action_part = NoActionPart;
        Run run;
        Graph g = PpoGraph();
        g.config->keeping.compare_starts = 20;
        const auto kept = [&root](const char* folder) {
            const auto runs = ListCheckpointedRuns(root / folder);
            return runs.size() == 1 ? runs[0].ended + ":" + runs[0].kept : std::string("not one run");
        };
        const bool one = Ends(run, g, {root / "one", {}}, Run::State::Finished,
                              "the run whose last policy is its best one finishes") &&
                         run.BestSoFar().update == 10 && run.Compared().state == Compared::None && g_script.batches == 2 &&
                         run.Trained() && run.Trained()->training_world == "lane-fixture-v1" &&
                         run.Trained()->reference_json.find("initial_observation_sha256") != std::string::npos &&
                         !run.KeepBest(true) && Reports(run.Trained()) == 10 && !run.Policies().two &&
                         kept("one") == "finished:";
        Check(one, "a single policy records fixed starts without a best-versus-last decision (" +
                       kept("one") + ")");
        g_script = {};
        g_script.pay = RisesThenFalls;
        Run none;
        const bool two = Ends(none, PpoGraph(), {root / "two", {}}, Run::State::Finished,
                              "the run that asks for no comparison finishes") &&
                         none.BestSoFar().update == 6 && none.Compared().state == Compared::None && g_script.batches == 1 &&
                         Reports(none.Trained()) == 10 && none.Trained()->reference_json.empty() && kept("two") == "finished:last" && none.Policies().two &&
                         !none.Policies().keeps_best && none.Policies().best.update == 6 && none.KeepBest(true) &&
                         Reports(none.Trained()) == 6 && none.Policies().keeps_best && kept("two") == "finished:best";
        Check(two, "with no starts to compare on the last policy is kept, and the best one can be taken (" + kept("two") +
                       ")");
    }
    // ---- SAC: what the lanes pay while the actions are still random is not the learner's.
    // Its first 250 steps of two lanes are random and pay five times what the
    // later ones do: the fifth report has the highest mean over 100 episodes,
    // and the sixth is the first of a policy that learns.
    {
        g_script = {};
        g_script.pay = [](int, int step, int) { return step <= 250 ? 5.0f : 1.0f; };
        Graph sac = OffPolicyGraph(NodeType::SAC);
        sac.config->sac.total_timesteps = 800;
        sac.config->sac.learning_starts = 500;
        sac.config->sac.report_every = 100;
        Run run;
        auto seen = std::make_shared<std::vector<int>>();
        g_script.before_step = [&run, seen](int batch, int step) {
            if (batch == 1 && step % 50 == 1 && step != 1) seen->push_back(run.BestSoFar().update);
        };
        Ends(run, sac, {}, Run::State::Finished, "the SAC run finishes");
        const auto trained = run.Trained();
        Check(trained && trained->reports.size() == 8 && trained->reports[4].episodes >= 100 &&
                  trained->reports[4].mean_episode_return > trained->reports[5].mean_episode_return &&
                  !trained->reports[4].learning && trained->reports[5].learning,
              "the lanes paid most before the learner learned");
        Check(*seen == std::vector<int>{0, 0, 0, 0, 0, 6, 6} && run.BestSoFar().update == 6 && run.BestSoFar().steps == 600,
              "a learner's best policy is not one from before it learned (report " +
                  std::to_string(run.BestSoFar().update) + ")");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return EXIT_FAILURE;
    SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>&,
                              plugin::PluginEnvironmentInfo& info, std::string&) {
        plugin::PluginEnvironmentRegistry::Environment e;
        if (!plugin::PluginEnvironmentRegistry::Instance().Find(key, e)) return false;
        info = e.info;
        return true;
    });
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    SelectCpu();
    plugin::PluginEnvironments offered(&g_provider);
    const auto offer = plugin::PluginEnvironmentRegistry::Instance().Register(kPlugin, offered.Api(), nullptr);
    if (offer.listed != 3) {
        std::printf("FAIL the lanes are offered: %s\n", offer.words.c_str());
        return EXIT_FAILURE;
    }
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_rl_run_keeping_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    try {
        CheckLearnersGoOn(root);
        CheckSameEpisodes(root);
        CheckWhenItWrites(root);
        CheckRefusalsAndFiles(root);
        CheckBestPolicy(root);
    } catch (const std::exception& e) {
        Check(false, std::string("no check throws: ") + e.what());
    }
    g_script = {};
    plugin::PluginEnvironmentRegistry::Instance().RemoveByPlugin(kPlugin);
    fs::remove_all(root, ec);
    if (failures == 0) std::printf("test_rl_run_keeping: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
