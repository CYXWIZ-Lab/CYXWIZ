// The Engine's DQN (core/rl/dqn_trainer on the off-policy loop; TOFIX216
// DQN V3), headless:
// - DqnLearner replays four gradient steps and two target updates of a real
//   Stable-Baselines3 DQN (fixture dqn_step_sb3.json from
//   generate_dqn_step_fixture.py: the gradients' norm clipped, a target
//   moved halfway) and ends with SB3's weights, target weights and losses;
// - DqnTrainer learns a small task with a choice of actions (pick the side
//   an observation is on), epsilon falls as SB3's schedule says, the same
//   seed gives the same run, copies count as SB3 counts them, bad setups are
//   refused with the reason, and what a run leaves can be taken and copied;
// - with --cartpole it trains the built-in CartPole-v1 at RL Zoo's settings.
//
//   test_dqn_trainer [--cartpole]
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device.

#include "../src/core/executable_model.h"
#include "../src/core/rl/dqn_trainer.h"
#include "../src/core/rl/replay_buffer.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "computation_truth/test_device_selection.h"

#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/rl/dqn.h>
#include <cyxwiz/sequential.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using json = nlohmann::json;
using namespace cyxwiz;
using cyxwiz::plugin::EnvironmentBatch;
using cyxwiz::plugin::PluginEnvironmentRegistry;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

std::vector<float> Host(const Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

Tensor FromFixture(const json& f) {
    std::vector<size_t> shape = f.at("shape").get<std::vector<size_t>>();
    const std::vector<float> values = f.at("values").get<std::vector<float>>();
    if (shape.empty()) shape = {1};
    return Tensor(shape, values.data());
}

// Dense(in, hidden) - ReLU [- Dense(hidden, hidden) - ReLU] - Dense(hidden, out)
std::unique_ptr<IExecutableModel> Mlp(size_t in, size_t hidden, size_t out, int layers) {
    auto model = std::make_shared<SequentialModel>();
    size_t width = in;
    for (int i = 0; i < layers; ++i) {
        model->Add<LinearModule>(width, hidden);
        model->Add<ReLUModule>();
        width = hidden;
    }
    model->Add<LinearModule>(width, out);
    auto executable = std::make_unique<SequentialExecutableModel>(model);
    rl::InitializeLikeTorchLinear(*executable);
    return executable;
}

rl::DqnNetworks Networks(size_t obs, size_t choices, size_t hidden, int layers) {
    rl::DqnNetworks n;
    n.q = Mlp(obs, hidden, choices, layers);
    n.q_target = Mlp(obs, hidden, choices, layers);
    return n;
}

// ------------------------------------------------------- SB3 four steps

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" / "dqn_step_sb3.json";
    if (std::filesystem::exists(beside)) return beside;
    return CYXWIZ_DQN_STEP_FIXTURE;
}

void SetFrom(IExecutableModel& model, const json& weights, const std::string& prefix) {
    auto params = model.GetParameters();
    for (auto& [name, tensor] : params) {
        const auto it = weights.find(prefix + "." + name);
        if (it == weights.end()) {
            Check(false, "the fixture has " + prefix + "." + name);
            continue;
        }
        const Tensor t = FromFixture(*it);
        Check(t.Shape() == tensor.Shape(), prefix + "." + name + " has the network's shape");
        tensor = t;
    }
    model.SetParameters(params);
}

double Worst(IExecutableModel& model, const json& weights, const std::string& prefix) {
    double worst = 0.0;
    for (const auto& [name, tensor] : model.GetParameters()) {
        const auto want = weights.at(prefix + "." + name).at("values").get<std::vector<float>>();
        const auto got = Host(tensor);
        if (got.size() != want.size()) return 1e9;
        for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::abs(double(got[i]) - want[i]));
    }
    return worst;
}

void CheckSb3Steps(const char* argv0) {
    std::ifstream in(FixturePath(argv0));
    Check(in.good(), "dqn_step_sb3.json is readable");
    if (!in.good()) return;
    const json f = json::parse(in);
    const auto& s = f.at("settings");
    const size_t obs = s.at("observations"), choices = s.at("choices"), hidden = s.at("hidden");
    rl::DqnConfig config;
    config.learning_rate = s.at("learning_rate").get<float>();
    config.gamma = s.at("gamma").get<float>();
    config.tau = s.at("tau").get<float>();
    config.max_grad_norm = s.at("max_grad_norm").get<float>();
    rl::DqnNetworks networks = Networks(obs, choices, hidden, 1);
    SetFrom(*networks.q, f.at("before"), "q");
    rl::DqnLearner learner(std::move(networks), choices, config, 1);
    Check(Worst(*learner.Networks().q_target, f.at("before"), "target_q") == 0.0,
          "the target starts as the Q network's copy, as SB3's");
    const size_t calls = s.at("calls"), per_call = s.at("steps_per_call");
    for (size_t call = 0; call < calls; ++call) {
        double loss = 0.0;
        for (size_t k = 0; k < per_call; ++k) {
            const auto& b = f.at("batches")[call * per_call + k];
            rl::ReplayBuffer::Batch batch;
            batch.observations = FromFixture(b.at("observations"));
            batch.actions = FromFixture(b.at("actions"));
            batch.rewards = FromFixture(b.at("rewards"));
            batch.next_observations = FromFixture(b.at("next_observations"));
            batch.dones = FromFixture(b.at("dones"));
            loss += Host(learner.Step(batch).loss)[0];
        }
        learner.UpdateTarget();
        const double want = f.at("logged_loss")[call].get<double>();
        const double mean = loss / static_cast<double>(per_call);
        Check(std::abs(mean - want) <= 1e-5 * std::max(1.0, std::abs(want)),
              "SB3's logged loss of train call " + std::to_string(call + 1) + ": " + std::to_string(mean) + " vs " +
                  std::to_string(want));
    }
    Check(learner.Updates() == 4 && learner.TargetUpdates() == 2, "four gradient steps, two target updates");
    // Adam moves each weight by about the learning rate per step: a wrong
    // gradient, clip or target shows at the 1e-3 scale
    const double tolerance = 2e-6;
    const double q = Worst(*learner.Networks().q, f.at("after"), "q");
    const double target = Worst(*learner.Networks().q_target, f.at("after"), "target_q");
    Check(q <= tolerance, "after four steps the Q network matches SB3: largest difference " + std::to_string(q));
    Check(target <= tolerance, "after two target updates the target matches SB3: largest difference " +
                                   std::to_string(target));
    std::printf("SB3 four steps: losses %.8f %.8f, Q off by %.2g, target by %.2g (%s)\n",
                f.at("logged_loss")[0].get<double>(), f.at("logged_loss")[1].get<double>(), q, target,
                learner.NetworkPath().c_str());
}

// ------------------------------------------- A provider failure, by policy
// (TOFIX233 B) A CPU stub provider serves the fused MLP ops; its calls
// fail (the CPU route has no device queue). Under FallBack the learner drops
// its fused networks and steps on the layers; under Fail (a Strict run) the
// route error is not swallowed by that fallback: Step stops with it.
class FailingMlpProvider final : public INeuralNetworkProvider {
public:
    const char* ProviderId() const override { return "cyxwiz.test-dqn-stub"; }
    DeviceType Platform() const override { return DeviceType::CPU; }
    std::string Version() const override { return "cyxwiz.test-dqn-stub 0.0.1"; }
    NeuralCapability QueryCapability(const NeuralOpRequest& request) const override {
        NeuralCapability capability;
        // Not Adam: its own route error would stop a Strict step whatever the
        // fused networks' fallback did, and hide a swallowed one
        capability.supported = request.op == NeuralOp::MlpForward || request.op == NeuralOp::MlpBackward;
        return capability;
    }
    NeuralResourceEstimate EstimateResources(const NeuralOpRequest&) const override { return {}; }
    NeuralOpStatus Execute(const NeuralOpRequest&, NeuralOpBuffers&) override { return {}; }
};

rl::ReplayBuffer::Batch SmallBatch() {
    const std::vector<float> obs = {0.1f, -0.2f, 0.3f, 0.0f, 0.5f, -0.1f, 0.2f, 0.4f, -0.3f, 0.1f, 0.1f, 0.2f};
    const std::vector<float> next = {0.2f, -0.1f, 0.1f, 0.3f, 0.4f, 0.0f, -0.2f, 0.1f, 0.2f, 0.0f, 0.3f, -0.1f};
    const std::vector<float> actions = {0.0f, 2.0f, 1.0f, 1.0f};
    const std::vector<float> rewards = {1.0f, 0.0f, 1.0f, 0.5f};
    const std::vector<float> dones = {0.0f, 0.0f, 1.0f, 0.0f};
    rl::ReplayBuffer::Batch batch;
    batch.observations = Tensor({4, 3}, obs.data());
    batch.next_observations = Tensor({4, 3}, next.data());
    batch.actions = Tensor({4, 1}, actions.data());
    batch.rewards = Tensor({4, 1}, rewards.data());
    batch.dones = Tensor({4, 1}, dones.data());
    return batch;
}

void CheckProviderPolicy() {
    if (CaptureCurrentNeuralDeviceTarget().platform != DeviceType::CPU) {
        std::printf("provider policy: the stub serves the CPU route only; not run on this device\n");
        return;
    }
    auto& registry = NeuralProviderRegistry::Instance();
    registry.UnregisterForTesting("cyxwiz.test-dqn-stub");
    registry.Register(std::make_shared<FailingMlpProvider>());
    rl::DqnConfig config;
    {
        rl::DqnLearner learner(Networks(3, 3, 8, 1), 3, config, 1);
        Check(learner.NetworkPath().rfind("fused", 0) == 0, "the stub serves the networks: " + learner.NetworkPath());
        bool threw = false;
        try {
            learner.Step(SmallBatch());
        } catch (const std::exception&) {
            threw = true;
        }
        Check(!threw, "FallBack: a failed fused step runs on the layers");
        Check(learner.NetworkPath().find("the fused kernels failed") != std::string::npos,
              "FallBack: the learner says the fused kernels failed: " + learner.NetworkPath());
    }
    {
        rl::DqnLearner learner(Networks(3, 3, 8, 1), 3, config, 1);
        const ScopedNeuralProviderFailurePolicy strict(NeuralProviderFailurePolicy::Fail);
        std::string what;
        bool route = false;
        try {
            learner.Step(SmallBatch());
        } catch (const std::exception& e) {
            route = IsNeuralProviderRouteError(e);
            what = e.what();
        }
        Check(route, "Fail: the step stops with the provider route error, not the layers' fallback: " + what);
    }
    registry.UnregisterForTesting("cyxwiz.test-dqn-stub");
}

// ------------------------------------------------------- A small task

// Pick: the observation is one value x in [-1, 1]; choice 1 says x > 0,
// choice 0 says it is not; a right pick earns 1; 10 steps an episode (a time
// limit: truncated). Random picks earn about 5; always right earns 10.
rl::TrainingEnvironment Pick(int copies) {
    struct State {
        std::vector<float> x;
        std::vector<int> t;
        uint64_t rng = 1;
        float Uniform() {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<float>((rng >> 40) & 0xFFFFFF) / float(0xFFFFFF) * 2.0f - 1.0f;
        }
    };
    auto s = std::make_shared<State>();
    s->x.resize(copies);
    s->t.resize(copies);
    rl::TrainingEnvironment env;
    env.info.id = "Pick";
    env.info.name = "Pick";
    env.info.observation = {{"State", 1}};
    env.info.actions = {{.choices = 2}};
    env.info.max_episode_steps = 10;
    env.info.reward_terms = {{"right", ""}};  // the whole reward, by name
    env.info.endings = {"never"};       // an episode only ends at its step limit
    env.count = copies;
    env.reset = [s](uint64_t seed, float* obs, std::string&) {
        s->rng = seed * 2654435761ull + 1;
        for (size_t i = 0; i < s->x.size(); ++i) {
            s->x[i] = s->Uniform();
            s->t[i] = 0;
            obs[i] = s->x[i];
        }
        return true;
    };
    env.step = [s](const float* actions, const plugin::PluginEnvironmentStepBuffers& out, std::string& error) {
        for (size_t i = 0; i < s->x.size(); ++i) {
            if (actions[i] != 0.0f && actions[i] != 1.0f) {
                error = "Pick takes choice 0 or 1, got " + std::to_string(actions[i]);
                return false;
            }
            out.rewards[i] = (actions[i] == 1.0f) == (s->x[i] > 0.0f) ? 1.0f : 0.0f;
            if (out.reward_terms) out.reward_terms[i] = out.rewards[i];
            if (out.ended_by) out.ended_by[i] = -1;
            out.terminated[i] = 0;
            out.truncated[i] = ++s->t[i] >= 10;
            if (out.truncated[i]) {
                out.final_observations[i] = s->x[i];
                s->t[i] = 0;
            }
            s->x[i] = s->Uniform();
            out.observations[i] = s->x[i];
        }
        return true;
    };
    return env;
}

// With one slot the replay sample always contains the latest transition.
void CheckReplayNormalization() {
    struct Probe : rl::OffPolicyLearner {
        rl::NetworkRoute route;
        AdamRoute adam;
        const rl::OffPolicyLoop* loop = nullptr;
        int step = 0;
        int updates = 0;
        const rl::NetworkRoute& Route() const override { return route; }
        const AdamRoute& Adam() const override { return adam; }
        Tensor Explore(const Tensor&, const NextSeed&) override {
            const float zero = 0;
            return Tensor({1, 1}, &zero);
        }
        void Report(rl::OffPolicyUpdateMetrics&) override {}
        void SetLearningRate(double) override {}
        double LearningRate() const override { return 0.0; }
        std::vector<Tensor> Weights() const override { return {}; }
        void Learn(const rl::ReplayBuffer::Batch& batch, int gradient, const NextSeed&) override {
            Check(gradient == updates % 3, "each environment step has three replay updates");
            const auto match = [&](const Tensor& tensor, int t) {
                float expected[] = {float(t), float(2 - 3 * t)};
                loop->Normalizer()->NormalizeObservations(expected, 1);
                const auto values = Host(tensor);
                Check(values.size() == 8, "four observations with two features");
                for (size_t i = 0; i < values.size(); ++i)
                    Check(std::abs(values[i] - expected[i % 2]) < 1e-5f,
                          "replay uses the current statistics for both observations");
            };
            match(batch.observations, step - 1);
            match(batch.next_observations, step);
            ++updates;
        }
    };
    for (bool enabled : {false, true}) {
        Probe probe;
        auto env = Pick(1);
        env.info.observation = {{"State", 2}};
        env.reset = [](uint64_t, float* obs, std::string&) {
            obs[0] = 0;
            obs[1] = 2;
            return true;
        };
        env.step = [&](const float*, const plugin::PluginEnvironmentStepBuffers& out, std::string&) {
            ++probe.step;
            out.observations[0] = float(probe.step);
            out.observations[1] = float(2 - 3 * probe.step);
            out.rewards[0] = 0;
            out.terminated[0] = out.truncated[0] = 0;
            if (out.reward_terms) out.reward_terms[0] = 0;
            if (out.ended_by) out.ended_by[0] = -1;
            return true;
        };
        rl::OffPolicySettings settings;
        settings.normalize_observations = enabled;
        settings.total_timesteps = 4;
        settings.learning_starts = 0;
        settings.gradient_steps = 3;
        settings.batch_size = 4;
        settings.buffer_size = 1;
        rl::OffPolicyLoop loop(std::move(env), settings, "DQN");
        probe.loop = &loop;
        std::string error;
        const bool ok = loop.Run(probe, {}, error);
        Check(ok && probe.updates == 12, "replay normalization across four environment steps: " + error);
    }
}

rl::DqnConfig PickConfig() {
    rl::DqnConfig c;
    c.total_timesteps = 6000;
    c.buffer_size = 10000;
    c.learning_starts = 500;
    c.batch_size = 64;
    c.learning_rate = 1e-3f;
    c.train_freq = 1;
    c.gradient_steps = 1;
    c.target_update_interval = 100;
    c.exploration_fraction = 0.2f;
    c.exploration_final_eps = 0.02f;
    c.report_every = 500;
    c.seed = 7;
    return c;
}

struct Run {
    bool ok = false;
    std::string error;
    std::vector<rl::OffPolicyUpdateMetrics> reports;
};

Run TrainPick(rl::DqnConfig config, int copies, rl::DqnTrainedState* trained = nullptr) {
    SeedCurrentArrayFireRandomEngine(5);
    rl::DqnTrainer trainer(Pick(copies), Networks(1, 2, 32, 2), config);
    Run run;
    run.ok = trainer.Train(
        [&](const rl::OffPolicyUpdateMetrics& m) {
            run.reports.push_back(m);
            if (m.report == 2) {
                rl::ActorCopy copy;
                std::string why;
                Check(trainer.CopyPolicy(copy, why) && !copy.parameters.empty() && copy.normalizer,
                      "the Q network can be copied between reports: " + why);
            }
        },
        run.error);
    if (trained && run.ok) Check(trainer.TakeTrained(*trained, run.error), "a run's networks can be taken: " + run.error);
    return run;
}

// SB3's epsilon after `timesteps` of a run
float Epsilon(const rl::DqnConfig& c, int64_t timesteps) {
    return rl::DqnExplorationRate(c.exploration_initial_eps, c.exploration_final_eps, c.exploration_fraction,
                                  1.0 - static_cast<double>(timesteps) / static_cast<double>(c.total_timesteps));
}

void CheckPauseAccounting() {
    using Clock = std::chrono::steady_clock;
    auto config = PickConfig();
    config.total_timesteps = 4;
    config.report_every = 2;
    rl::DqnTrainer trainer(Pick(1), Networks(1, 2, 32, 2), config);
    Clock::time_point first;
    std::jthread resume;
    double excluded = 0;
    std::string error;
    const bool ok = trainer.Train([&](const rl::OffPolicyUpdateMetrics& metrics) {
        if (metrics.report == 1) {
            trainer.Pause();
            first = Clock::now();
            resume = std::jthread([&trainer] {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                trainer.Resume();
            });
        } else if (metrics.report == 2 && metrics.steps_per_second > 0) {
            // Subtract the reported active time, independent of how fast the device is.
            const double elapsed = std::chrono::duration<double>(Clock::now() - first).count();
            excluded = elapsed - config.report_every / static_cast<double>(metrics.steps_per_second);
        }
    }, error);
    Check(ok && excluded > 0.15, "DQN report speed excludes time waiting for Resume: " + error);
}

void CheckPick() {
    rl::DqnTrainedState trained;
    const rl::DqnConfig config = PickConfig();
    const Run run = TrainPick(config, 1, &trained);
    Check(run.ok, "DQN trains on Pick: " + run.error);
    if (run.reports.empty()) return;
    const auto& first = run.reports.front();
    const auto& last = run.reports.back();
    std::printf("Pick: return %.6f at %lld steps -> %.6f at %lld (%lld updates, loss %.8f, mean Q %.6f, epsilon %.4f, "
                "%.0f steps/s, %s)\n",
                first.mean_episode_return, static_cast<long long>(first.timesteps), last.mean_episode_return,
                static_cast<long long>(last.timesteps), static_cast<long long>(last.updates), last.critic_loss,
                last.mean_q, last.exploration_rate, last.steps_per_second, last.compute_path.c_str());
    Check(!first.learning && first.updates == 0, "no update before learning starts");
    Check(last.timesteps == 6000 && last.updates == 6000 - 500, "one gradient step a step after learning starts");
    Check(last.mean_episode_return > 9.0f, "DQN learns to pick the side: mean return " +
                                               std::to_string(last.mean_episode_return));
    Check(first.exploration_rate == Epsilon(config, first.timesteps) && last.exploration_rate == 0.02f &&
              std::abs(first.exploration_rate - 0.5916667f) < 1e-5f,
          "epsilon falls as SB3's schedule: " + std::to_string(first.exploration_rate) + " at 500 steps, " +
              std::to_string(last.exploration_rate) + " at the end");
    Check(last.buffer_size == 6000 && last.buffer_capacity == 10000 && last.buffer_bytes == 10000ull * 5 * 4,
          "the report says how full the buffer is (the choice kept as one value)");
    Check(last.actor_loss == 0.0f && last.ent_coef == 0.0f, "DQN reports no actor or entropy weight");
    Check(last.reward_terms.size() == 1 && last.reward_terms[0].name == "right" &&
              std::abs(last.reward_terms[0].per_episode - last.mean_episode_return) < 1e-4f,
          "a report names the environment's reward term; its part of an episode is the mean return");
    Check(last.endings.size() == 2 && last.endings[0].name == rl::kEndingTimeLimit && last.endings[0].share == 1.0f &&
              last.endings[1].name == "never" && last.endings[1].share == 0.0f,
          "a report says how the last episodes ended: all at the step limit");
    Check(trained.networks.q && trained.networks.q_target && trained.normalizer && trained.optimizers.count("q"),
          "what a run leaves: the networks, the statistics and the optimizer");
    if (trained.networks.q) {
        const std::vector<float> xs = {-0.9f, -0.2f, 0.3f, 0.8f};
        const auto greedy = Host(rl::DqnGreedyActions(trained.networks.q->Forward(Tensor({4, 1}, xs.data()))));
        Check(greedy == std::vector<float>({0.0f, 0.0f, 1.0f, 1.0f}), "the trained Q network picks each side");
    }

    rl::DqnConfig short_config = PickConfig();
    short_config.total_timesteps = 1500;
    const Run a = TrainPick(short_config, 1), b = TrainPick(short_config, 1);
    Check(a.ok && b.ok && !a.reports.empty() && a.reports.size() == b.reports.size() &&
              a.reports.back().critic_loss == b.reports.back().critic_loss &&
              a.reports.back().mean_episode_return == b.reports.back().mean_episode_return,
          "one seed, one run");
    rl::DqnConfig other_seed = short_config;
    other_seed.seed = 8;
    const Run c = TrainPick(other_seed, 1);
    Check(c.ok && !c.reports.empty() && c.reports.back().critic_loss != a.reports.back().critic_loss,
          "another seed is another run");

    rl::DqnConfig copies_config = PickConfig();
    copies_config.total_timesteps = 2000;
    const Run four = TrainPick(copies_config, 4);
    Check(four.ok && !four.reports.empty() && four.reports.back().timesteps == 2000 &&
              four.reports.back().updates == (2000 - 500) / 4,
          "four copies: a step is four transitions, one gradient step each: " + four.error);

    rl::DqnConfig normalized = PickConfig();
    normalized.total_timesteps = 1500;
    normalized.normalize_observations = true;
    const Run norm = TrainPick(normalized, 1);
    Check(norm.ok && !norm.reports.empty() && std::isfinite(norm.reports.back().critic_loss),
          "normalised observations train: " + norm.error);
}

void CheckRefusals() {
    const auto refused = [](rl::TrainingEnvironment env, rl::DqnConfig config, const std::string& says) {
        rl::DqnTrainer trainer(std::move(env), Networks(1, 2, 8, 1), config);
        std::string error;
        const bool ok = trainer.Train({}, error);
        Check(!ok && error.find(says) != std::string::npos, "refused (" + says + "): " + error);
    };
    rl::TrainingEnvironment continuous = Pick(1);
    continuous.info.actions = {{.low = -1.0f, .high = 1.0f}};
    refused(continuous, PickConfig(), "DQN chooses among actions");
    rl::DqnConfig no_target = PickConfig();
    no_target.target_update_interval = 0;
    refused(Pick(1), no_target, "at least 1");
    rl::DqnConfig high_end = PickConfig();
    high_end.exploration_final_eps = 2.0f;
    refused(Pick(1), high_end, "from 0 to 1");
    rl::DqnConfig no_clip = PickConfig();
    no_clip.max_grad_norm = 0.0f;
    refused(Pick(1), no_clip, "largest gradient norm must be above 0");
    rl::DqnConfig rising = PickConfig();
    rising.rate_schedule = rl::RateSchedule::Linear;
    rising.final_rate = 2.0f * rising.learning_rate;
    refused(Pick(1), rising, "final rate must not be above the learning rate");
    rl::DqnConfig huge = PickConfig();
    // The uint32 replay index limit is checked before any device allocation.
    huge.buffer_size = 2'000'000'000'000;  // 40 TB
    refused(Pick(1), huge, "The replay buffer exceeds the supported row, column or byte range.");
}

// ------------------------------------------------------- numbers that are not finite

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// A learner that only counts. What it tells every copy to choose and what
// its one weight holds are the case's.
struct CountingLearner : rl::OffPolicyLearner {
    rl::NetworkRoute route;
    AdamRoute adam;
    float choice = 0.0f;
    float weight = 0.5f;
    int learned = 0;
    mutable int weights_read = 0;
    double rate = 0.0;
    std::vector<std::pair<int, double>> rates_given;  // each rate the loop set, and the gradient steps before it
    std::function<void(CountingLearner&)> after_learn;
    rl::OffPolicyLoop* loop = nullptr;  // the loop that runs it (RunShort)
    const rl::NetworkRoute& Route() const override { return route; }
    const AdamRoute& Adam() const override { return adam; }
    Tensor Explore(const Tensor& observations, const NextSeed&) override {
        const std::vector<float> choices(observations.Shape()[0], choice);
        return Tensor({choices.size()}, choices.data());
    }
    void Learn(const rl::ReplayBuffer::Batch&, int, const NextSeed&) override {
        ++learned;
        if (after_learn) after_learn(*this);
    }
    void Report(rl::OffPolicyUpdateMetrics&) override {}
    void SetLearningRate(double given) override {
        rate = given;
        rates_given.push_back({learned, given});
    }
    double LearningRate() const override { return rate; }
    std::vector<Tensor> Weights() const override {
        ++weights_read;
        return {Tensor({1}, &weight)};
    }
};

// What a case does to the numbers Pick gives at one step of its copies (from 1; 0: at none)
struct Spoil {
    int at = 0;
    std::function<void(const plugin::PluginEnvironmentStepBuffers&)> how;
    int steps = 0;  // the steps Pick was asked for
};

std::shared_ptr<Spoil> SpoilAt(int at, std::function<void(const plugin::PluginEnvironmentStepBuffers&)> how) {
    auto spoil = std::make_shared<Spoil>();
    spoil->at = at;
    spoil->how = std::move(how);
    return spoil;
}

// Pick, whose copies can be saved (so a report notes them), spoiled as the case says
rl::TrainingEnvironment SpoiledPick(int copies, const std::shared_ptr<Spoil>& spoil) {
    rl::TrainingEnvironment env = Pick(copies);
    env.step = [step = env.step, spoil](const float* actions, const plugin::PluginEnvironmentStepBuffers& out,
                                        std::string& error) {
        ++spoil->steps;
        if (!step(actions, out, error)) return false;
        if (spoil->steps == spoil->at) spoil->how(out);
        return true;
    };
    env.save = [](std::vector<uint8_t>& state, std::string&) {
        state = {1};
        return true;
    };
    env.restore = [](const std::vector<uint8_t>&, std::string&) { return true; };
    return env;
}

// 60 steps of 2 copies, so 30 steps of the copies: the learner chooses from
// the third on and learns after each from the third on; a report every 10
// steps, which is every fifth step of the copies
rl::OffPolicySettings ShortRun() {
    rl::OffPolicySettings s;
    s.total_timesteps = 60;
    s.learning_starts = 4;
    s.batch_size = 4;
    s.buffer_size = 100;
    s.report_every = 10;
    return s;
}

struct Ended {
    bool ok = false;
    std::string error;
    std::vector<int64_t> reports;   // the steps of each report
    std::vector<bool> with_copies;  // whether what the run noted with it holds the copies
    bool on_environment_number = false;
    int64_t buffered = -1;          // the steps the replay buffer was given
    int64_t noted = -1;             // the steps of what the run noted last (-1: nothing)
    bool noted_copies = false;      // whether that holds the copies
    bool finite_statistics = false;
};

Ended RunShort(rl::TrainingEnvironment env, CountingLearner& learner, const rl::OffPolicySettings& settings = ShortRun()) {
    rl::OffPolicyLoop loop(std::move(env), settings, "DQN");
    loop.KeepProgress();
    learner.loop = &loop;
    Ended e;
    e.ok = loop.Run(
        learner,
        [&](const rl::OffPolicyUpdateMetrics& m) {
            e.reports.push_back(m.timesteps);
            e.with_copies.push_back(loop.Progress() && loop.Progress()->copies.has_value());
        },
        e.error);
    e.on_environment_number = loop.EndedOnEnvironmentNumber();
    if (loop.Buffer()) e.buffered = loop.Buffer()->Added();
    if (const rl::RunProgress* noted = loop.Progress()) {
        e.noted = noted->timesteps;
        e.noted_copies = noted->copies.has_value();
    }
    if (const rl::VecNormalize* normalizer = loop.Normalizer()) {
        const auto finite = [](double v) { return std::isfinite(v); };
        const auto& stats = normalizer->ObservationStats();
        e.finite_statistics = std::all_of(stats.mean.begin(), stats.mean.end(), finite) &&
                              std::all_of(stats.var.begin(), stats.var.end(), finite);
    }
    return e;
}

// A linear schedule's rate is given to the learner once before each training call's gradient steps, from the
// steps of every copy so far, as Stable-Baselines3 sets it; a constant rate is never set at all
void CheckRateSchedule() {
    rl::OffPolicySettings settings = ShortRun();
    settings.train_freq = 3;
    settings.gradient_steps = 4;
    settings.learning_rate = 1e-3f;
    CountingLearner constant;
    const Ended c = RunShort(SpoiledPick(2, SpoilAt(0, {})), constant, settings);
    Check(c.ok && constant.learned == 40 && constant.rates_given.empty(),
          "a constant rate is never set while a run trains (" + std::to_string(constant.rates_given.size()) + " times): " + c.error);

    settings.rate_schedule = rl::RateSchedule::Linear;
    settings.final_rate = 1e-4f;
    CountingLearner linear;
    const Ended l = RunShort(SpoiledPick(2, SpoilAt(0, {})), linear, settings);
    // Every third step of the two copies trains, from the third (6 steps) to the run's last (60)
    std::vector<std::pair<int, double>> want;
    const double first = 1e-3f, last = 1e-4f;
    for (int call = 0; call < 10; ++call)
        want.push_back({4 * call, last + (first - last) * (1.0 - static_cast<double>(6 * (call + 1)) / 60.0)});
    Check(l.ok && linear.learned == 40 && linear.rates_given == want,
          "a linear rate is set once before each of the ten training calls (" + std::to_string(linear.rates_given.size()) +
              " times): " + l.error);
    Check(linear.rate == last, "the last training call is at the final rate itself");
}

// A learner's Weights hold every one of its networks: a NaN put into a
// parameter of each, in turn, is counted among them
template <class Learner>
void CheckWeightsHoldEveryNetwork(Learner& learner, const std::string& name) {
    Check(rl::NonFiniteCount(learner.Weights()) == 0.0f, name + "'s new weights are finite");
    for (const auto& [network_name, network] : learner.Networks().Named()) {
        const auto parameters = network->GetParameters();
        auto spoiled = parameters;
        Tensor& first = spoiled.begin()->second;
        std::vector<float> values = Host(first);
        values[0] = std::numeric_limits<float>::quiet_NaN();
        first = Tensor(first.Shape(), values.data());
        network->SetParameters(spoiled);
        Check(rl::NonFiniteCount(learner.Weights()) == 1.0f, name + "'s weights hold its " + network_name + " network");
        network->SetParameters(parameters);
    }
    Check(rl::NonFiniteCount(learner.Weights()) == 0.0f, name + "'s weights are finite again");
}

// A NaN or an infinity ends a run: the environment's before it counts, the
// learner's before the environment or a report gets it
void CheckNumbersThatAreNotFinite() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    using Steps = std::vector<int64_t>;
    using Copies = std::vector<bool>;
    using Buffers = plugin::PluginEnvironmentStepBuffers;

    // ---- Finite numbers: the weights are read once per report, and not when no gradient step changed them
    {
        CountingLearner learner;
        const Ended e = RunShort(SpoiledPick(2, SpoilAt(0, {})), learner);
        Check(e.ok && !e.on_environment_number && e.reports == Steps{10, 20, 30, 40, 50, 60} && e.with_copies == Copies(6, true) &&
                  learner.weights_read == 6,
              "a run of finite numbers reads its weights once per report (" + std::to_string(learner.weights_read) + "): " +
                  e.error);
        CountingLearner idle;
        rl::OffPolicySettings never_learns = ShortRun();
        never_learns.learning_starts = 1000;
        const Ended n = RunShort(SpoiledPick(2, SpoilAt(0, {})), idle, never_learns);
        Check(n.ok && n.reports.size() == 6 && idle.learned == 0 && idle.weights_read == 0,
              "weights that no gradient step changed are not read (" + std::to_string(idle.weights_read) + "): " + n.error);
    }
    // ---- A reward that is not a number, at the 13th step of the copies: after 24 steps
    {
        CountingLearner learner;
        const auto spoil = SpoilAt(13, [nan](const Buffers& out) { out.rewards[1] = nan; });
        const Ended e = RunShort(SpoiledPick(2, spoil), learner);
        Check(!e.ok && e.on_environment_number &&
                  Has(e.error, "Pick: copy 1's reward is not a number after 24 steps. The run ends there, with the networks as "
                               "they were before that step"),
              "a reward that is not a number ends the run, in words that say whose it is and when: " + e.error);
        Check(e.reports == Steps{10, 20, 24} && e.buffered == 24 && learner.learned == 10 && spoil->steps == 13,
              "that step is not counted, and the run reports where it is (" + std::to_string(e.buffered) + " steps kept, " +
                  std::to_string(learner.learned) + " gradient steps)");
        Check(e.with_copies == Copies{true, true, false} && e.noted == 24 && !e.noted_copies,
              "what it notes there is without the copies, one of which holds that number");
    }
    // ---- An observation that is infinite, with the observation statistics on: they do not learn it
    {
        CountingLearner learner;
        rl::OffPolicySettings normalized = ShortRun();
        normalized.normalize_observations = true;
        const auto spoil = SpoilAt(15, [inf](const Buffers& out) { out.observations[0] = -inf; });
        const Ended e = RunShort(SpoiledPick(2, spoil), learner, normalized);
        Check(!e.ok && e.on_environment_number && Has(e.error, "Pick: copy 0's observation is infinite after 28 steps") &&
                  e.reports == Steps{10, 20, 28} && e.buffered == 28 && e.finite_statistics,
              "an observation that is infinite ends the run before the statistics or the replay buffer get it: " + e.error);
    }
    // ---- What a copy ended on: both copies' episodes end at their tenth step
    {
        CountingLearner learner;
        const auto spoil = SpoilAt(10, [nan](const Buffers& out) { out.final_observations[1] = nan; });
        const Ended e = RunShort(SpoiledPick(2, spoil), learner);
        Check(!e.ok && e.on_environment_number &&
                  Has(e.error, "Pick: copy 1's final observation is not a number after 18 steps") && e.reports == Steps{10, 18},
              "what a copy ended on ends the run when it is not a number: " + e.error);
        // At the 13th step no copy ended: that row is not the environment's
        CountingLearner other;
        const Ended goes_on = RunShort(SpoiledPick(2, SpoilAt(13, [nan](const Buffers& out) { out.final_observations[1] = nan; })),
                                       other);
        Check(goes_on.ok && goes_on.reports.size() == 6,
              "the final observation of a copy that did not end is not looked at: " + goes_on.error);
    }
    // ---- Which value of a wider observation
    {
        CountingLearner learner;
        rl::TrainingEnvironment wide = Pick(1);
        wide.info.observation = {{"State", 2}};
        wide.reset = [](uint64_t, float* obs, std::string&) {
            obs[0] = obs[1] = 0.0f;
            return true;
        };
        auto steps = std::make_shared<int>(0);
        wide.step = [steps, nan](const float*, const Buffers& out, std::string&) {
            out.observations[0] = 0.25f;
            out.observations[1] = ++*steps == 3 ? nan : 0.5f;
            out.rewards[0] = 0.0f;
            out.terminated[0] = out.truncated[0] = 0;
            if (out.reward_terms) out.reward_terms[0] = 0.0f;
            if (out.ended_by) out.ended_by[0] = -1;
            return true;
        };
        const Ended e = RunShort(std::move(wide), learner);
        Check(!e.ok && Has(e.error, "Pick: copy 0's observation[1] is not a number after 2 steps") && e.reports == Steps{2},
              "the words say which value of a wider observation it is: " + e.error);
    }
    // ---- At the start
    {
        CountingLearner learner;
        rl::TrainingEnvironment env = SpoiledPick(2, SpoilAt(0, {}));
        env.reset = [reset = env.reset, nan](uint64_t seed, float* obs, std::string& error) {
            if (!reset(seed, obs, error)) return false;
            obs[1] = nan;
            return true;
        };
        const Ended e = RunShort(std::move(env), learner);
        Check(!e.ok && !e.on_environment_number && e.reports.empty() &&
                  Has(e.error, "Pick: copy 1's observation is not a number at the start of the run"),
              "an observation that is not a number at the start ends the run there: " + e.error);
    }
    // ---- Right after a report, with nothing since: no second report of the same step, and the copies noted with it are dropped
    {
        CountingLearner learner;
        const Ended e = RunShort(SpoiledPick(2, SpoilAt(6, [inf](const Buffers& out) { out.rewards[0] = inf; })), learner);
        Check(!e.ok && e.on_environment_number && Has(e.error, "Pick: copy 0's reward is infinite after 10 steps") &&
                  e.reports == Steps{10} && e.with_copies == Copies{true} && e.noted == 10 && !e.noted_copies,
              "right after a report the run does not report the same step again, and drops the copies it noted: " + e.error);
    }
    // ---- The learner's weights: a NaN from its fifth gradient step on shows at the next report, which is not given
    {
        CountingLearner learner;
        learner.after_learn = [nan](CountingLearner& l) {
            if (l.learned == 5) l.weight = nan;
        };
        const Ended e = RunShort(SpoiledPick(2, SpoilAt(0, {})), learner);
        Check(!e.ok && !e.on_environment_number &&
                  Has(e.error, "The networks became NaN/inf after report 1 (seen in the weights at gradient step 8): the run "
                               "ends without another report"),
              "weights that are not finite end the run at the next report: " + e.error);
        Check(e.reports == Steps{10} && e.noted == 10 && e.noted_copies, "nothing after its last report is given or noted");
    }
    // ---- An infinity, before the first report
    {
        CountingLearner learner;
        learner.after_learn = [inf](CountingLearner& l) { l.weight = inf; };
        const Ended e = RunShort(SpoiledPick(2, SpoilAt(0, {})), learner);
        Check(!e.ok && e.reports.empty() && e.noted == -1 &&
                  Has(e.error, "The networks became NaN/inf before the first report (seen in the weights at gradient step 3): "
                               "the run ends without a report"),
              "an infinite weight before the first report ends the run without one: " + e.error);
    }
    // ---- A Stop reports where the run stopped, but not weights that are not finite
    {
        CountingLearner learner;
        learner.after_learn = [nan](CountingLearner& l) {
            if (l.learned != 5) return;
            l.weight = nan;
            l.loop->Stop();
        };
        const Ended e = RunShort(SpoiledPick(2, SpoilAt(0, {})), learner);
        Check(!e.ok && e.reports == Steps{10} &&
                  Has(e.error, "The networks became NaN/inf after report 1 (seen in the weights at gradient step 5)"),
              "a stopped run does not report weights that are not finite: " + e.error);
    }
    // ---- The learner's choices: the environment is not asked for a step with one that is not a number
    {
        CountingLearner learner;
        learner.after_learn = [nan](CountingLearner& l) {
            if (l.learned == 5) l.choice = nan;
        };
        const auto spoil = SpoilAt(0, {});
        const Ended e = RunShort(SpoiledPick(2, spoil), learner);
        Check(!e.ok && !e.on_environment_number &&
                  Has(e.error, "The networks became NaN/inf after report 1 (copy 0's action is not a number after 14 steps): the "
                               "run ends without another report"),
              "an action that is not a number ends the run: " + e.error);
        Check(spoil->steps == 7 && e.buffered == 14 && e.reports == Steps{10},
              "the environment is not asked for a step with it (" + std::to_string(spoil->steps) + " steps asked)");
    }
    // ---- Both: a number of the environment's does not make networks sound that are not
    {
        CountingLearner learner;
        learner.after_learn = [nan](CountingLearner& l) {
            if (l.learned == 9) l.weight = nan;
        };
        const Ended e = RunShort(SpoiledPick(2, SpoilAt(13, [nan](const Buffers& out) { out.rewards[0] = nan; })), learner);
        Check(!e.ok && !e.on_environment_number && Has(e.error, "The networks became NaN/inf after report 2 (seen in the weights") &&
                  e.reports == Steps{10, 20},
              "weights that are not finite are what the run ends on, whatever the environment gave: " + e.error);
    }
    // ---- DQN's own weights: both its networks
    {
        rl::DqnLearner learner(Networks(1, 2, 8, 1), 2, PickConfig(), 1);
        CheckWeightsHoldEveryNetwork(learner, "DQN");
    }
    // ---- DQN with a learning rate that blows its weights up. Its choices stay choices, so only its
    // weights say it: at its second report, after the 500 gradient steps since the first
    {
        rl::DqnConfig wild = PickConfig();
        wild.learning_rate = 1e30f;
        const Run run = TrainPick(wild, 1);
        Check(!run.ok && run.reports.size() == 1 &&
                  Has(run.error, "The networks became NaN/inf after report 1 (seen in the weights at gradient step 500)"),
              "a DQN run whose weights blow up ends at its next report (" + std::to_string(run.reports.size()) +
                  " reports): " + run.error);
    }
}

// ------------------------------------------------------- CartPole

rl::TrainingEnvironment Adapt(std::shared_ptr<EnvironmentBatch> batch) {
    rl::TrainingEnvironment env;
    env.info = batch->Info();
    env.count = batch->Count();
    env.reset = [batch](uint64_t seed, float* obs, std::string& error) { return batch->Reset(seed, obs, error); };
    env.step = [batch](const float* actions, const cyxwiz::plugin::PluginEnvironmentStepBuffers& out,
                       std::string& error) { return batch->Step(actions, out, error); };
    return env;
}

// RL Zoo's dqn.yml CartPole-v1, stopping at 475
void CheckCartPole() {
    std::string error;
    auto made = PluginEnvironmentRegistry::Instance().Create("cyxwiz.builtin:CartPole-v1", {}, 1, error);
    Check(made != nullptr, "CartPole: " + error);
    if (!made) return;
    std::shared_ptr<EnvironmentBatch> batch(std::move(made));
    rl::DqnConfig c;
    c.total_timesteps = 50000;
    c.buffer_size = 100000;
    c.learning_starts = 1000;
    c.batch_size = 64;
    c.learning_rate = 2.3e-3f;
    c.train_freq = 256;
    c.gradient_steps = 128;
    c.target_update_interval = 10;
    c.exploration_fraction = 0.16f;
    c.exploration_final_eps = 0.04f;
    c.target_return = 475.0f;
    c.report_every = 2500;
    c.seed = 1;
    SeedCurrentArrayFireRandomEngine(1);
    rl::DqnTrainer trainer(Adapt(batch), Networks(4, 2, 256, 2), c);
    float best = 0.0f;
    const bool ok = trainer.Train(
        [&](const rl::OffPolicyUpdateMetrics& m) {
            best = std::max(best, m.mean_episode_return);
            std::printf("  CartPole %6lld steps  return %8.2f  length %7.2f  loss %.6f  mean Q %8.3f  epsilon %.3f  "
                        "%5.0f steps/s\n",
                        static_cast<long long>(m.timesteps), m.mean_episode_return, m.mean_episode_length,
                        m.critic_loss, m.mean_q, m.exploration_rate, m.steps_per_second);
        },
        error);
    Check(ok, "CartPole trains: " + error);
    Check(best > 200.0f, "DQN learns CartPole: the best mean return " + std::to_string(best));
}

}  // namespace

int main(int argc, char** argv) {
    // The device CYXWIZ_TEST_ARRAYFIRE_BACKEND names
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return EXIT_FAILURE;
    try {
        CheckReplayNormalization();
        CheckPauseAccounting();
        CheckSb3Steps(argv[0]);
        CheckPick();
        CheckRefusals();
        CheckRateSchedule();
        CheckNumbersThatAreNotFinite();
        CheckProviderPolicy();
        if (argc > 1 && std::strcmp(argv[1], "--cartpole") == 0) CheckCartPole();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    // Every joint Adam step the learner made had the tensor count the placement plan asks with
    if (cyxwiz::rl::JointAdamStepMismatchesForTesting() != 0) {
        std::printf("FAIL: %lld joint Adam steps differ from the count in rl/joint_adam_steps.h\n",
                    cyxwiz::rl::JointAdamStepMismatchesForTesting());
        ++failures;
    }
    if (failures == 0) std::printf("test_dqn_trainer: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
