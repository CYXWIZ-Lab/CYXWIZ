// The Engine's TD3 (core/rl/td3_trainer on the off-policy loop; TOFIX216
// TD3 U3), headless:
// - Td3Learner replays four gradient steps of a real Stable-Baselines3 TD3
//   (fixture td3_step_sb3.json from generate_td3_step_fixture.py: the critics
//   every step, the actor and every target on steps 2 and 4) and ends with
//   SB3's weights, target weights and logged losses;
// - Td3Trainer learns a small continuous task (reach a target on a line),
//   the same seed gives the same run, bad setups are refused with the reason,
//   and what a run leaves can be taken and copied;
// - with a MuJoCo plugin folder as the argument it trains InvertedPendulum-v5.
//
//   test_td3_trainer [<MuJoCo plugin folder>]
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device.

#include "../src/core/executable_model.h"
#include "../src/core/rl/replay_buffer.h"
#include "../src/core/rl/td3_trainer.h"
#include "../src/plugin/plugin_manager.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "computation_truth/test_device_selection.h"

#include <cyxwiz/sequential.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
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

// Dense(in, hidden) - ReLU [- Dense(hidden, hidden) - ReLU] - Dense(hidden, out) [- Tanh]
std::unique_ptr<IExecutableModel> Mlp(size_t in, size_t hidden, size_t out, int layers, bool tanh) {
    auto model = std::make_shared<SequentialModel>();
    size_t width = in;
    for (int i = 0; i < layers; ++i) {
        model->Add<LinearModule>(width, hidden);
        model->Add<ReLUModule>();
        width = hidden;
    }
    model->Add<LinearModule>(width, out);
    if (tanh) model->Add<TanhModule>();
    auto executable = std::make_unique<SequentialExecutableModel>(model);
    rl::InitializeLikeTorchLinear(*executable);
    return executable;
}

rl::Td3Networks Networks(size_t obs, size_t act, size_t hidden, int layers) {
    rl::Td3Networks n;
    n.actor = Mlp(obs, hidden, act, layers, true);
    n.actor_target = Mlp(obs, hidden, act, layers, true);
    n.q1 = Mlp(obs + act, hidden, 1, layers, false);
    n.q2 = Mlp(obs + act, hidden, 1, layers, false);
    n.q1_target = Mlp(obs + act, hidden, 1, layers, false);
    n.q2_target = Mlp(obs + act, hidden, 1, layers, false);
    return n;
}

// ------------------------------------------------------- SB3 four steps

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" / "td3_step_sb3.json";
    if (std::filesystem::exists(beside)) return beside;
    return CYXWIZ_TD3_STEP_FIXTURE;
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
        for (size_t i = 0; i < got.size() && i < want.size(); ++i)
            worst = std::max(worst, std::abs(double(got[i]) - want[i]));
    }
    return worst;
}

void CheckSb3Steps(const char* argv0) {
    std::ifstream in(FixturePath(argv0));
    Check(in.good(), "td3_step_sb3.json is readable");
    if (!in.good()) return;
    const json f = json::parse(in);
    const auto& s = f.at("settings");
    const size_t obs = s.at("observations"), act = s.at("actions"), hidden = s.at("hidden");
    rl::Td3Config config;
    config.learning_rate = s.at("learning_rate").get<float>();
    config.gamma = s.at("gamma").get<float>();
    config.tau = s.at("tau").get<float>();
    config.policy_delay = s.at("policy_delay").get<int>();
    config.target_policy_noise = s.at("target_policy_noise").get<float>();
    config.target_noise_clip = s.at("target_noise_clip").get<float>();
    rl::Td3Networks networks = Networks(obs, act, hidden, 1);
    const json& before = f.at("before");
    SetFrom(*networks.actor, before, "actor");
    SetFrom(*networks.q1, before, "q1");
    SetFrom(*networks.q2, before, "q2");
    rl::Td3Learner learner(std::move(networks), obs, act, config, 1);
    double critic = 0.0, actor = 0.0;
    int actor_steps = 0;
    const size_t steps = f.at("batches").size();
    for (size_t k = 0; k < steps; ++k) {
        const auto& b = f.at("batches")[k];
        rl::ReplayBuffer::Batch batch;
        batch.observations = FromFixture(b.at("observations"));
        batch.actions = FromFixture(b.at("actions"));
        batch.rewards = FromFixture(b.at("rewards"));
        batch.next_observations = FromFixture(b.at("next_observations"));
        batch.dones = FromFixture(b.at("dones"));
        const auto l = learner.Step(batch, FromFixture(f.at("noise")[k]));
        rl::OffPolicyUpdateMetrics report;
        learner.Report(report);
        Check(report.policy_health.has_value() == l.policy_updated, "only fresh actor updates have health data");
        learner.Report(report);
        Check(!report.policy_health, "the next report clears the previous reading");
        Check(l.policy_updated == ((k + 1) % 2 == 0), "the policy moves on every second step");
        critic += Host(l.critic_loss)[0];
        if (l.policy_updated) {
            actor += Host(l.actor_loss)[0];
            ++actor_steps;
        }
    }
    Check(learner.Updates() == static_cast<int64_t>(steps) && actor_steps == 2, "four critic steps, two policy steps");
    const auto& logged = f.at("logged");
    const auto close = [&](double got, const char* key, double tolerance) {
        const double want = logged.at(key).get<double>();
        Check(std::abs(got - want) <= tolerance * std::max(1.0, std::abs(want)),
              std::string("SB3's logged ") + key + ": " + std::to_string(got) + " vs " + std::to_string(want));
    };
    close(critic / steps, "critic_loss", 1e-5);
    close(actor / actor_steps, "actor_loss", 1e-5);
    const json& after = f.at("after");
    auto& n = learner.Networks();
    // Adam moves each weight by about the learning rate per step: a wrong
    // gradient sign or size shows at the 1e-3 scale
    const double tolerance = 2e-6;
    const struct { IExecutableModel* model; const char* prefix; } nets[] = {
        {n.actor.get(), "actor"},         {n.actor_target.get(), "target_actor"},
        {n.q1.get(), "q1"},               {n.q2.get(), "q2"},
        {n.q1_target.get(), "target_q1"}, {n.q2_target.get(), "target_q2"}};
    for (const auto& net : nets) {
        const double worst = Worst(*net.model, after, net.prefix);
        Check(worst <= tolerance, std::string("after four steps ") + net.prefix + " matches SB3: largest difference " +
                                      std::to_string(worst));
    }
    std::printf("SB3 four steps: critic %.8f actor %.8f (%s)\n", critic / steps, actor / actor_steps,
                learner.NetworkPath().c_str());
}

void CheckActorWarmup(const char* argv0) {
    std::ifstream in(FixturePath(argv0));
    const json f = json::parse(in);
    const auto& s = f.at("settings");
    const size_t obs = s.at("observations"), act = s.at("actions"), hidden = s.at("hidden");
    const auto& b = f.at("batches").at(0);
    rl::ReplayBuffer::Batch batch;
    batch.observations = FromFixture(b.at("observations"));
    batch.actions = FromFixture(b.at("actions"));
    batch.rewards = FromFixture(b.at("rewards"));
    batch.next_observations = FromFixture(b.at("next_observations"));
    batch.dones = FromFixture(b.at("dones"));
    const Tensor noise = FromFixture(f.at("noise").at(0));
    rl::Td3Config config;
    config.policy_delay = 3;
    config.actor_warmup_updates = 3;
    rl::Td3Learner first(Networks(obs, act, hidden, 1), obs, act, config, 1);
    const auto check = [&](rl::Td3Learner& learner, int step) {
        const auto result = learner.Step(batch, noise);
        Check(result.policy_updated == (step % 3 == 0), "warm-up keeps the policy delay");
        std::map<std::string, OptimizerState> states;
        std::string error;
        Check(learner.ExportOptimizers(states, error), "warm-up exports Adam state");
        const auto& actor = states.at("actor");
        const int updates = step / 3;
        const double rate = config.learning_rate * std::min(1.0, updates / 3.0);
        Check(actor.step_count == updates && std::abs(actor.learning_rate - rate) < 1e-10,
              "actor rate follows policy updates and stops at the configured rate");
        for (const auto* name : {"q1", "q2"})
            Check(states.at(name).step_count == step && states.at(name).learning_rate == config.learning_rate,
                  "critic rate and update count remain unchanged");
        return states;
    };
    first.Step(batch, noise);
    first.Step(batch, noise);
    check(first, 3);
    const auto saved = check(first, 4);
    rl::Td3Learner resumed(Networks(obs, act, hidden, 1), obs, act, config, 1);
    std::string error;
    Check(resumed.ImportOptimizers(saved, error), "restore warm-up optimizer state");
    resumed.RestoreCounters(first.Counters());
    for (int step = 5; step <= 12; ++step) check(resumed, step);

    // Under a schedule the actor ramps to the rate the critics have then
    rl::Td3Learner scheduled(Networks(obs, act, hidden, 1), obs, act, config, 1);
    for (int step = 1; step <= 12; ++step) {
        const double rate = 1e-3 * (1.0 - step / 20.0);
        scheduled.SetLearningRate(rate);
        const bool moved = scheduled.Step(batch, noise).policy_updated;
        std::map<std::string, OptimizerState> states;
        Check(scheduled.ExportOptimizers(states, error), "a scheduled warm-up exports Adam state: " + error);
        const double share = moved ? std::min(1.0, (step / 3) / 3.0) : 1.0;
        Check(states.at("q1").learning_rate == rate && states.at("q2").learning_rate == rate &&
                  states.at("actor").learning_rate == rate * share && scheduled.LearningRate() == rate,
              "warm-up takes its share of the schedule's rate at step " + std::to_string(step));
    }
}

// ------------------------------------------------------- A small task

// Reach: the observation is (x, target) with x, target in [-1, 1]; the action
// moves x by up to 0.2; the reward is -|x - target|; 20 steps an episode
// (a time limit: truncated). Random play earns about -9; reaching and
// holding the target earns above -3.
rl::TrainingEnvironment Reach(int copies) {
    struct State {
        std::vector<float> x, target;
        std::vector<int> t;
        uint64_t rng = 1;
        float Uniform() {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<float>((rng >> 40) & 0xFFFFFF) / float(0xFFFFFF) * 2.0f - 1.0f;
        }
        void Start(size_t i) {
            x[i] = Uniform();
            target[i] = Uniform();
            t[i] = 0;
        }
    };
    auto s = std::make_shared<State>();
    s->x.resize(copies);
    s->target.resize(copies);
    s->t.resize(copies);
    rl::TrainingEnvironment env;
    env.info.id = "Reach";
    env.info.name = "Reach";
    env.info.observation = {{"State", 2}};
    env.info.actions = {{.low = -1.0f, .high = 1.0f}};
    env.info.max_episode_steps = 20;
    env.count = copies;
    env.reset = [s](uint64_t seed, float* obs, std::string&) {
        s->rng = seed * 2654435761ull + 1;
        for (size_t i = 0; i < s->x.size(); ++i) {
            s->Start(i);
            obs[2 * i] = s->x[i];
            obs[2 * i + 1] = s->target[i];
        }
        return true;
    };
    env.step = [s](const float* actions, const plugin::PluginEnvironmentStepBuffers& out, std::string&) {
        for (size_t i = 0; i < s->x.size(); ++i) {
            s->x[i] = std::clamp(s->x[i] + 0.2f * std::clamp(actions[i], -1.0f, 1.0f), -1.5f, 1.5f);
            out.rewards[i] = -std::abs(s->x[i] - s->target[i]);
            out.terminated[i] = 0;
            out.truncated[i] = ++s->t[i] >= 20;
            if (out.truncated[i]) {
                out.final_observations[2 * i] = s->x[i];
                out.final_observations[2 * i + 1] = s->target[i];
                s->Start(i);
            }
            out.observations[2 * i] = s->x[i];
            out.observations[2 * i + 1] = s->target[i];
        }
        return true;
    };
    return env;
}

rl::Td3Config ReachConfig() {
    rl::Td3Config c;
    c.total_timesteps = 5000;
    c.buffer_size = 10000;
    c.learning_starts = 500;
    c.batch_size = 64;
    c.learning_rate = 1e-3f;
    c.report_every = 500;
    c.seed = 7;
    return c;
}

struct Run {
    bool ok = false;
    std::string error;
    std::vector<rl::OffPolicyUpdateMetrics> reports;
};

Run TrainReach(rl::Td3Config config, int copies, rl::Td3TrainedState* trained = nullptr) {
    SeedCurrentArrayFireRandomEngine(5);
    rl::Td3Trainer trainer(Reach(copies), Networks(2, 1, 32, 2), config);
    Run run;
    run.ok = trainer.Train(
        [&](const rl::OffPolicyUpdateMetrics& m) {
            run.reports.push_back(m);
            if (m.report == 2) {
                rl::ActorCopy copy;
                std::string why;
                Check(trainer.CopyPolicy(copy, why) && !copy.parameters.empty() && copy.normalizer,
                      "the actor can be copied between reports: " + why);
            }
        },
        run.error);
    if (trained && run.ok) Check(trainer.TakeTrained(*trained, run.error), "a run's networks can be taken: " + run.error);
    return run;
}

void CheckHealth() {
    std::vector<float> a(40), q1(20), q2(20);
    const auto sample = [&]() {
        return rl::PolicyHealthSample{Tensor({20, 2}, a.data()), Tensor({20, 1}, q1.data()),
                                      Tensor({20, 1}, q2.data())};
    };
    for (size_t i = 0; i < 20; ++i) {
        a[2 * i] = i < 19 ? -1.0f : 0.0f;
        a[2 * i + 1] = i % 2 ? 1.0f : -1.0f;
        q1[i] = i % 2 ? 3.0f : 1.0f;
        q2[i] = i % 2 ? 1.0f : 3.0f;
    }
    auto batch = sample();
    const auto h = batch.Take();
    Check(h && h->Concentrated() && std::abs(h->lower - 0.95f) < 1e-5f &&
              std::abs(h->upper - 0.5f) < 1e-5f && std::abs(h->near_limit - 0.975f) < 1e-5f,
          "one saturated dimension is visible even with a balanced second dimension");
    Check(h && h->q1 == 2.0f && h->q2 == 2.0f && h->critic_gap == 2.0f,
          "opposing critic differences do not cancel");
    Check(!batch.Take(), "a report cannot reuse a previous sample");
    for (size_t i = 0; i < 20; ++i) a[2 * i] = i % 2 ? 1.0f : -1.0f;
    const auto balanced = sample().Take();
    Check(balanced && !balanced->Concentrated() && balanced->near_limit == 1.0f,
          "reaching both bounds is different from staying at one");
    rl::PolicyHealthSample tiny{Tensor({1, 2}, a.data()), Tensor({1, 1}, q1.data()), Tensor({1, 1}, q2.data())};
    const auto one = tiny.Take();
    Check(one && !one->Concentrated() && one->near_limit == 1.0f, "one row cannot trigger a warning");
}

void CheckReach() {
    rl::Td3TrainedState trained;
    const Run run = TrainReach(ReachConfig(), 1, &trained);
    Check(run.ok, "TD3 trains on Reach: " + run.error);
    if (run.reports.empty()) return;
    const auto& first = run.reports.front();
    const auto& last = run.reports.back();
    Check(!first.policy_health || first.updates > 0, "no actor diagnostics during warm-up");
    Check(last.policy_health && last.policy_health->rows == static_cast<size_t>(ReachConfig().batch_size) &&
              last.policy_health->dimensions == 1 && std::isfinite(last.policy_health->critic_gap) &&
              last.policy_health->critic_gap >= 0.0f, "latest policy batch contributes a critic comparison");
    std::printf("Reach: return %.6f at %lld steps -> %.6f at %lld (%lld updates, critic %.8f, actor %.8f, %.0f steps/s, %s)\n",
                first.mean_episode_return, static_cast<long long>(first.timesteps), last.mean_episode_return,
                static_cast<long long>(last.timesteps), static_cast<long long>(last.updates), last.critic_loss,
                last.actor_loss, last.steps_per_second, last.compute_path.c_str());
    Check(!first.learning && first.updates == 0, "no update before learning starts");
    Check(last.timesteps == 5000 && last.updates == 5000 - 500, "one gradient step a step after learning starts");
    Check(last.mean_episode_return > -3.0f, "TD3 learns to reach the target: mean return " +
                                                std::to_string(last.mean_episode_return));
    Check(last.buffer_size == 5000 && last.buffer_capacity == 10000 && last.buffer_bytes == 10000ull * 7 * 4,
          "the report says how full the buffer is");
    Check(last.ent_coef == 0.0f && last.ent_coef_loss == 0.0f, "TD3 reports no entropy weight");
    Check(trained.networks.actor && trained.networks.actor_target && trained.networks.q1_target && trained.normalizer &&
              trained.optimizers.count("actor") && trained.optimizers.count("q1") && trained.optimizers.count("q2"),
          "what a run leaves: the networks, the statistics and the optimizers");

    rl::Td3Config short_config = ReachConfig();
    short_config.total_timesteps = 1500;
    const Run a = TrainReach(short_config, 1), b = TrainReach(short_config, 1);
    Check(a.ok && b.ok && !a.reports.empty() && a.reports.size() == b.reports.size() &&
              a.reports.back().critic_loss == b.reports.back().critic_loss &&
              a.reports.back().mean_episode_return == b.reports.back().mean_episode_return,
          "one seed, one run");
    rl::Td3Config quiet = short_config;
    quiet.action_noise = false;
    const Run c = TrainReach(quiet, 1);
    Check(c.ok && !c.reports.empty() && c.reports.back().critic_loss != a.reports.back().critic_loss,
          "no exploration noise is another run");

    rl::Td3Config copies_config = ReachConfig();
    copies_config.total_timesteps = 2000;
    const Run four = TrainReach(copies_config, 4);
    Check(four.ok && !four.reports.empty() && four.reports.back().timesteps == 2000 &&
              four.reports.back().updates == (2000 - 500) / 4,
          "four copies: a step is four transitions, one gradient step each");

    rl::Td3Config normalized = ReachConfig();
    normalized.total_timesteps = 1500;
    normalized.normalize_observations = true;
    const Run norm = TrainReach(normalized, 1);
    Check(norm.ok && !norm.reports.empty() && std::isfinite(norm.reports.back().critic_loss),
          "normalised observations train: " + norm.error);
}

void CheckRefusals() {
    const auto refused = [](rl::TrainingEnvironment env, rl::Td3Config config, const std::string& says) {
        rl::Td3Trainer trainer(std::move(env), Networks(2, 1, 8, 1), config);
        std::string error;
        const bool ok = trainer.Train({}, error);
        Check(!ok && error.find(says) != std::string::npos, "refused (" + says + "): " + error);
    };
    rl::TrainingEnvironment discrete = Reach(1);
    discrete.info.actions = {{.choices = 2}};
    refused(discrete, ReachConfig(), "TD3 learns continuous actions");
    rl::TrainingEnvironment unbounded = Reach(1);
    unbounded.info.actions[0].high = std::numeric_limits<float>::infinity();
    refused(unbounded, ReachConfig(), "bounded actions");
    rl::Td3Config no_delay = ReachConfig();
    no_delay.policy_delay = 0;
    refused(Reach(1), no_delay, "at least 1");
    rl::Td3Config negative = ReachConfig();
    negative.actor_warmup_updates = -1;
    refused(Reach(1), negative, "actor warm-up");
    rl::Td3Config rising = ReachConfig();
    rising.rate_schedule = rl::RateSchedule::Linear;
    rising.final_rate = 2.0f * rising.learning_rate;
    refused(Reach(1), rising, "final rate must not be above the learning rate");
    rl::Td3Config no_noise = ReachConfig();
    no_noise.action_noise_std = 0.0f;
    refused(Reach(1), no_noise, "noise std must be above 0");
    rl::Td3Config huge = ReachConfig();
    // The uint32 replay index limit is checked before any device allocation.
    huge.buffer_size = 2'000'000'000'000;  // 64 TB
    refused(Reach(1), huge, "The replay buffer exceeds the supported row, column or byte range.");
}

// ------------------------------------------------------- numbers that are not finite

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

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

// A learner's weights that are not finite end its run before the environment gets an action of them
void CheckNumbersThatAreNotFinite() {
    // ---- TD3's own weights: its six networks
    {
        rl::Td3Learner learner(Networks(2, 1, 8, 1), 2, 1, ReachConfig(), 1);
        CheckWeightsHoldEveryNetwork(learner, "TD3");
    }
    // ---- A learning rate that blows the weights up, once the run learns (after its first report): it
    // ends without a second one, and Reach is never asked for a step with an action that is not a number
    {
        auto not_finite = std::make_shared<int>(0);
        rl::TrainingEnvironment env = Reach(1);
        env.step = [step = env.step, not_finite](const float* actions, const plugin::PluginEnvironmentStepBuffers& out,
                                                 std::string& error) {
            if (!std::isfinite(actions[0])) ++*not_finite;
            return step(actions, out, error);
        };
        rl::Td3Config wild = ReachConfig();
        wild.learning_rate = 1e30f;
        SeedCurrentArrayFireRandomEngine(5);
        rl::Td3Trainer trainer(std::move(env), Networks(2, 1, 32, 2), wild);
        std::vector<int64_t> reports;
        std::string error;
        const bool ok = trainer.Train([&](const rl::OffPolicyUpdateMetrics& m) { reports.push_back(m.timesteps); }, error);
        Check(!ok && !trainer.Loop().EndedOnEnvironmentNumber() && Has(error, "The networks became NaN/inf after report 1 (") &&
                  reports == std::vector<int64_t>{500} && *not_finite == 0,
              "a TD3 run whose weights blow up ends without another report, and its environment gets no action that is "
              "not a number (" + std::to_string(reports.size()) + " reports, " + std::to_string(*not_finite) + " such actions): " +
                  error);
    }
}

// ------------------------------------------------------- InvertedPendulum

rl::TrainingEnvironment Adapt(std::shared_ptr<EnvironmentBatch> batch) {
    rl::TrainingEnvironment env;
    env.info = batch->Info();
    env.count = batch->Count();
    env.reset = [batch](uint64_t seed, float* obs, std::string& error) { return batch->Reset(seed, obs, error); };
    env.step = [batch](const float* actions, const cyxwiz::plugin::PluginEnvironmentStepBuffers& out,
                       std::string& error) { return batch->Step(actions, out, error); };
    return env;
}

void CheckPendulum(const std::filesystem::path& plugin) {
    auto& manager = plugin::PluginManager::Instance();
    std::string error;
    Check(manager.LoadPlugin(plugin, &error), "the MuJoCo plugin loads: " + error);
    if (!manager.InitializePlugin("com.cyxwiz.simulation.mujoco")) {
        Check(false, "the MuJoCo plugin starts");
        return;
    }
    {
        auto made = PluginEnvironmentRegistry::Instance().Create("com.cyxwiz.simulation.mujoco:InvertedPendulum-v5", {}, 1,
                                                                error);
        Check(made != nullptr, "InvertedPendulum: " + error);
        if (!made) return;
        std::shared_ptr<EnvironmentBatch> batch(std::move(made));
        // SB3 defaults (RL Zoo's noise) with a smaller buffer; the trained
        // actor plays its own actions, as playback acts
        rl::Td3Config c;
        c.total_timesteps = 25000;
        c.buffer_size = 100000;
        c.learning_starts = 1000;
        c.report_every = 2500;
        c.seed = 1;
        SeedCurrentArrayFireRandomEngine(1);
        rl::Td3Trainer trainer(Adapt(batch), Networks(4, 1, 256, 2), c);
        const bool ok = trainer.Train(
            [&](const rl::OffPolicyUpdateMetrics& m) {
                std::printf("  InvertedPendulum %6lld steps  return %.4f  length %.4f  critic %.8f  actor %.8f  %5.0f steps/s\n",
                            static_cast<long long>(m.timesteps), m.mean_episode_return, m.mean_episode_length,
                            m.critic_loss, m.actor_loss, m.steps_per_second);
            },
            error);
        Check(ok, "InvertedPendulum trains: " + error);
        rl::Td3TrainedState trained;
        if (!ok || !trainer.TakeTrained(trained, error)) return;
        const auto& info = batch->Info();
        std::vector<float> obs(4), final_obs(4), reward(1), action(1);
        std::vector<uint8_t> terminated(1), truncated(1);
        const plugin::PluginEnvironmentStepBuffers out{obs.data(), reward.data(), terminated.data(), truncated.data(),
                                                       final_obs.data()};
        for (uint64_t episode = 0; episode < 3; ++episode) {
            Check(batch->Reset(100 + episode, obs.data(), error), "the pendulum resets: " + error);
            double total = 0.0;
            for (int step = 0; step < 1000; ++step) {
                const float a = Host(trained.networks.actor->Forward(Tensor({1, 4}, obs.data())))[0];
                action[0] = info.actions[0].low + 0.5f * (a + 1.0f) * (info.actions[0].high - info.actions[0].low);
                if (!batch->Step(action.data(), out, error)) break;
                total += reward[0];
                if (terminated[0] || truncated[0]) break;
            }
            std::printf("  played: return %.0f\n", total);
            Check(total >= 950.0, "the trained actor balances the pendulum: return " + std::to_string(total));
        }
    }
    manager.UnloadPlugin("com.cyxwiz.simulation.mujoco");
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return EXIT_FAILURE;
    try {
        CheckHealth();
        CheckSb3Steps(argv[0]);
        CheckActorWarmup(argv[0]);
        CheckRefusals();
        CheckNumbersThatAreNotFinite();
        CheckReach();
        if (argc > 1) CheckPendulum(std::filesystem::absolute(argv[1]));
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    // Every joint Adam step the learner made had the tensor count the placement plan asks with
    if (cyxwiz::rl::JointAdamStepMismatchesForTesting() != 0) {
        std::printf("FAIL: %lld joint Adam steps differ from the count in rl/joint_adam_steps.h\n",
                    cyxwiz::rl::JointAdamStepMismatchesForTesting());
        ++failures;
    }
    if (failures == 0) std::printf("test_td3_trainer: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
