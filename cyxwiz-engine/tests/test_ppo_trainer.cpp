// The Engine's PPO trainer (core/rl/ppo_trainer) learns, headless:
// CartPole-v1 (built in, discrete) reaches a mean return of 475 over 100
// episodes and stops there, the same seed gives the same first updates,
// normalised observations and rewards train, bad setups are refused with the
// reason, and every update says how it ran (fused kernels on a provider, or
// ArrayFire operations); a provider failing mid-run moves the run to ArrayFire
// operations and it trains on; a gradient that becomes NaN ends the run with
// the reason and the last good update's networks. With a MuJoCo plugin folder as the argument it also
// trains InvertedPendulum-v5 (continuous) to 950. Stop is checked through
// RLTrainingRun (test_rl_graph_training).
//
//   test_ppo_trainer [<MuJoCo plugin folder>]
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device.

#include "../src/core/compute_path_record.h"
#include "../src/core/executable_model.h"
#include "../src/core/rl/ppo_trainer.h"
#include "../src/core/rl_graph_compile.h"
#include "../src/core/rl_placement_plan.h"
#include "../src/plugin/plugin_manager.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "../../tests/unit/opencl_mlp_ceiling_override.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "computation_truth/expected_compute_path.h"
#include "computation_truth/test_device_selection.h"

#include <arrayfire.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;
// CYXWIZ_EXPECT_PATH: the provider every RL op must have run on (unset: none required)
cyxwiz::test::ExpectedComputePath g_expected;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

using namespace cyxwiz;
using cyxwiz::plugin::EnvironmentBatch;
using cyxwiz::plugin::PluginEnvironmentRegistry;

// Stable-Baselines3's MlpPolicy: two hidden layers of 64 with tanh,
// orthogonal weights (gain sqrt 2, the output layer output_gain: 0.01 for the
// policy, 1 for the value) and zero biases.
std::unique_ptr<IExecutableModel> Mlp(size_t in, size_t out, float output_gain) {
    auto model = std::make_shared<SequentialModel>();
    model->Add<LinearModule>(in, 64);
    model->Add<TanhModule>();
    model->Add<LinearModule>(64, 64);
    model->Add<TanhModule>();
    model->Add<LinearModule>(64, out);
    auto executable = std::make_unique<SequentialExecutableModel>(model);
    rl::InitializeLikeStableBaselines3(*executable, output_gain);
    return executable;
}

// The registry's batch as the trainer's environment
rl::TrainingEnvironment Adapt(std::shared_ptr<EnvironmentBatch> batch) {
    rl::TrainingEnvironment env;
    env.info = batch->Info();
    env.count = batch->Count();
    env.reset = [batch](uint64_t seed, float* obs, std::string& error) { return batch->Reset(seed, obs, error); };
    env.step = [batch](const float* actions, const cyxwiz::plugin::PluginEnvironmentStepBuffers& out,
                       std::string& error) { return batch->Step(actions, out, error); };
    return env;
}

std::shared_ptr<EnvironmentBatch> Make(const std::string& key, int count) {
    std::string error;
    auto batch = PluginEnvironmentRegistry::Instance().Create(key, {}, count, error);
    Check(batch != nullptr, key + ": " + error);
    return std::shared_ptr<EnvironmentBatch>(std::move(batch));
}

struct Outcome {
    bool ok = false;
    std::string error;
    std::vector<rl::PpoUpdateMetrics> updates;
};

Outcome Train(const std::string& key, int copies, rl::PpoConfig config, float target, uint64_t init_seed,
              const std::function<void(const rl::PpoUpdateMetrics&)>& after_update = {}) {
    Outcome outcome;
    config.target_return = target;
    auto batch = Make(key, copies);
    if (!batch) return outcome;
    SeedCurrentArrayFireRandomEngine(init_seed);
    const auto& info = batch->Info();
    const size_t outputs = info.OneChoice() ? static_cast<size_t>(info.ChoiceCount()) : static_cast<size_t>(info.ActionSize());
    rl::PpoTrainer trainer(Adapt(batch), Mlp(info.ObservationSize(), outputs, 0.01f), Mlp(info.ObservationSize(), 1, 1.0f),
                           config);
    outcome.ok = trainer.Train(
        [&](const rl::PpoUpdateMetrics& m) {
            outcome.updates.push_back(m);
            if (after_update) after_update(m);
            if (m.update % 25 == 0 || m.mean_episode_return >= target)
                std::printf("  %s update %4d  steps %7lld  return %7.1f  len %6.1f  pg %.4f  v %.4f  kl %.4f  ev %.3f  %6.0f steps/s\n",
                            key.c_str(), m.update, static_cast<long long>(m.timesteps), m.mean_episode_return,
                            m.mean_episode_length, m.policy_loss, m.value_loss, m.approx_kl, m.explained_variance,
                            m.steps_per_second);
        },
        outcome.error);
    return outcome;
}

// CYXWIZ_EXPECT_PATH=registry: the CartPole run as a Strict + path run of the
// Engine. Its placement plan is built for the test's device before training
// (a plan with a Strict blocker is a refused run: the test fails with the
// refusal), and after training the plan is joined with what ran: the record
// must show no part off its expected path and no declined call.
RLTrainingConfiguration CartPolePlanConfig(const rl::PpoConfig& ppo, int copies) {
    RLTrainingConfiguration c;
    c.algorithm = RLAlgorithm::PPO;
    c.copies = copies;
    c.observation_size = 4;
    c.policy_outputs = 2;
    c.environment.actions = {{.choices = 2}};
    c.ppo = ppo;
    for (auto* layers : {&c.policy_layers, &c.value_layers}) {  // the test's Mlp: 64 tanh, 64 tanh
        for (int i = 0; i < 2; ++i) {
            CompiledLayer dense;
            dense.type = gui::NodeType::Dense;
            dense.units = 64;
            layers->push_back(dense);
            CompiledLayer tanh;
            tanh.type = gui::NodeType::Tanh;
            layers->push_back(tanh);
        }
    }
    return c;
}

// RL Zoo's tuned CartPole-v1 PPO (lr and clip constant instead of linear)
rl::PpoConfig CartPoleConfig(uint64_t seed) {
    rl::PpoConfig config;
    config.total_timesteps = 200000;
    config.n_steps = 32;
    config.batch_size = 256;
    config.n_epochs = 20;
    config.learning_rate = 1e-3f;
    config.gamma = 0.98f;
    config.gae_lambda = 0.8f;
    config.loss.ent_coef = 0.0f;
    config.seed = seed;
    return config;
}

void CheckCartPole() {
    const std::string key = "cyxwiz.builtin:CartPole-v1";
    // Strict + path (CYXWIZ_EXPECT_PATH=registry): the run's plan, and its preflight
    const ExecutionDeviceContext context = CaptureCurrentExecutionDeviceContext(ExecutionPolicy::StrictPath);
    ExecutionPlacementPlan plan;
    if (g_expected.registry) {
        plan = BuildRLExecutionPlacementPlan(CartPolePlanConfig(CartPoleConfig(1), 8), context);
        Check(plan.IsStrictlyExecutable(),
              "Strict + path refuses the run before it starts: " + plan.StrictBlockerSummary());
        if (!plan.IsStrictlyExecutable()) return;  // a refused run trains nothing
    }
    const auto start = std::chrono::steady_clock::now();
    const auto outcome = [&]() {
        // Under Strict + path a provider failure stops the run
        std::optional<ScopedNeuralProviderFailurePolicy> strict;
        if (g_expected.registry) strict.emplace(NeuralProviderFailurePolicy::Fail);
        return Train(key, 8, CartPoleConfig(1), 475.0f, 1);
    }();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Check(outcome.ok, "CartPole trains: " + outcome.error);
    const bool reached = !outcome.updates.empty() && outcome.updates.back().reached_target &&
                         outcome.updates.back().mean_episode_return >= 475.0f && outcome.updates.back().episodes >= 100;
    Check(reached, "CartPole reaches a mean return of 475 within 200000 steps, and the run stops there");
    Check(!outcome.updates.empty() && !outcome.updates.back().compute_path.empty(),
          "an update says how it ran");
    if (!outcome.updates.empty()) std::printf("CartPole-v1 ran as %s\n", outcome.updates.back().compute_path.c_str());
    // Every part of the path is named: the networks, Adam, and PPO's three ops
    if (!outcome.updates.empty()) {
        const auto& parts = outcome.updates.back().compute_parts;
        bool named = parts.size() == 5 && parts[0].what == "networks" && parts[1].what == "Adam" &&
                     parts[2].what == "PPO sample" && parts[3].what == "PPO loss" && parts[4].what == "PPO GAE";
        Check(named, "the compute path lists the networks, Adam and PPO's sample, loss and GAE");
        const std::string& path = outcome.updates.back().compute_path;
        // Parts that run the same way share one entry ("Adam, PPO sample, ...: <provider>")
        Check(path.find("Adam") != std::string::npos && path.find("PPO sample") != std::string::npos &&
                  path.find("PPO loss") != std::string::npos && path.find("PPO GAE") != std::string::npos,
              "and says so in words: " + path);
        // CYXWIZ_EXPECT_PATH: each of them on the named provider, or the test fails
        if (g_expected.set && !g_expected.registry)
            Check(cyxwiz::test::ReportComputePathViolations(
                      g_expected, cyxwiz::test::ComputePathViolations(parts, g_expected.provider_id), "CartPole-v1"),
                  "every RL op ran on " + g_expected.provider_id);
        // CYXWIZ_EXPECT_PATH=registry: the run's record, judged as a Strict +
        // path run is at its end
        if (g_expected.registry) {
            const ComputePathRecord record = JoinComputePathRecord(plan, parts, context, true);
            std::printf("record (%s on %s): %s\n", record.policy.c_str(), record.requested_device.c_str(),
                        ComputePathRecordLine(record).c_str());
            for (const auto& row : record.rows)
                if (row.counted || row.deviation) std::printf("  %s\n", ComputePathRecordRowText(row).c_str());
            Check(record.policy == "strict_path" && record.rows.size() >= 5,
                  "the record is a Strict + path run's, with the networks, Adam and PPO's three ops");
            Check(cyxwiz::test::ReportComputePathViolations(g_expected, ComputePathRecordViolations(record), "CartPole-v1"),
                  "the record shows no part off its expected path and no declined call");
            Check(cyxwiz::test::ReportComputePathViolations(
                      g_expected, cyxwiz::test::RegistryPathViolations(parts, NeuralTargetOfExecutionContext(context).platform),
                      "CartPole-v1"),
                  "every part the registry of record requires on a provider ran there");
        }
    }
    if (!outcome.updates.empty())
        std::printf("CartPole-v1: mean return %.1f after %lld steps (%d updates, %.0f s)\n",
                    outcome.updates.back().mean_episode_return, static_cast<long long>(outcome.updates.back().timesteps),
                    outcome.updates.back().update, seconds);

    // The same seeds give the same first updates: bit for bit on the CPU, CUDA and
    // OpenCL. On oneAPI ArrayFire's a^T b matrix product gives different last bits run
    // to run (scripts/arrayfire_probes/oneapi_signed_zero, Iris Xe), so there the
    // updates agree closely: last-bit differences stay near 1e-5 over the updates, and
    // one near-tie action flipped in a 256-step batch moves a loss by about 4e-3.
    auto short_config = CartPoleConfig(5);
    short_config.total_timesteps = 3 * 8 * 32;
    const auto a = Train(key, 8, short_config, 1e9f, 9);
    const auto b = Train(key, 8, short_config, 1e9f, 9);
    const bool bitwise = af::getActiveBackend() != AF_BACKEND_ONEAPI;
    const auto agree = [bitwise](float x, float y) {
        return bitwise ? x == y : std::fabs(x - y) <= 1e-2f * std::fmax(1e-3f, std::fmax(std::fabs(x), std::fabs(y)));
    };
    bool same = a.updates.size() == 3 && b.updates.size() == 3;
    std::string losses;
    for (size_t i = 0; i < 3 && i < a.updates.size() && i < b.updates.size(); ++i) {
        same = same && agree(a.updates[i].policy_loss, b.updates[i].policy_loss) &&
               agree(a.updates[i].value_loss, b.updates[i].value_loss);
        char line[160];
        std::snprintf(line, sizeof line, " [%.9g %.9g | %.9g %.9g]", a.updates[i].policy_loss, b.updates[i].policy_loss,
                      a.updates[i].value_loss, b.updates[i].value_loss);
        losses += line;
    }
    Check(same, std::string(bitwise ? "the same seeds give the same first three updates"
                                    : "the same seeds give closely the same first three updates (oneAPI)") +
                    " (policy | value loss per update:" + losses + ")");

    // Normalised observations and rewards (VecNormalize) train too
    auto normalised = short_config;
    normalised.normalize_observations = normalised.normalize_rewards = true;
    const auto c = Train(key, 8, normalised, 1e9f, 9);
    bool finite = c.ok && c.updates.size() == 3;
    for (const auto& u : c.updates) finite = finite && std::isfinite(u.policy_loss) && std::isfinite(u.value_loss);
    Check(finite, "with normalised observations and rewards the first three updates are finite: " + c.error);
    Check(c.ok && c.updates.back().value_loss != b.updates.back().value_loss,
          "normalised rewards change what the value network learns");
}

// The device's provider failing mid-run (every call fails from the third
// update on): the run moves to ArrayFire operations, says so in each update's
// compute path, and trains on. Needs the fused kernels (CUDA with the NVIDIA
// provider); elsewhere there is nothing to fail.
void CheckFallbackMidRun() {
    auto config = CartPoleConfig(7);
    config.total_timesteps = 6 * 8 * 32;
    const auto outcome = Train("cyxwiz.builtin:CartPole-v1", 8, config, 1e9f, 7, [](const rl::PpoUpdateMetrics& m) {
        if (m.update == 2) SetNeuralProvidersDisabledForTesting(true);
    });
    SetNeuralProvidersDisabledForTesting(false);
    const bool fused = !outcome.updates.empty() && outcome.updates.front().compute_path.rfind("fused", 0) == 0;
    // On CUDA with a provider installed the fused kernels must run: not running them is a failure, not a skip
    const bool provider_on_cuda =
        af::getActiveBackend() == AF_BACKEND_CUDA && !NeuralProviderRegistry::Instance().List().empty();
    if (!fused) {
        Check(!provider_on_cuda, "a CUDA run with a provider installed uses the fused kernels: " +
                                     (outcome.updates.empty() ? outcome.error : outcome.updates.front().compute_path));
        // CYXWIZ_EXPECT_PATH: the fused kernels were required, so there is something to check
        const bool fused_required =
            !cyxwiz::test::RequiredProvider(g_expected, GpuOperationFamily::FusedMlp,
                                            CaptureCurrentNeuralDeviceTarget().platform)
                 .empty();
        Check(!fused_required, "CYXWIZ_EXPECT_PATH=" + g_expected.name + ", but the run does not use the fused kernels: " +
                                   (outcome.updates.empty() ? outcome.error : outcome.updates.front().compute_path));
        if (!provider_on_cuda && !fused_required)
            std::printf("mid-run provider failure not checked: the run does not use the fused kernels here\n");
        return;
    }
    Check(outcome.ok && outcome.updates.size() == 6, "the run goes on after its provider fails: " + outcome.error);
    if (outcome.updates.size() != 6) return;
    const std::string& before = outcome.updates[1].compute_path;
    const std::string& after = outcome.updates.back().compute_path;
    Check(before.rfind("fused", 0) == 0, "before the failure the run uses the fused kernels: " + before);
    Check(after.find("ArrayFire operations (the fused kernels failed") != std::string::npos &&
              after.find("Adam: ArrayFire, per tensor") != std::string::npos,
          "after it, each update says it runs on ArrayFire operations: " + after);
    Check(after.find("turned off for this run after a provider failure") != std::string::npos &&
              !outcome.updates.back().compute_parts.empty() &&
              outcome.updates.back().compute_parts.front().reason == "provider_latched",
          "and that this run's latch turned the provider off (provider_latched): " + after);
    bool finite = true;
    for (const auto& u : outcome.updates) finite = finite && std::isfinite(u.policy_loss) && std::isfinite(u.value_loss);
    Check(finite, "every update's losses stay finite across the fallback");
}

// On OpenCL, the provider's ceiling (rows x weights) set below CartPole's
// minibatch: the run plans its networks once, from every call it will send,
// and never fails a call. Set below the pair's minibatch but above each
// network's own: the networks run fused one by one. Set below a network's own
// minibatch (its rollout forwards still under it): the run is on ArrayFire
// from the start, in the "declined" words with the provider's detail, never
// "failed" and no latch; Compile's forecast for the same graph says the same.
void CheckCeilingPlans() {
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    const NeuralDeviceTarget target = CaptureCurrentNeuralDeviceTarget();
    if (target.platform != DeviceType::OPENCL || NeuralProviderRegistry::Instance().ListServing(target).empty()) {
        std::printf("ceiling plans not checked: no OpenCL provider on this device\n");
        return;
    }
    auto config = CartPoleConfig(3);
    config.total_timesteps = 2 * 8 * 32;
    const RLTrainingConfiguration graph = CartPolePlanConfig(config, 8);
    const auto run = [&](size_t ceiling, rl_device::NetworkForecast& forecast) {
        const OpenclMlpCeilingOverride low(ceiling);
        forecast = ForecastRLNetworks(graph, target.platform, target.device_id);
        return Train("cyxwiz.builtin:CartPole-v1", 8, config, 1e9f, 3);
    };
    // The pair's minibatch is 2,277,376 rows x weights; the policy's alone
    // 1,146,880, the value network's 1,130,496
    rl_device::NetworkForecast split_forecast;
    const auto split = run(1500000, split_forecast);
    Check(split.ok && split.updates.size() == 2, "a run with the pair declined trains: " + split.error);
    if (!split.updates.empty()) {
        const std::string& path = split.updates.back().compute_path;
        std::printf("ceiling 1,500,000: %s\n", path.c_str());
        Check(path.rfind("fused small-network kernels (cyxwiz.opencl-cell)", 0) == 0,
              "the pair declined, each network taken: the networks run fused, one by one: " + path);
    }
    Check(split_forecast.fused && split_forecast.provider_id == "cyxwiz.opencl-cell",
          "and Compile forecasts them fused: " + split_forecast.why);

    rl_device::NetworkForecast forecast;
    const auto declined = run(100000, forecast);
    Check(declined.ok && declined.updates.size() == 2, "a run whose minibatch is declined trains: " + declined.error);
    if (declined.updates.empty()) return;
    const auto& last = declined.updates.back();
    std::printf("ceiling 100,000: %s\n", last.compute_path.c_str());
    const std::string words = "ArrayFire operations (policy network: cyxwiz.opencl-cell declined this network: this "
                              "call is 1,146,880 rows x weights; above 100,000 the provider is slower than ArrayFire";
    Check(declined.updates.front().compute_path.rfind(words, 0) == 0 && last.compute_path.rfind(words, 0) == 0,
          "from the first update on, the networks are on ArrayFire in the declined words: " + last.compute_path);
    Check(last.compute_path.find("failed") == std::string::npos &&
              last.compute_path.find("turned off for this run") == std::string::npos,
          "a declined call is not a failure and latches nothing: " + last.compute_path);
    Check(!last.compute_parts.empty() && last.compute_parts.front().reason == "opencl_provider_above_retention_ceiling",
          "the networks' part carries the provider's reason: " +
              (last.compute_parts.empty() ? std::string() : last.compute_parts.front().reason));
    std::printf("forecast: %s\n  %s\n", forecast.why.c_str(), forecast.detail.c_str());
    Check(!forecast.fused && forecast.reason == "opencl_provider_above_retention_ceiling" &&
              last.compute_path.rfind("ArrayFire operations (" + forecast.why + ")", 0) == 0,
          "Compile's forecast names the same network, provider and detail as the run: " + forecast.why);
#endif
}

// The fused networks' size limit (rl/learner_networks.h), set by the test
// between CartPole's two networks' minibatch calls (the policy's 1,146,880
// rows x weights at 256 rows, the value network's 1,130,496): the run plans
// its networks on ArrayFire from the start, by design, in the limit's words,
// never "failed" and with no latch. Under Strict + path its plan is not
// refused for them and its record keeps them on the expected path; on a GPU
// Compile's forecast says the same words. A test's limit applies on every
// device family, so this runs everywhere.
void CheckSizeLimitPlans() {
    auto config = CartPoleConfig(3);
    config.total_timesteps = 2 * 8 * 32;
    const RLTrainingConfiguration graph = CartPolePlanConfig(config, 8);
    const NeuralDeviceTarget target = CaptureCurrentNeuralDeviceTarget();
    const ExecutionDeviceContext context = CaptureCurrentExecutionDeviceContext(ExecutionPolicy::StrictPath);
    SetFusedWorkLimitForTesting(FusedWorkConsumer::RlNetworks, 1140000);
    const auto outcome = Train("cyxwiz.builtin:CartPole-v1", 8, config, 1e9f, 3);
    const rl_device::NetworkForecast forecast = ForecastRLNetworks(graph, target.platform, target.device_id);
    const ExecutionPlacementPlan plan = BuildRLExecutionPlacementPlan(graph, context);
    ResetFusedWorkLimitsForTesting();
    Check(outcome.ok && outcome.updates.size() == 2, "a run above the size limit trains: " + outcome.error);
    if (outcome.updates.empty()) return;
    const auto& last = outcome.updates.back();
    std::printf("size limit 1,140,000: %s\n", last.compute_path.c_str());
    const std::string words = "policy network: 1,146,880 rows x weights per call. The fused small-network kernels are "
                              "faster up to 1,140,000 rows x weights (a reference figure from a GTX 1050 Ti; Verify "
                              "measures your GPU)";
    Check(outcome.updates.front().compute_path.rfind("ArrayFire operations (" + words + ")", 0) == 0 &&
              last.compute_path.rfind("ArrayFire operations (" + words + ")", 0) == 0,
          "from the first update on, the networks are on ArrayFire in the limit's words: " + last.compute_path);
    Check(last.compute_path.find("failed") == std::string::npos &&
              last.compute_path.find("turned off for this run") == std::string::npos,
          "the limit is not a failure and latches nothing: " + last.compute_path);
    Check(!last.compute_parts.empty() && last.compute_parts.front().reason == "dense_chain_above_ceiling" &&
              last.compute_parts.front().provider_id.empty() && last.compute_parts.front().declined == 0,
          "the networks' part carries the limit's reason, and no provider was asked: " +
              (last.compute_parts.empty() ? std::string() : last.compute_parts.front().reason));
    // The run's record, judged as a Strict + path run's at its end
    const ComputePathRecord record = JoinComputePathRecord(plan, last.compute_parts, context, true);
    const auto row = std::find_if(record.rows.begin(), record.rows.end(),
                                  [](const ComputePathRecordRow& r) { return r.what == "networks"; });
    std::printf("record: %s\n", ComputePathRecordLine(record).c_str());
    Check(row != record.rows.end() && !row->deviation, "the networks' row is no deviation");
    for (const auto& violation : ComputePathRecordViolations(record))
        Check(violation.rfind("networks", 0) != 0, "the networks are no Strict + path violation: " + violation);
    if (target.platform == DeviceType::CPU) return;  // ArrayFire is the CPU's path anyway
    const auto entry = std::find_if(plan.entries.begin(), plan.entries.end(),
                                    [](const BackendPlacementEntry& e) { return e.node_name == "networks"; });
    Check(entry != plan.entries.end() && entry->path_reason == "dense_chain_above_ceiling" && !IsStrictPathBlocker(*entry),
          "Strict + path does not refuse the run for its networks above the limit");
    Check(row != record.rows.end() && row->size_limited && row->detail == words,
          "the record keeps them within the path's design, with why: " +
              (row == record.rows.end() ? std::string() : ComputePathRecordRowText(*row)));
    Check(forecast.above_limit && forecast.why == words,
          "Compile's forecast names the same network and size as the run: " + forecast.why);
}

// The values of a set of tensors, by name, read to the host
std::map<std::string, std::vector<float>> Values(const std::map<std::string, Tensor>& tensors) {
    std::map<std::string, std::vector<float>> out;
    for (const auto& [name, tensor] : tensors) {
        if (tensor.NumElements() == 0) {
            out[name];
            continue;
        }
        const float* data = tensor.ReadData<float>();
        out[name].assign(data, data + tensor.NumElements());
    }
    return out;
}

// An optimizer's Adam moments (float tensors), without its per-tensor step
// counters (compared through step_count)
std::map<std::string, std::vector<float>> Moments(const OptimizerState& state) {
    std::map<std::string, Tensor> moments;
    for (const auto& [key, tensor] : state.tensors)
        if (key.rfind("first_moment/", 0) == 0 || key.rfind("second_moment/", 0) == 0) moments.emplace(key, tensor);
    return Values(moments);
}

bool SameStats(const rl::RunningMeanStd& a, const rl::RunningMeanStd& b) {
    return a.mean == b.mean && a.var == b.var && a.count == b.count;
}

// A gradient that becomes NaN (rewards turned NaN from the third update's
// rollout on) ends the run at update 3 with the reason, and everything the
// trainer hands over stays as it was after update 2: both networks, the log
// standard deviations, the three optimizers' state and the observation and
// reward statistics (which the bad rollout had already learned from). A run of
// exactly two updates with the same seeds is the reference for the networks
// and optimizers (bit for bit on the CPU, CUDA and OpenCL; on oneAPI only the
// step counts are compared); the policy and the statistics are compared with
// this run's own copy at update 2, on every backend.
void CheckNonFiniteGradientStops() {
    auto batch = Make("cyxwiz.builtin:CartPole-v1", 4);
    if (!batch) return;
    // after_second / stats_after_second: the policy and its statistics as
    // CopyPolicy gives them after update 2 of this run
    const auto run = [&batch](int64_t timesteps, bool nan_after_two, std::map<std::string, std::vector<float>>* after_second,
                              std::unique_ptr<rl::VecNormalize>* stats_after_second, int& updates, std::string& error,
                              rl::PpoTrainedState& state, bool& ended_on_nan) {
        auto config = CartPoleConfig(5);
        config.total_timesteps = timesteps;
        config.normalize_observations = true;
        config.normalize_rewards = true;
        rl::TrainingEnvironment env = Adapt(batch);
        auto step = env.step;
        auto steps = std::make_shared<int>(0);
        env.step = [step, steps, nan_after_two](const float* actions,
                                                const cyxwiz::plugin::PluginEnvironmentStepBuffers& out,
                                                std::string& step_error) {
            if (!step(actions, out, step_error)) return false;
            if (nan_after_two && ++*steps > 2 * 32)
                for (int i = 0; i < 4; ++i) out.rewards[i] = std::numeric_limits<float>::quiet_NaN();
            return true;
        };
        SeedCurrentArrayFireRandomEngine(5);
        rl::PpoTrainer trainer(std::move(env), Mlp(4, 2, 0.01f), Mlp(4, 1, 1.0f), config);
        const bool ok = trainer.Train(
            [&](const rl::PpoUpdateMetrics& m) {
                updates = m.update;
                if (m.update != 2 || !after_second) return;
                rl::PpoPolicyCopy copy;
                std::string copy_error;
                Check(trainer.CopyPolicy(copy, copy_error), "the policy copies after update 2: " + copy_error);
                *after_second = Values(copy.parameters);
                if (stats_after_second) *stats_after_second = std::move(copy.normalizer);
            },
            error);
        ended_on_nan = trainer.EndedOnNonFiniteGradient();
        std::string take_error;
        Check(trainer.TakeTrained(state, take_error), "the networks can be taken: " + take_error);
        return ok;
    };

    std::map<std::string, std::vector<float>> after_second;
    std::unique_ptr<rl::VecNormalize> stats_after_second;
    int updates = 0;
    std::string error;
    rl::PpoTrainedState kept;
    bool ended_on_nan = false;
    const bool ok = run(5 * 4 * 32, true, &after_second, &stats_after_second, updates, error, kept, ended_on_nan);
    Check(!ok && ended_on_nan, "a NaN gradient ends the run: " + error);
    Check(error.find("gradient became NaN/inf at update 3") != std::string::npos,
          "the reason names the update: " + error);
    Check(updates == 2, "update 3 is not reported (" + std::to_string(updates) + " updates)");
    if (!kept.policy || !kept.value || !kept.normalizer) return;
    bool finite = true;
    for (auto* network : {kept.policy.get(), kept.value.get()})
        for (const auto& [name, values] : Values(network->GetParameters()))
            for (const float v : values) finite = finite && std::isfinite(v);
    Check(finite, "the kept networks are finite");
    Check(!after_second.empty() && Values(kept.policy->GetParameters()) == after_second,
          "the policy's weights stay as they were after update 2");
    // The bad rollout's NaN rewards were learned into the reward statistics
    // before the update failed; on every backend they are as at update 2
    Check(stats_after_second &&
              SameStats(kept.normalizer->ObservationStats(), stats_after_second->ObservationStats()) &&
              SameStats(kept.normalizer->ReturnStats(), stats_after_second->ReturnStats()),
          "the observation and reward statistics stay as they were after update 2");

    int reference_updates = 0;
    std::string reference_error;
    rl::PpoTrainedState reference;
    bool reference_nan = false;
    Check(run(2 * 4 * 32, false, nullptr, nullptr, reference_updates, reference_error, reference, reference_nan) &&
              reference_updates == 2,
          "a run of two updates is the reference: " + reference_error);
    if (!reference.value) return;

    bool steps_same = !reference.optimizers.empty() && kept.optimizers.size() == reference.optimizers.size();
    std::string steps;
    for (const auto& [name, state] : reference.optimizers) {
        const int kept_steps = kept.optimizers.count(name) ? kept.optimizers.at(name).step_count : -1;
        steps_same = steps_same && kept_steps == state.step_count;
        steps += " " + name + " " + std::to_string(kept_steps) + "/" + std::to_string(state.step_count);
    }
    Check(steps_same, "the optimizers' step counts are those after update 2 (kept/reference:" + steps + ")");
    if (af::getActiveBackend() == AF_BACKEND_ONEAPI) return;  // not bit for bit there (see CheckCartPole)

    Check(Values(kept.value->GetParameters()) == Values(reference.value->GetParameters()),
          "the value network stays as it was after update 2");
    Check(Values({{"log_std", kept.log_std}}) == Values({{"log_std", reference.log_std}}),
          "the log standard deviations stay as they were after update 2");
    bool optimizers_same = steps_same;
    for (const auto& [name, state] : reference.optimizers)
        optimizers_same = optimizers_same && kept.optimizers.count(name) &&
                          !Moments(state).empty() && Moments(kept.optimizers.at(name)) == Moments(state);
    Check(optimizers_same, "the optimizers' moments stay as they were after update 2");
}

// An environment that names its reward terms and endings. Every step pays 1 as "alive" and
// -0.25 x the copy's index as "cost". Copy 0 falls after 3 steps; the others are cut at 5.
rl::TrainingEnvironment NamedTermsEnvironment(int copies) {
    auto steps = std::make_shared<std::vector<int>>(static_cast<size_t>(copies), 0);
    rl::TrainingEnvironment env;
    env.info.id = "NamedTerms";
    env.info.name = "Named terms";
    env.info.observation = {{"State", 1}};
    env.info.actions = {{.choices = 2}};
    env.info.max_episode_steps = 5;
    env.info.reward_terms = {{"alive", "every step"}, {"cost", ""}};
    env.info.endings = {"fell", "never"};
    env.count = copies;
    env.reset = [steps](uint64_t, float* obs, std::string&) {
        for (size_t i = 0; i < steps->size(); ++i) {
            (*steps)[i] = 0;
            obs[i] = 0.0f;
        }
        return true;
    };
    env.step = [steps](const float*, const cyxwiz::plugin::PluginEnvironmentStepBuffers& out, std::string&) {
        for (size_t i = 0; i < steps->size(); ++i) {
            int& step = (*steps)[i];
            ++step;
            const float cost = -0.25f * static_cast<float>(i);
            out.rewards[i] = 1.0f + cost;
            if (out.reward_terms) {
                out.reward_terms[2 * i] = 1.0f;
                out.reward_terms[2 * i + 1] = cost;
            }
            const bool fell = i == 0 && step == 3;
            const bool cut = !fell && step == 5;
            out.terminated[i] = fell ? 1 : 0;
            out.truncated[i] = cut ? 1 : 0;
            if (out.ended_by) out.ended_by[i] = fell ? 0 : -1;
            if (fell || cut) {
                out.final_observations[i] = 0.1f * static_cast<float>(step);
                step = 0;
            }
            out.observations[i] = 0.1f * static_cast<float>(step);
        }
        return true;
    };
    return env;
}

// Where the return comes from: the trainer sums an environment's named reward terms per episode over the
// same last episodes as the mean return, and counts how they ended
void CheckRewardTerms() {
    rl::PpoConfig config;
    config.total_timesteps = 60;  // one rollout of 15 steps on 4 copies
    config.n_steps = 15;
    config.batch_size = 60;
    config.n_epochs = 1;
    config.seed = 3;
    SeedCurrentArrayFireRandomEngine(3);
    rl::PpoTrainer trainer(NamedTermsEnvironment(4), Mlp(1, 2, 0.01f), Mlp(1, 1, 1.0f), config);
    std::vector<rl::PpoUpdateMetrics> updates;
    std::string error;
    const bool ok = trainer.Train([&](const rl::PpoUpdateMetrics& m) { updates.push_back(m); }, error);
    Check(ok && updates.size() == 1, "PPO runs one update on the environment with named terms: " + error);
    if (updates.empty()) return;
    const auto& m = updates.back();
    // In 15 steps copy 0 ends 5 episodes of 3 steps, each other copy 3 episodes of 5 steps: 14 episodes
    const double alive = (5.0 * 3.0 + 9.0 * 5.0) / 14.0, cost = 3.0 * 5.0 * (-0.25 - 0.5 - 0.75) / 14.0;
    Check(m.episodes == 14 && m.reward_terms.size() == 2 && m.reward_terms[0].name == "alive" &&
              m.reward_terms[0].note == "every step" && m.reward_terms[1].name == "cost" && std::abs(m.reward_terms[0].per_episode - alive) < 1e-5 &&
              std::abs(m.reward_terms[1].per_episode - cost) < 1e-5,
          "an update carries each reward term's part of an episode: alive " +
              (m.reward_terms.size() == 2 ? std::to_string(m.reward_terms[0].per_episode) + ", cost " +
                                                std::to_string(m.reward_terms[1].per_episode)
                                          : std::string("(missing)")));
    Check(m.reward_terms.size() == 2 &&
              std::abs(m.reward_terms[0].per_episode + m.reward_terms[1].per_episode - m.mean_episode_return) < 1e-4f,
          "the parts add up to the mean return");
    Check(m.endings.size() == 3 && m.endings[0].name == rl::kEndingTimeLimit &&
              std::abs(m.endings[0].share - 9.0f / 14.0f) < 1e-6f && m.endings[1].name == "fell" &&
              std::abs(m.endings[1].share - 5.0f / 14.0f) < 1e-6f && m.endings[2].name == "never" &&
              m.endings[2].share == 0.0f,
          "an update says how the last episodes ended");
}

// A linear rate and an update that is undone: each update trains at the rate of the steps its rollout ends
// at, and when the third one's gradient is not a number the optimizers go back to the second's rate with the rest
void CheckLinearRateAndUndo() {
    rl::PpoConfig config;
    config.n_steps = 16;
    config.total_timesteps = 5 * 4 * 16;
    config.batch_size = 64;
    config.n_epochs = 2;
    config.learning_rate = 1e-3f;
    config.rate_schedule = rl::RateSchedule::Linear;
    config.seed = 3;
    const double first = config.learning_rate;
    for (const bool nan_after_two : {false, true}) {
        auto env = NamedTermsEnvironment(4);
        env.step = [step = env.step, steps = 0, nan_after_two](
                       const float* actions, const cyxwiz::plugin::PluginEnvironmentStepBuffers& out,
                       std::string& step_error) mutable {
            if (!step(actions, out, step_error)) return false;
            if (nan_after_two && ++steps > 2 * 16) out.rewards[0] = std::numeric_limits<float>::quiet_NaN();
            return true;
        };
        SeedCurrentArrayFireRandomEngine(3);
        rl::PpoTrainer trainer(std::move(env), Mlp(1, 2, 0.01f), Mlp(1, 1, 1.0f), config);
        std::vector<float> rates;
        std::string error;
        const bool ok = trainer.Train([&](const rl::PpoUpdateMetrics& m) { rates.push_back(m.learning_rate); }, error);
        std::vector<double> want;  // to 0, Stable-Baselines3's linear schedule: the last update is a step of size 0
        for (int update = 1; update <= (nan_after_two ? 2 : 5); ++update) want.push_back(first * (1.0 - update * 64 / 320.0));
        Check(ok != nan_after_two && trainer.EndedOnNonFiniteGradient() == nan_after_two && rates.size() == want.size(),
              "PPO trains with a linear rate (" + std::to_string(rates.size()) + " updates): " + error);
        for (size_t i = 0; i < std::min(rates.size(), want.size()); ++i)
            Check(rates[i] == static_cast<float>(want[i]), "update " + std::to_string(i + 1) + " trains at its own rate: " +
                                                               std::to_string(rates[i] * 1e3) + "e-3");
        rl::PolicyParts parts;
        std::string why;
        Check(trainer.Parts(parts, why) && parts.optimizers.size() == 2, "the optimizers are there: " + why);
        for (const auto& [name, state] : parts.optimizers)
            Check(state.learning_rate == want.back(),
                  "the " + name + " optimizer is left with the last good update's rate: " +
                      std::to_string(state.learning_rate * 1e3) + "e-3");
    }
}

void CheckRefusals() {
    auto batch = Make("cyxwiz.builtin:CartPole-v1", 2);
    if (!batch) return;
    std::string error;
    rl::PpoTrainer wrong_head(Adapt(batch), Mlp(4, 3, 0.01f), Mlp(4, 1, 1.0f), CartPoleConfig(0));
    Check(!wrong_head.Train(nullptr, error) && error.find("needs 2 (one per choice)") != std::string::npos,
          "a policy with the wrong number of outputs is refused: " + error);
    auto bad = CartPoleConfig(0);
    bad.batch_size = 0;
    rl::PpoTrainer no_batch(Adapt(batch), Mlp(4, 2, 0.01f), Mlp(4, 1, 1.0f), bad);
    Check(!no_batch.Train(nullptr, error) && error == "Rollout steps, batch size and epochs must each be at least 1.",
          "a batch size of 0 is refused");
    bad = CartPoleConfig(0);
    bad.rate_schedule = rl::RateSchedule::Linear;
    bad.final_rate = 2.0f * bad.learning_rate;
    rl::PpoTrainer rising(Adapt(batch), Mlp(4, 2, 0.01f), Mlp(4, 1, 1.0f), bad);
    Check(!rising.Train(nullptr, error) &&
              error == "The final rate must not be above the learning rate: a linear schedule goes down to it.",
          "a linear schedule that goes up is refused: " + error);
}

void CheckPendulum(const std::filesystem::path& plugin) {
    auto& manager = cyxwiz::plugin::PluginManager::Instance();
    std::string error;
    Check(manager.LoadPlugin(plugin, &error), "the MuJoCo plugin loads: " + error);
    if (!manager.InitializePlugin("com.cyxwiz.simulation.mujoco")) {
        Check(false, "the MuJoCo plugin starts");
        return;
    }
    // RL Zoo's InvertedPendulum PPO settings (SB3 defaults otherwise)
    rl::PpoConfig config;
    config.total_timesteps = 300000;
    config.n_steps = 512;
    config.batch_size = 64;
    config.n_epochs = 10;
    config.gamma = 0.999f;
    config.gae_lambda = 0.9f;
    config.learning_rate = 3e-4f;
    config.seed = 3;
    const auto start = std::chrono::steady_clock::now();
    const auto outcome = Train("com.cyxwiz.simulation.mujoco:InvertedPendulum-v5", 4, config, 950.0f, 3);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Check(outcome.ok, "InvertedPendulum trains: " + outcome.error);
    Check(!outcome.updates.empty() && outcome.updates.back().mean_episode_return >= 950.0f,
          "InvertedPendulum reaches a mean return of 950 within 300000 steps");
    if (!outcome.updates.empty())
        std::printf("InvertedPendulum-v5: mean return %.1f after %lld steps (%.0f s)\n",
                    outcome.updates.back().mean_episode_return,
                    static_cast<long long>(outcome.updates.back().timesteps), seconds);
    manager.UnloadPlugin("com.cyxwiz.simulation.mujoco");
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return EXIT_FAILURE;
    g_expected = cyxwiz::test::ReadExpectedComputePath();
    CheckRefusals();
    CheckRewardTerms();
    CheckNonFiniteGradientStops();
    CheckLinearRateAndUndo();
    CheckCartPole();
    CheckFallbackMidRun();
    CheckCeilingPlans();
    CheckSizeLimitPlans();
    if (argc > 1) CheckPendulum(std::filesystem::absolute(argv[1]));
    // Every joint Adam step the learner made had the tensor count the placement plan asks with
    if (cyxwiz::rl::JointAdamStepMismatchesForTesting() != 0) {
        std::printf("FAIL: %lld joint Adam steps differ from the count in rl/joint_adam_steps.h\n",
                    cyxwiz::rl::JointAdamStepMismatchesForTesting());
        ++failures;
    }
    if (failures == 0) std::printf("test_ppo_trainer: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
