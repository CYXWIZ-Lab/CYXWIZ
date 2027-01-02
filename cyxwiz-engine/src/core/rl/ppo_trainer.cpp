#include "ppo_trainer.h"

#include "joint_adam_steps.h"

#include "../optimizer_step.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "rl_common.h"

#include <cyxwiz/layers/linear.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/gradient_clipping.h>
#include <cyxwiz/sequential.h>

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace cyxwiz::rl {

namespace {

std::vector<float> Host(const Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

Tensor Rows(const std::vector<float>& values, size_t rows, size_t width) {
    return width == 0 ? Tensor({rows}, values.data()) : Tensor({rows, width}, values.data());
}

// 1 - Var(returns - values) / Var(returns), as Stable-Baselines3 reports it
float ExplainedVariance(const std::vector<float>& values, const std::vector<float>& returns) {
    const auto variance = [](const std::vector<double>& x) {
        const double mean = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
        double sum = 0.0;
        for (const double v : x) sum += (v - mean) * (v - mean);
        return sum / static_cast<double>(x.size());
    };
    std::vector<double> y(returns.begin(), returns.end()), residual(returns.size());
    for (size_t i = 0; i < returns.size(); ++i) residual[i] = static_cast<double>(returns[i]) - values[i];
    const double var_y = variance(y);
    return var_y == 0.0 ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(1.0 - variance(residual) / var_y);
}

std::map<std::string, Tensor> Clones(const std::map<std::string, Tensor>& tensors) {
    std::map<std::string, Tensor> out;
    for (const auto& [name, tensor] : tensors) out[name] = tensor.Clone();
    return out;
}

}  // namespace

void InitializeLikeStableBaselines3(IExecutableModel& model, float output_gain) {
    auto params = model.GetParameters();
    // the output layer: the weight matrix of the highest layer index ("layer<K>.weight")
    int last = -1;
    const auto layer_index = [](const std::string& name) {
        if (name.rfind("layer", 0) != 0) return -1;
        try {
            return std::stoi(name.substr(5));
        } catch (...) {
            return -1;
        }
    };
    for (const auto& [name, tensor] : params)
        if (tensor.Shape().size() == 2) last = std::max(last, layer_index(name));
    for (auto& [name, tensor] : params) {
        const auto shape = tensor.Shape();
        if (shape.size() == 2)
            tensor = OrthogonalWeights(shape[0], shape[1], layer_index(name) == last ? output_gain : std::sqrt(2.0f));
        else
            tensor = Tensor::Zeros(shape, DataType::Float32);
    }
    model.SetParameters(params);
}

PpoTrainer::PpoTrainer(TrainingEnvironment environment, std::unique_ptr<IExecutableModel> policy,
                       std::unique_ptr<IExecutableModel> value, PpoConfig config)
    : environment_(std::move(environment)), policy_(std::move(policy)), value_(std::move(value)),
      config_(std::move(config)) {
    const size_t act = static_cast<size_t>(std::max(environment_.info.ActionSize(), 1));
    const std::vector<float> init(act, config_.log_std_init);
    log_std_ = Tensor({act}, init.data());
    const auto adam = [this]() {
        return std::make_unique<AdamOptimizer>(config_.learning_rate, 0.9, 0.999, config_.adam_epsilon);
    };
    policy_optimizer_ = adam();
    value_optimizer_ = adam();
    log_std_optimizer_ = adam();
}

PpoTrainer::~PpoTrainer() = default;

bool PpoTrainer::TakeTrained(PpoTrainedState& out, std::string& error) {
    if (!policy_ || !value_ || !normalizer_) {
        error = "PPO has not trained a policy.";
        return false;
    }
    const auto state = [&error](const Optimizer& optimizer, OptimizerState& s) {
        return optimizer.ExportState(s, error);
    };
    std::map<std::string, OptimizerState> optimizers;
    if (!state(*policy_optimizer_, optimizers["policy"]) || !state(*value_optimizer_, optimizers["value"]) ||
        (!environment_.info.OneChoice() && !state(*log_std_optimizer_, optimizers["log_std"])))
        return false;
    out.optimizers = std::move(optimizers);
    policy_fused_.reset();  // they read the networks that move out
    value_fused_.reset();
    out.policy = std::move(policy_);
    out.value = std::move(value_);
    out.log_std = log_std_;
    out.normalizer = std::move(normalizer_);
    return true;
}

bool PpoTrainer::CopyPolicy(PpoPolicyCopy& out, std::string& error) {
    if (!policy_ || !normalizer_) {
        error = "PPO has no policy to copy yet.";
        return false;
    }
    out.parameters.clear();
    for (const auto& [name, tensor] : policy_->GetParameters()) out.parameters[name] = tensor.Clone();
    out.log_std = log_std_.NumElements() > 0 ? log_std_.Clone() : Tensor();
    out.normalizer = std::make_unique<VecNormalize>(*normalizer_);
    return true;
}

bool PpoTrainer::ContinueFrom(PpoTrainedState state, RunProgress progress, std::string& error) {
    const bool discrete = environment_.info.OneChoice();
    if (!state.normalizer || (!discrete && state.log_std.Shape() != log_std_.Shape())) {
        error = "the saved run's statistics are not of this policy";
        return false;
    }
    std::vector<std::pair<const char*, Optimizer*>> optimizers{{"policy", policy_optimizer_.get()},
                                                               {"value", value_optimizer_.get()}};
    if (!discrete) optimizers.push_back({"log_std", log_std_optimizer_.get()});  // a choice has no deviation
    if (!ImportOptimizerStates(optimizers, state.optimizers, error)) return false;
    if (!discrete) log_std_ = state.log_std;
    continue_normalizer_ = std::move(state.normalizer);
    continue_ = std::move(progress);
    return true;
}

bool PpoTrainer::Parts(PolicyParts& out, std::string& error, bool optimizers) {
    if (!policy_ || !normalizer_) {
        error = "PPO has no policy to keep yet.";
        return false;
    }
    const bool discrete = environment_.info.OneChoice();
    out = {};
    out.networks = {{"policy", policy_.get()}, {"value", value_.get()}};
    if (!discrete) out.tensors = {{"log_std", log_std_}};
    out.normalizer = normalizer_.get();
    if (!optimizers) return true;
    if (!policy_optimizer_->ExportState(out.optimizers["policy"], error) ||
        !value_optimizer_->ExportState(out.optimizers["value"], error))
        return false;
    return discrete || log_std_optimizer_->ExportState(out.optimizers["log_std"], error);
}

bool PpoTrainer::CheckSetup(std::string& error) const {
    const auto& info = environment_.info;
    if (!policy_ || !value_) error = "PPO needs a policy network and a value network.";
    else if (environment_.count < 1 || !environment_.reset || !environment_.step) error = "PPO needs an environment.";
    else if (config_.n_steps < 1 || config_.batch_size < 1 || config_.n_epochs < 1)
        error = "Rollout steps, batch size and epochs must each be at least 1.";
    else if (!(config_.learning_rate > 0.0f)) error = "The learning rate must be above 0.";
    else if (const std::string rate =
                 RateScheduleProblem(config_.rate_schedule, config_.learning_rate, config_.final_rate);
             !rate.empty())
        error = rate + ".";
    else if (!(config_.gamma > 0.0f && config_.gamma <= 1.0f) || !(config_.gae_lambda >= 0.0f && config_.gae_lambda <= 1.0f))
        error = "Gamma must be in (0, 1] and the GAE lambda in [0, 1].";
    else if (!(config_.clip_observations > 0.0f) || !(config_.clip_rewards > 0.0f))
        error = "The observation and reward clips must be above 0.";
    else if (const std::string cannot = CannotLearn(info); !cannot.empty()) error = info.name + " " + cannot + ".";
    return error.empty();
}

bool PpoTrainer::Train(const std::function<void(const PpoUpdateMetrics&)>& on_update, std::string& error) {
    error.clear();
    ended_on_nonfinite_gradient_ = false;
    ended_on_failed_step_ = false;
    if (!CheckSetup(error)) return false;
    const auto& info = environment_.info;
    const bool discrete = info.OneChoice();
    const size_t n = static_cast<size_t>(environment_.count);
    const size_t obs_size = static_cast<size_t>(info.ObservationSize());
    const size_t act_size = static_cast<size_t>(info.ActionSize());
    const std::vector<float> low = info.ActionLow(), high = info.ActionHigh();
    const size_t policy_outputs = discrete ? static_cast<size_t>(info.ChoiceCount()) : act_size;
    const size_t steps = static_cast<size_t>(config_.n_steps);
    const size_t rollout = steps * n;
    SplitMix64 random(continue_ ? continue_->random : config_.seed ^ 0x5DEECE66Dull);

    std::vector<float> obs(n * obs_size), final_obs(n * obs_size), rewards(n), env_actions(n * act_size);
    std::vector<uint8_t> terminated(n), truncated(n);
    EpisodeTermLog term_log(environment_.info, n);
    const plugin::PluginEnvironmentStepBuffers out{obs.data(),       rewards.data(),              terminated.data(),
                                                   truncated.data(), final_obs.data(),            term_log.RewardTermsBuffer(),
                                                   term_log.EndedByBuffer()};
    std::vector<float> value_buf(rollout), reward_buf(rollout), done_buf(rollout);
    const size_t host_width = obs_size + act_size + 2;
    std::vector<float> host_table(rollout * host_width);
    std::vector<size_t> cut;
    std::vector<float> last;
    std::vector<double> episode_return(n, 0.0);
    std::vector<int> episode_length(n, 0);
    std::deque<std::pair<float, int>> recent;  // the last 100 episodes
    PpoUpdateMetrics metrics;
    VecNormalizeSettings norm;
    norm.observations = config_.normalize_observations;
    norm.rewards = config_.normalize_rewards;
    norm.clip_observations = config_.clip_observations;
    norm.clip_rewards = config_.clip_rewards;
    norm.gamma = config_.gamma;
    normalizer_ = std::make_unique<VecNormalize>(n, obs_size, norm);

    // Small Dense/activation networks run whole on the device's provider: a
    // few launches per forward and backward instead of several per layer
    // (TOFIX206 3.2). Otherwise, or when a fused call fails, the layers run
    // as ArrayFire operations.
    // What this run's provider calls did, per op, for the compute path each
    // update reports; the run's own observer (its trace) still sees them all
    const NeuralDispatchTally tally;
    // The device family its calls ask for: the run's bound device
    const DeviceType device = CaptureCurrentNeuralDeviceTarget().platform;
    // This run's latch for PPO's own ops (sampling, loss, GAE): one that
    // fails stays on ArrayFire until the run ends, as a fused network and the
    // joint Adam step do. The next run starts on the provider again.
    const ScopedPpoProviderRun ppo_run;
    // Planned once from every call the run sends (learner_networks.h): both
    // networks in one launch, one by one when the provider declines the pair,
    // or both on ArrayFire (one path to report)
    PlannedNetworks planned = PlanNetworks(PpoNetworkCalls(n, steps, static_cast<size_t>(config_.batch_size)),
                                           {policy_.get(), value_.get()});
    network_route_ = planned.route;
    policy_fused_.reset();
    value_fused_.reset();
    if (!planned.fused.empty()) {
        policy_fused_ = std::move(planned.fused[0]);
        value_fused_ = std::move(planned.fused[1]);
    }
    spdlog::info("PPO: the networks run as {}", network_route_.text);
    const auto forward = [this](IExecutableModel& model, std::unique_ptr<FusedMlp>& fused, const Tensor& x,
                                bool keep) -> Tensor {
        if (fused) {
            try {
                return fused->Forward(x, keep);
            } catch (const std::exception& e) {
                RethrowProviderRouteError(e);
                spdlog::warn("PPO: the fused network failed ({}); ArrayFire operations from now on", e.what());
                fused.reset();  // this network only: its forward and backward stay on one path
                network_route_ = FailedNetworkRoute(e);
            }
        }
        return model.Forward(x);
    };
    // One Adam pass (and clip) for the policy, the value network and log_std
    // together when the device's provider runs it (TOFIX206 3.2 C); else, or
    // once it fails, each optimizer steps per tensor as before.
    auto* policy_adam = dynamic_cast<AdamOptimizer*>(policy_optimizer_.get());
    auto* value_adam = dynamic_cast<AdamOptimizer*>(value_optimizer_.get());
    auto* log_std_adam = dynamic_cast<AdamOptimizer*>(log_std_optimizer_.get());
    AdamRoute adam_route;  // an optimizer that is not plain Adam turns it off at the first step
    // x: the minibatch's input, to run the layers' own forward when the
    // fused backward fails (the layers have no forward of it cached)
    const auto backward = [this](IExecutableModel& model, std::unique_ptr<FusedMlp>& fused, const Tensor& x,
                                 const Tensor& grad) -> std::map<std::string, Tensor> {
        if (fused) {
            try {
                return fused->Backward(grad);
            } catch (const std::exception& e) {
                RethrowProviderRouteError(e);
                spdlog::warn("PPO: the fused network failed ({}); ArrayFire operations from now on", e.what());
                fused.reset();
                network_route_ = FailedNetworkRoute(e);
                model.Forward(x);
            }
        }
        model.Backward(grad);
        return model.GetGradients();
    };
    // Both networks over the same rows (the rollout's observations, a
    // minibatch): one launch forward and two backward for the two when both
    // are fused (TOFIX206 3.2 B2), unless the plan sends them one by one. A
    // failed pair call leaves each network on its own launches (and its own
    // fallback) from then on.
    bool pair_ok = !planned.one_by_one;
    const auto unpair = [&pair_ok](const std::exception& e) {
        RethrowProviderRouteError(e);
        spdlog::warn("PPO: the two networks in one launch failed ({}); one network per launch from now on", e.what());
        pair_ok = false;
    };
    const auto forward_both = [&](const Tensor& x, bool keep) -> std::pair<Tensor, Tensor> {
        if (pair_ok && policy_fused_ && value_fused_) {
            try {
                return FusedMlp::ForwardPair(*policy_fused_, *value_fused_, x, keep);
            } catch (const std::exception& e) {
                unpair(e);
            }
        }
        Tensor head = forward(*policy_, policy_fused_, x, keep);
        return {std::move(head), forward(*value_, value_fused_, x, keep)};
    };
    const auto backward_both = [&](const Tensor& x, const Tensor& policy_grad, const Tensor& value_grad)
        -> std::pair<FusedMlp::Gradients, FusedMlp::Gradients> {
        if (pair_ok && policy_fused_ && value_fused_) {
            try {
                return FusedMlp::BackwardPair(*policy_fused_, policy_grad, *value_fused_, value_grad);
            } catch (const std::exception& e) {
                unpair(e);  // each network's own Backward reads what the kept pair forward left it
            }
        }
        auto policy_grads = backward(*policy_, policy_fused_, x, policy_grad);
        return {std::move(policy_grads), backward(*value_, value_fused_, x, value_grad)};
    };

    LoopCopies copies{obs, nullptr, episode_return, episode_length};
    try {
        if (continue_) {  // a run that goes on
            if (!normalizer_->RestoreObservationStats(continue_normalizer_->ObservationStats())) {
                error = "the saved run's observation statistics are of another size";
                return false;
            }
            if (!ContinueCopies(environment_, *continue_, random, *normalizer_, term_log, copies, error)) return false;
            metrics.timesteps = continue_->timesteps;
            metrics.update = continue_->updates;
            metrics.episodes = continue_->episodes;
            recent = continue_->recent;
            progress_ = std::move(continue_);
            continue_.reset();
            continue_normalizer_.reset();
        } else {
            if (!environment_.reset(config_.seed, obs.data(), error)) return false;
            normalizer_->Reset(obs.data());
        }
        if (before_first_step_ && !before_first_step_(error)) return false;

        while (metrics.timesteps < config_.total_timesteps && !stop_) {
            // The observation statistics before this update's rollout learns
            // from it: a non-finite gradient in the update puts them back with
            // the networks (the rollout's NaN observations or rewards are in them)
            const VecNormalize normalizer_before = *normalizer_;
            // What the layers draw in this update (Dropout's masks) follows
            // from the seed and the update alone
            SeedCurrentArrayFireRandomEngine(LayerSeed(config_.seed, metrics.update));
            const auto update_start = std::chrono::steady_clock::now();
            double paused_seconds = 0.0;  // left out of the update's speed
            policy_->SetTraining(false);
            value_->SetTraining(false);
            // ---- Collect n_steps from every copy
            if (learning_) learning_->store(false, std::memory_order_relaxed);
            for (size_t t = 0; t < steps; ++t) {
                if (paused_) {
                    const auto pause_start = std::chrono::steady_clock::now();
                    while (paused_ && !stop_) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    paused_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - pause_start).count();
                }
                if (stop_) break;
                const Tensor obs_t = Rows(obs, n, obs_size);
                const auto [head, value] = forward_both(obs_t, false);
                if (head.Shape() != std::vector<size_t>{n, policy_outputs}) {
                    error = "The policy network gives " + std::to_string(head.NumElements() / std::max<size_t>(n, 1)) +
                            " outputs per observation; " + info.name + " needs " + std::to_string(policy_outputs) +
                            (discrete ? " (one per choice)." : " (one per action).");
                    return false;
                }
                if (value.NumElements() != n) {
                    error = "The value network must give one value per observation.";
                    return false;
                }
                const uint64_t sample_seed = random.Next();
                // One read for the step: the values, log-probabilities and actions (one launch on a
                // provider, TOFIX206 3.2 B)
                const Tensor step = PpoSampleStep(head, value, log_std_, discrete, sample_seed);
                const float* values = step.ReadData<float>();
                const float* logps = values + n;
                const float* actions = logps + n;
                for (size_t i = 0; i < n * act_size; ++i) {
                    float a = actions[i];
                    if (!discrete) a = std::clamp(a, low[i % act_size], high[i % act_size]);
                    env_actions[i] = a;
                }
                const size_t row = t * n;
                // Pack each transition while the original observations and sampled
                // (unclipped) actions are available. Only values also feed GAE.
                for (size_t i = 0; i < n; ++i) {
                    float* record = host_table.data() + (row + i) * host_width;
                    std::copy_n(obs.data() + i * obs_size, obs_size, record);
                    std::copy_n(actions + i * act_size, act_size, record + obs_size);
                    record[obs_size + act_size] = logps[i];
                    record[obs_size + act_size + 1] = values[i];
                }
                std::copy_n(values, n, value_buf.begin() + row);

                if (!environment_.step(env_actions.data(), out, error)) {
                    // The rollout it failed in is left out, its observations too, as a Stop leaves one
                    // out. The networks were not touched by it: the run ends as its last update left it
                    *normalizer_ = normalizer_before;
                    ended_on_failed_step_ = true;
                    return false;
                }
                term_log.Step(terminated.data(), truncated.data());
                for (size_t i = 0; i < n; ++i) {  // what the environment paid, for the episode's return
                    episode_return[i] += rewards[i];
                    ++episode_length[i];
                }
                normalizer_->Step(obs.data(), rewards.data(), terminated.data(), truncated.data(), final_obs.data());
                // A cut episode is worth what its last observation is worth
                cut.clear();
                for (size_t i = 0; i < n; ++i)
                    if (truncated[i] && !terminated[i]) cut.push_back(i);  // a time limit, as SB3 bootstraps
                if (!cut.empty()) {
                    last.resize(cut.size() * obs_size);
                    for (size_t k = 0; k < cut.size(); ++k)
                        std::copy_n(final_obs.begin() + cut[k] * obs_size, obs_size, last.begin() + k * obs_size);
                    const auto last_values = Host(forward(*value_, value_fused_, Rows(last, cut.size(), obs_size), false));
                    for (size_t k = 0; k < cut.size(); ++k) rewards[cut[k]] += config_.gamma * last_values[k];
                }
                for (size_t i = 0; i < n; ++i) {
                    const bool done = terminated[i] || truncated[i];
                    reward_buf[row + i] = rewards[i];
                    done_buf[row + i] = done ? 1.0f : 0.0f;
                    if (done) {
                        recent.emplace_back(static_cast<float>(episode_return[i]), episode_length[i]);
                        if (recent.size() > 100) recent.pop_front();
                        ++metrics.episodes;
                        episode_return[i] = 0.0;
                        episode_length[i] = 0;
                    }
                }
                metrics.timesteps += static_cast<int64_t>(n);
            }
            if (stop_) {  // a cut rollout is left out: its observations too
                *normalizer_ = normalizer_before;
                break;
            }

            // ---- Advantages and returns
            if (learning_) learning_->store(true, std::memory_order_relaxed);
            const Tensor last_values = forward(*value_, value_fused_, Rows(obs, n, obs_size), false);
            Tensor advantages, returns;
            ComputeGae(Rows(reward_buf, steps, n), Rows(value_buf, steps, n), Rows(done_buf, steps, n),
                       last_values.Reshape({n}), config_.gamma, config_.gae_lambda, advantages, returns);
            const auto returns_host = Host(returns);
            // The rollout as one [rollout, width] table on the device (the
            // host's columns go up in one piece)
            const size_t width = host_width + 2;
            const Tensor table = Tensor::Cat({Rows(host_table, rollout, host_width), advantages.Reshape({rollout, 1}),
                                              returns.Reshape({rollout, 1})},
                                             1);
            const af::array table_array = table.GetSemanticArray();
            // Every epoch's shuffled order, uploaded once per update (TOFIX206 3.2 B2)
            const size_t epochs = static_cast<size_t>(config_.n_epochs);  // at least 1 (CheckSetup)
            std::vector<unsigned> orders(rollout * epochs);
            for (size_t e = 0; e < epochs; ++e) {
                unsigned* order = orders.data() + e * rollout;
                std::iota(order, order + rollout, 0u);
                for (size_t i = rollout; i > 1; --i) std::swap(order[i - 1], order[random.Next() % i]);
            }
            const af::array orders_device(static_cast<dim_t>(orders.size()), orders.data());

            // ---- The networks and optimizers as this update starts, copied: a
            // non-finite gradient in it puts them back (the weights stay at
            // the last good update)
            const auto policy_before = Clones(policy_->GetParameters());
            const auto value_before = Clones(value_->GetParameters());
            const Tensor log_std_before = log_std_.Clone();
            std::map<std::string, OptimizerState> optimizers_before;
            {
                std::string export_error;
                const std::pair<const char*, Optimizer*> optimizers[] = {
                    {"policy", policy_optimizer_.get()}, {"value", value_optimizer_.get()}, {"log_std", log_std_optimizer_.get()}};
                for (const auto& [name, optimizer] : optimizers) {
                    OptimizerState& state = optimizers_before[name];
                    if (!optimizer->ExportState(state, export_error)) {
                        error = std::string("PPO: the ") + name + " optimizer's state cannot be kept: " + export_error;
                        return false;
                    }
                    for (auto& [key, tensor] : state.tensors) tensor = tensor.Clone();
                }
            }

            const auto undo_update = [&]() {
                policy_->SetParameters(policy_before);
                value_->SetParameters(value_before);
                log_std_ = log_std_before;
                *normalizer_ = normalizer_before;
                std::string import_error;
                if (!policy_optimizer_->ImportState(optimizers_before.at("policy"), import_error) ||
                    !value_optimizer_->ImportState(optimizers_before.at("value"), import_error) ||
                    !log_std_optimizer_->ImportState(optimizers_before.at("log_std"), import_error))
                    spdlog::warn("PPO: the optimizers' state was not put back: {}", import_error);
            };

            // ---- A schedule's rate for this update, on all three optimizers (one
            // joint step takes one rate). From the steps with this rollout's
            // among them, as Stable-Baselines3 counts them: the last update
            // trains at the final rate itself. Set after the copies above, so
            // that undoing the update puts the rate back with the moments
            if (config_.rate_schedule == RateSchedule::Linear) {
                const double rate = LinearRate(config_.learning_rate, config_.final_rate,
                                               ProgressLeft(metrics.timesteps, config_.total_timesteps));
                for (Optimizer* optimizer : {policy_optimizer_.get(), value_optimizer_.get(), log_std_optimizer_.get()})
                    optimizer->SetLearningRate(rate);
            }

            // ---- K epochs of minibatches
            policy_->SetTraining(true);
            value_->SetTraining(true);
            Tensor statistics_sum, last_statistics;  // on the device until the update ends
            int minibatches = 0;
            for (size_t epoch = 0; epoch < epochs && !stop_; ++epoch) {
                for (size_t start = 0; start < rollout && !stop_; start += static_cast<size_t>(config_.batch_size)) {
                    const size_t end = std::min(rollout, start + static_cast<size_t>(config_.batch_size));
                    // The minibatch's rows gathered into a table of their own: each
                    // of its columns is a contiguous run the provider reads in place
                    const double first = static_cast<double>(epoch * rollout + start);
                    const af::seq its_rows(first, first + static_cast<double>(end - start) - 1.0);
                    af::array rows_array = af::lookup(table_array, orders_device(its_rows), 0);
                    rows_array.eval();
                    const Tensor minibatch = Tensor::FromSemanticArray(rows_array, {end - start, width});
                    const auto column = [&minibatch](size_t from, size_t count) {
                        return minibatch.Slice(1, static_cast<int>(from), static_cast<int>(from + count));
                    };
                    PpoBatch batch;
                    batch.actions = column(obs_size, act_size);
                    batch.old_log_prob = column(obs_size + act_size, 1);
                    batch.old_values = column(obs_size + act_size + 1, 1);
                    batch.advantages = column(obs_size + act_size + 2, 1);
                    batch.returns = column(width - 1, 1);
                    const Tensor mb_obs = column(0, obs_size);
                    const auto [head, value] = forward_both(mb_obs, true);
                    const PpoLossResult r = discrete ? PpoCategoricalLoss(head, value, batch, config_.loss)
                                                     : PpoGaussianLoss(head, log_std_, value, batch, config_.loss);
                    auto [policy_grads, value_grads] = backward_both(mb_obs, r.grad_policy_output, r.grad_value_output);
                    std::map<std::string, Tensor> log_std_grads;
                    if (!discrete) log_std_grads["log_std"] = r.grad_log_std;
                    bool stepped = false;
                    if (adam_route.together) {
                        auto policy_params = policy_->GetParameters();
                        auto value_params = value_->GetParameters();
                        std::map<std::string, Tensor> log_std_params{{"log_std", log_std_}};
                        std::vector<AdamOptimizer::Group> groups{{policy_adam, &policy_params, &policy_grads},
                                                                 {value_adam, &value_params, &value_grads}};
                        if (!discrete) groups.push_back({log_std_adam, &log_std_params, &log_std_grads});
                        // The step it makes against the count the placement plan asks with
                        NoteJointAdamStep("PPO",
                                          policy_grads.size() + value_grads.size() + (discrete ? 0 : log_std_grads.size()),
                                          PpoAdamTensors(policy_params.size(), value_params.size(), !discrete));
                        if (StepAdamTogether(adam_route, groups, config_.max_grad_norm, "PPO")) {
                            policy_->SetParameters(policy_params);
                            value_->SetParameters(value_params);
                            if (!discrete) log_std_ = log_std_params.at("log_std");
                            stepped = true;
                        }
                    }
                    // One global norm over every parameter, as one optimizer over all of them clips
                    if (!stepped && config_.max_grad_norm > 0.0f) {
                        std::map<std::string, Tensor> all;
                        for (auto& [k, g] : policy_grads) all["p:" + k] = g;
                        for (auto& [k, g] : value_grads) all["v:" + k] = g;
                        for (auto& [k, g] : log_std_grads) all["s:" + k] = g;
                        ClipGradientsByGlobalNormOnDevice(all, config_.max_grad_norm);
                        for (auto& [k, g] : policy_grads) g = all["p:" + k];
                        for (auto& [k, g] : value_grads) g = all["v:" + k];
                        for (auto& [k, g] : log_std_grads) g = all["s:" + k];
                    }
                    if (!stepped) {
                        ApplyOptimizerStep(*policy_, *policy_optimizer_, policy_grads, {});
                        ApplyOptimizerStep(*value_, *value_optimizer_, value_grads, {});
                        if (!discrete) {
                            std::map<std::string, Tensor> params{{"log_std", log_std_}};
                            log_std_optimizer_->Step(params, log_std_grads);
                            log_std_ = params.at("log_std");
                        }
                    }
                    statistics_sum = minibatches == 0 ? r.statistics : statistics_sum + r.statistics;
                    last_statistics = r.statistics;
                    ++minibatches;
                }
            }

            // A NaN or infinite gradient norm ends the run, as a non-finite
            // loss ends a supervised one. The weights are checked once per
            // update, not each minibatch's norm (no read per minibatch): with
            // Adam a non-finite gradient always leaves a non-finite weight
            // (inf / sqrt(inf) is NaN; the clip of an infinite norm scales the
            // infinite element by 0), and a finite one never does.
            if (minibatches > 0) {
                std::vector<Tensor> weights{log_std_};
                for (IExecutableModel* network : {policy_.get(), value_.get()})
                    for (const auto& [name, tensor] : network->GetParameters()) weights.push_back(tensor);
                if (NonFiniteCount(weights) > 0.0f) {
                    undo_update();
                    const int bad = metrics.update + 1;
                    error = "The gradient became NaN/inf at update " + std::to_string(bad) + "; the networks stay " +
                            (bad == 1 ? std::string("as they started")
                                      : "as they were after update " + std::to_string(bad - 1)) +
                            " (a learning rate too high, or NaN or infinite rewards or observations).";
                    ended_on_nonfinite_gradient_ = true;
                    return false;
                }
            }
            if (stop_) {  // a stopped update is not reported as one, nor kept
                undo_update();
                break;
            }
            ++metrics.update;
            // The path as it ran: the networks, then each op with the provider
            // the dispatch counted for it, or ArrayFire with the reason
            {
                // After an update the optimizers have stepped: the Adam part is known
                std::vector<ComputePathPart> ops;
                if (const auto adam = AdamPart(tally, device, adam_route)) ops.push_back(*adam);
                const std::pair<const char*, NeuralOp> ppo_ops[] = {
                    {"PPO sample", NeuralOp::PpoSample}, {"PPO loss", NeuralOp::PpoLoss}, {"PPO GAE", NeuralOp::PpoGae}};
                for (int k = 0; k < 3; ++k) {
                    ComputePathPart part = DispatchedPart(ppo_ops[k].first, tally, "PPO", ppo_ops[k].second, device);
                    if (ppo_run.IsOff(k)) MarkProviderLatched(part);  // this run's latch turned it off
                    ops.push_back(std::move(part));
                }
                metrics.compute_path = FormatComputePath(network_route_, ops);
                metrics.compute_parts = ComputePathParts(network_route_, ops, tally, device);
                metrics.missing_provider = network_route_.missing_provider;
            }
            metrics.learning_rate = static_cast<float>(policy_optimizer_->GetLearningRate());
            if (minibatches > 0) {  // the minibatches' mean, and the last one's loss
                const PpoLossStatistics mean = ReadPpoLossStatistics(statistics_sum, static_cast<float>(minibatches));
                metrics.policy_loss = mean.policy_loss;
                metrics.value_loss = mean.value_loss;
                metrics.entropy_loss = mean.entropy_loss;
                metrics.approx_kl = mean.approx_kl;
                metrics.clip_fraction = mean.clip_fraction;
                metrics.loss = ReadPpoLossStatistics(last_statistics).loss;
            }
            metrics.explained_variance = ExplainedVariance(value_buf, returns_host);
            if (recent.empty()) {
                metrics.mean_episode_return = metrics.mean_episode_length = std::numeric_limits<float>::quiet_NaN();
            } else {
                double r = 0.0, l = 0.0;
                for (const auto& [ret, len] : recent) {
                    r += ret;
                    l += len;
                }
                metrics.mean_episode_return = static_cast<float>(r / recent.size());
                metrics.mean_episode_length = static_cast<float>(l / recent.size());
            }
            metrics.reward_terms = term_log.RewardTerms();
            metrics.endings = term_log.Endings();
            if (!discrete) {
                const auto ls = Host(log_std_);
                double s = 0.0;
                for (const float v : ls) s += std::exp(v);
                metrics.std = static_cast<float>(s / ls.size());
            }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - update_start).count() - paused_seconds;
            metrics.steps_per_second = seconds > 0.0 ? static_cast<float>(rollout / seconds) : 0.0f;
            metrics.reached_target = recent.size() >= 100 && metrics.mean_episode_return >= config_.target_return;
            if (keep_progress_) {
                RunProgress now;
                now.timesteps = metrics.timesteps;
                now.updates = metrics.update;
                now.episodes = metrics.episodes;
                now.random = random.State();
                now.recent = recent;
                now.recent_terms = term_log.Recent();
                now.return_stats = normalizer_->ReturnStats();
                now.copies = NoteCopies(environment_, *normalizer_, term_log, copies, "PPO");
                progress_ = std::move(now);
            }
            if (on_update) on_update(metrics);
            if (metrics.reached_target) break;
        }
    } catch (const std::exception& e) {
        error = std::string("PPO training failed: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace cyxwiz::rl
