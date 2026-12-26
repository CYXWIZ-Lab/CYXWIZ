#include "off_policy_trainer.h"

#include "../optimizer_step.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/gradient_clipping.h>
#include <cyxwiz/rl/sac.h>
#include <cyxwiz/sequential.h>

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <thread>

namespace cyxwiz::rl {

namespace {

std::vector<float> Host(const Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

// Replay stores raw observations. The current and next observations from
// every sample in one update interval use the same VecNormalize statistics.
struct ReplayNormalization {
    af::array mean;
    af::array scale;
    double clip;

    Tensor Apply(const Tensor& observations) const {
        const auto rows = static_cast<unsigned>(observations.Shape()[0]);
        const auto m = af::tile(mean, rows, 1);
        const auto k = af::tile(scale, rows, 1);
        af::array out = af::clamp((observations.GetSemanticArray() - m) * k, -clip, clip);
        out.eval();
        return Tensor::FromSemanticArray(out, observations.Shape());
    }
};

ReplayNormalization PrepareNormalization(const VecNormalize& normalizer) {
    const auto& stats = normalizer.ObservationStats();
    const auto& s = normalizer.Settings();
    const size_t width = stats.mean.size();
    std::vector<float> mean(width), scale(width);
    for (size_t i = 0; i < width; ++i) {
        mean[i] = static_cast<float>(stats.mean[i]);
        scale[i] = static_cast<float>(1.0 / std::sqrt(stats.var[i] + s.epsilon));
    }
    return {af::array(1, static_cast<dim_t>(width), mean.data()),
            af::array(1, static_cast<dim_t>(width), scale.data()), s.clip_observations};
}

}  // namespace

// ---------------------------------------------------------------- shared pieces

void InitializeLikeTorchLinear(IExecutableModel& model) {
    auto params = model.GetParameters();
    // fan_in of each layer: its weight's columns ([out, in]); "layer<K>.weight" / "layer<K>.bias"
    std::map<std::string, size_t> fan_in;
    for (const auto& [name, tensor] : params) {
        const auto dot = name.rfind('.');
        if (dot != std::string::npos && name.substr(dot + 1) == "weight" && tensor.Shape().size() == 2)
            fan_in[name.substr(0, dot)] = tensor.Shape()[1];
    }
    for (auto& [name, tensor] : params) {
        const auto dot = name.rfind('.');
        const auto it = fan_in.find(dot == std::string::npos ? name : name.substr(0, dot));
        if (it == fan_in.end() || it->second == 0) continue;
        const float bound = 1.0f / std::sqrt(static_cast<float>(it->second));
        af::array u = (af::randu(af::dim4(static_cast<dim_t>(tensor.NumElements())), f32) * 2.0f - 1.0f) * bound;
        u.eval();
        // On the device, in the draws' row-major order (a copy to the host and back
        // was an unattributed host read)
        tensor = Tensor::FromRowMajorFlatArray(u, tensor.Shape());
    }
    model.SetParameters(params);
}

std::unique_ptr<Optimizer> OffPolicyAdam(float learning_rate) {
    return std::make_unique<AdamOptimizer>(learning_rate, 0.9, 0.999, 1e-8);
}

void CopyParameters(IExecutableModel& from, IExecutableModel& to) {
    std::map<std::string, Tensor> copy;
    for (const auto& [name, tensor] : from.GetParameters()) copy[name] = tensor.Clone();
    to.SetParameters(copy);
}

void PolyakUpdate(IExecutableModel& network, IExecutableModel& target, float tau) {
    auto params = network.GetParameters();
    auto targets = target.GetParameters();
    for (auto& [name, t] : targets) {
        const auto it = params.find(name);
        if (it == params.end())
            throw std::runtime_error("a target network's parameter " + name + " has no counterpart in its network");
        t = PolyakAverage(it->second, t, tau);
    }
    target.SetParameters(targets);
}

float FirstValue(const Tensor& t) { return Host(t).at(0); }

void StepOffPolicyOptimizers(const std::vector<OffPolicyUpdate>& updates, AdamRoute& adam, const char* learner,
                              size_t planned_tensors, float max_grad_norm) {
    if (adam.together) {
        size_t tensors = 0;
        for (const OffPolicyUpdate& u : updates) tensors += u.gradients ? u.gradients->size() : 0;
        NoteJointAdamStep(learner, tensors, planned_tensors);
        std::vector<std::map<std::string, Tensor>> params(updates.size());
        std::vector<AdamOptimizer::Group> groups;
        for (size_t i = 0; i < updates.size(); ++i) {
            const OffPolicyUpdate& u = updates[i];
            params[i] = u.model ? u.model->GetParameters() : *u.parameters;
            groups.push_back({dynamic_cast<AdamOptimizer*>(u.optimizer), &params[i], u.gradients});
        }
        if (StepAdamTogether(adam, groups, max_grad_norm, learner)) {
            for (size_t i = 0; i < updates.size(); ++i) {
                if (updates[i].model) updates[i].model->SetParameters(params[i]);
                else *updates[i].parameters = params[i];
            }
            return;
        }
    }
    // One global norm over every gradient, as one optimizer over all of them clips
    if (max_grad_norm > 0.0f) {
        std::map<std::string, Tensor> all;
        for (size_t i = 0; i < updates.size(); ++i)
            for (const auto& [k, g] : *updates[i].gradients) all[std::to_string(i) + ":" + k] = g;
        ClipGradientsByGlobalNormOnDevice(all, max_grad_norm);
        for (size_t i = 0; i < updates.size(); ++i)
            for (auto& [k, g] : *updates[i].gradients) g = all.at(std::to_string(i) + ":" + k);
    }
    for (const OffPolicyUpdate& u : updates) {
        if (u.model) ApplyOptimizerStep(*u.model, *u.optimizer, *u.gradients, {});
        else u.optimizer->Step(*u.parameters, *u.gradients);
    }
}

// ---------------------------------------------------------------- the loop

bool CheckOffPolicySetup(const TrainingEnvironment& environment, const OffPolicySettings& s,
                         const std::string& algorithm, std::string& error, bool choices) {
    const auto& info = environment.info;
    const bool finite = std::all_of(info.actions.begin(), info.actions.end(), [](const auto& action) {
        return std::isfinite(action.low) && std::isfinite(action.high);
    });
    const std::string cannot = CannotLearn(info);
    if (environment.count < 1 || !environment.reset || !environment.step) error = algorithm + " needs an environment.";
    else if (!cannot.empty())
        error = info.name + " " + cannot + ".";
    else if (!choices && info.OneChoice())
        error = algorithm + " learns continuous actions; " + info.name + " has a choice of actions.";
    else if (choices && !info.OneChoice())
        error = algorithm + " chooses among actions; " + info.name + " has continuous actions.";
    else if (!choices && !finite)
        error = algorithm + " needs bounded actions; " + info.name + " has actions without finite bounds.";
    else if (s.total_timesteps < 1 || s.buffer_size < 1 || s.learning_starts < 0 || s.batch_size < 1 ||
             s.train_freq < 1 || s.gradient_steps < 1 || s.report_every < 1)
        error = algorithm + "'s counts must each be at least 1 (the random steps first at least 0).";
    return error.empty();
}

OffPolicyLoop::OffPolicyLoop(TrainingEnvironment environment, OffPolicySettings settings, std::string algorithm)
    : environment_(std::move(environment)), settings_(std::move(settings)), algorithm_(std::move(algorithm)) {}

void OffPolicyLoop::ContinueFrom(RunProgress progress, std::unique_ptr<VecNormalize> normalizer, ReplayFill replay) {
    continue_ = std::move(progress);
    continue_normalizer_ = std::move(normalizer);
    continue_replay_ = std::move(replay);
}

bool OffPolicyLoop::Run(OffPolicyLearner& learner, const std::function<void(const OffPolicyUpdateMetrics&)>& on_report,
                        std::string& error) {
    error.clear();
    const auto& info = environment_.info;
    const auto& s = settings_;
    const size_t n = static_cast<size_t>(environment_.count);
    const size_t obs_size = static_cast<size_t>(info.ObservationSize());
    const size_t act_size = static_cast<size_t>(info.ActionSize());  // 1 for a choice of actions
    const bool discrete = info.OneChoice();
    const std::vector<float> low = info.ActionLow(), high = info.ActionHigh();
    const size_t batch = static_cast<size_t>(s.batch_size);
    SplitMix64 random(continue_ ? continue_->random : s.seed ^ 0x5AC5AC5AC5ull);
    const OffPolicyLearner::NextSeed next_seed = [&random]() { return random.Next(); };

    std::vector<float> obs(n * obs_size), final_obs(n * obs_size), rewards(n), env_actions(n * act_size);
    std::vector<uint8_t> terminated(n), truncated(n);
    EpisodeTermLog term_log(info, n);
    const plugin::PluginEnvironmentStepBuffers out{obs.data(),       rewards.data(),              terminated.data(),
                                                   truncated.data(), final_obs.data(),            term_log.RewardTermsBuffer(),
                                                   term_log.EndedByBuffer()};
    std::vector<float> raw_obs(n * obs_size), raw_next(n * obs_size);
    std::vector<double> episode_return(n, 0.0);
    std::vector<int> episode_length(n, 0);
    std::deque<std::pair<float, int>> recent;  // the last 100 episodes
    OffPolicyUpdateMetrics metrics;

    // What the run's provider calls did, for the compute path each report
    // carries; the run's own observer (its trace) still sees them all
    const NeuralDispatchTally tally;
    // The device family its calls ask for: the run's bound device
    const DeviceType device = CaptureCurrentNeuralDeviceTarget().platform;
    try {
        spdlog::info("{}: the networks run as {}", algorithm_, learner.NetworkPath());
        buffer_.reset();  // an earlier run's leaves the device first
        buffer_ = std::make_unique<ReplayBuffer>(s.buffer_size, obs_size, act_size, algorithm_);
        ReplayBuffer& buffer = *buffer_;
        metrics.buffer_capacity = buffer.Capacity();
        metrics.buffer_bytes = buffer.Bytes();
        VecNormalizeSettings norm;
        norm.observations = s.normalize_observations;
        norm.rewards = false;  // observations only (RL Zoo normalises none for SAC and TD3)
        norm.gamma = s.gamma;
        normalizer_ = std::make_unique<VecNormalize>(n, obs_size, norm);
        spdlog::info("{}: training on {} x {} for {} steps; replay buffer {} steps ({:.0f} MB on the device)",
                     algorithm_, info.id, n, s.total_timesteps, buffer.Capacity(),
                     static_cast<double>(buffer.Bytes()) / 1e6);

        const LoopCopies copies{obs, &raw_obs, episode_return, episode_length};
        int64_t vec_steps = 0, last_report = 0;
        int next_gradient_step = -1;  // 0 or more: a Stop cut the training call before this step of it
        bool learned_since_report = false;
        if (continue_) {  // a run that goes on
            if (!normalizer_->RestoreObservationStats(continue_normalizer_->ObservationStats())) {
                error = "the saved run's observation statistics are of another size";
                return false;
            }
            if (continue_replay_ && !continue_replay_(buffer, error)) return false;
            // Every step of the run added its copies' transitions
            const int64_t held = std::min(continue_->timesteps, buffer.Capacity());
            if (buffer.Added() != continue_->timesteps || buffer.Size() != held) {
                error = "the saved run's replay buffer holds " + std::to_string(buffer.Size()) + " steps up to step " +
                        std::to_string(buffer.Added()) + "; the run needs " + std::to_string(held) + " up to step " +
                        std::to_string(continue_->timesteps);
                return false;
            }
            if (!ContinueCopies(environment_, *continue_, random, *normalizer_, term_log, copies, error)) return false;
            metrics.report = continue_->updates;
            metrics.timesteps = continue_->timesteps;
            metrics.updates = continue_->gradient_steps;
            metrics.episodes = continue_->episodes;
            metrics.learning = metrics.timesteps > s.learning_starts;
            recent = continue_->recent;
            vec_steps = continue_->vector_steps;
            last_report = continue_->last_report;
            next_gradient_step = continue_->next_gradient_step;
            progress_ = std::move(continue_);
            continue_.reset();
            continue_normalizer_.reset();
            continue_replay_ = nullptr;
        } else {
            if (!environment_.reset(s.seed, obs.data(), error)) return false;
            raw_obs = obs;
            normalizer_->Reset(obs.data());
        }
        auto report_start = std::chrono::steady_clock::now();
        const auto report = [&]() {
            // A Stop's report comes early: a run that goes on reports again
            // when it would have without the Stop
            const int64_t due = last_report;
            const bool on_time = metrics.timesteps - due >= s.report_every || metrics.timesteps >= s.total_timesteps;
            ++metrics.report;
            learner.Report(metrics);
            {
                // The joint Adam step, also when it was refused before any
                // provider call; before the first gradient step nothing is known
                std::vector<ComputePathPart> ops;
                if (const auto adam = AdamPart(tally, device, learner.Adam())) ops.push_back(*adam);
                metrics.compute_path = FormatComputePath(learner.Route(), ops);
                metrics.compute_parts = ComputePathParts(learner.Route(), ops, tally, device);
                metrics.missing_provider = learner.Route().missing_provider;
            }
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
            metrics.buffer_size = buffer.Size();
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - report_start).count();
            metrics.steps_per_second =
                seconds > 0.0 ? static_cast<float>(static_cast<double>(metrics.timesteps - last_report) / seconds) : 0.0f;
            report_start = now;
            last_report = metrics.timesteps;
            learned_since_report = false;
            metrics.reached_target = recent.size() >= 100 && metrics.mean_episode_return >= s.target_return;
            if (keep_progress_) {
                RunProgress p;
                p.timesteps = metrics.timesteps;
                p.updates = metrics.report;
                p.episodes = metrics.episodes;
                p.random = random.State();
                p.recent = recent;
                p.recent_terms = term_log.Recent();
                p.return_stats = normalizer_->ReturnStats();
                p.gradient_steps = metrics.updates;
                p.vector_steps = vec_steps;
                p.last_report = on_time ? last_report : due;
                p.next_gradient_step = next_gradient_step;
                p.learner = learner.Counters();
                p.copies = NoteCopies(environment_, *normalizer_, term_log, copies, algorithm_.c_str());
                progress_ = std::move(p);
            }
            if (on_report) on_report(metrics);
        };
        // A training call from its gradient step `from` on
        const auto learn = [&](int from) {
            std::optional<ReplayNormalization> normalization;
            int g = from;
            for (; g < s.gradient_steps && !stop_; ++g) {
                ReplayBuffer::Batch b = buffer.Sample(batch, random.Next());
                if (s.normalize_observations) {
                    if (!normalization) normalization.emplace(PrepareNormalization(*normalizer_));
                    b.observations = normalization->Apply(b.observations);
                    b.next_observations = normalization->Apply(b.next_observations);
                }
                // What the layers draw in this step (Dropout's masks) follows
                // from the seed and the step alone
                SeedCurrentArrayFireRandomEngine(LayerSeed(s.seed, metrics.updates));
                learner.Learn(b, g, next_seed);
                ++metrics.updates;
                learned_since_report = true;
            }
            next_gradient_step = g < s.gradient_steps ? g : -1;
        };
        if (next_gradient_step >= 0) learn(next_gradient_step);

        while (metrics.timesteps < s.total_timesteps && !stop_) {
            if (paused_) {
                const auto paused_at = std::chrono::steady_clock::now();
                while (paused_ && !stop_) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                // Only active training time contributes to this report's speed.
                report_start += std::chrono::steady_clock::now() - paused_at;
            }
            if (stop_) break;
            // ---- Act: uniform random until learning starts (a random choice for
            // each copy when the actions are choices), then the learner's
            std::vector<float> actions;
            if (metrics.timesteps < s.learning_starts && discrete) {
                actions.resize(n);
                for (auto& a : actions) a = static_cast<float>(random.Next() % static_cast<uint64_t>(info.ChoiceCount()));
            } else if (metrics.timesteps < s.learning_starts) {
                actions = Host(learner.Warmup(SacUniformActions(n, act_size, random.Next()), next_seed));
            } else {
                actions = Host(learner.Explore(Tensor({n, obs_size}, obs.data()), next_seed));
            }
            if (actions.size() != n * act_size)
                throw std::runtime_error("the learner gave " + std::to_string(actions.size()) + " action values for " +
                                         std::to_string(n * act_size));
            for (size_t i = 0; i < n * act_size; ++i) {  // [-1, 1] to the environment's bounds; a choice as it is
                const size_t j = i % act_size;
                env_actions[i] = discrete ? actions[i]
                                          : low[j] + 0.5f * (actions[i] + 1.0f) * (high[j] - low[j]);
            }
            if (!environment_.step(env_actions.data(), out, error)) return false;
            term_log.Step(terminated.data(), truncated.data());

            // ---- The transitions, raw: an ended copy's next observation is its final one
            for (size_t i = 0; i < n; ++i) {
                const bool done = terminated[i] || truncated[i];
                std::copy_n((done ? final_obs.begin() : obs.begin()) + i * obs_size, obs_size,
                            raw_next.begin() + i * obs_size);
                episode_return[i] += rewards[i];
                ++episode_length[i];
                if (done) {
                    recent.emplace_back(static_cast<float>(episode_return[i]), episode_length[i]);
                    if (recent.size() > 100) recent.pop_front();
                    ++metrics.episodes;
                    episode_return[i] = 0.0;
                    episode_length[i] = 0;
                }
            }
            buffer.Add(raw_obs.data(), actions.data(), rewards.data(), raw_next.data(), terminated.data(), n);
            raw_obs = obs;  // the next step's raw observations
            normalizer_->Step(obs.data(), rewards.data(), terminated.data(), truncated.data(), final_obs.data());
            metrics.timesteps += static_cast<int64_t>(n);
            ++vec_steps;
            learner.AfterStep(metrics.timesteps, vec_steps);

            // ---- Train every train_freq steps once past learning_starts
            metrics.learning = metrics.timesteps > s.learning_starts;
            if (metrics.learning && vec_steps % s.train_freq == 0) learn(0);

            // ---- Report
            const bool last = metrics.timesteps >= s.total_timesteps;
            if (!last && metrics.timesteps - last_report < s.report_every) continue;
            report();
            if (metrics.reached_target) break;
        }
        // A Stop reports where it stopped, so the run's last numbers say so; and
        // so does a run that only ended a training call a Stop had cut (it
        // went on at its last step, or was stopped again): what it reports
        // last is where its networks are
        if ((stop_ && metrics.timesteps > last_report) || learned_since_report) report();
    } catch (const std::exception& e) {
        error = algorithm_ + " training failed: " + e.what();
        return false;
    }
    return true;
}

}  // namespace cyxwiz::rl
