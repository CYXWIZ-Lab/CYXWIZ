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

// Retain just the last policy batch's device arrays until the report. Reduce
// across observations separately for each control, then read six scalars once.
std::optional<PolicyHealth> PolicyHealthSample::Take() {
    if (actions.Shape().empty()) return std::nullopt;
    if (actions.Shape().size() != 2 || !actions.NumElements() || first.NumElements() != actions.Shape()[0] ||
        second.NumElements() != actions.Shape()[0])
        throw std::invalid_argument("Policy health needs [rows, actions] and two Q values per row.");
    PolicyHealth result;
    result.rows = actions.Shape()[0];
    result.dimensions = actions.Shape()[1];
    const af::array a = actions.GetSemanticArray();
    const af::array q1 = af::flat(first.GetSemanticArray());
    const af::array q2 = af::flat(second.GetSemanticArray());
    const af::array lower = af::mean((a <= -0.99f).as(f32), 0);
    const af::array upper = af::mean((a >= 0.99f).as(f32), 0);
    const af::array actor = af::join(0, af::mean(af::flat(lower + upper), 0),
                                     af::max(af::flat(lower), 0), af::max(af::flat(upper), 0));
    const af::array critic = af::join(0, af::mean(q1, 0), af::mean(q2, 0), af::mean(af::abs(q1 - q2), 0));
    float values[6];
    af::join(0, actor, critic).host(values);
    result.near_limit = values[0];
    result.lower = values[1];
    result.upper = values[2];
    result.q1 = values[3];
    result.q2 = values[4];
    result.critic_gap = values[5];
    *this = {};
    return result;
}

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

// A row's first value that is NaN or infinite, as "<what>[2] is not a number"
// (a row of one value: "<what> is infinite"); empty: all are finite
std::string BadNumber(const float* row, size_t width, const char* what) {
    const size_t k = FirstNonFinite(row, width);
    if (k == width) return {};
    return std::string(what) + (width > 1 ? "[" + std::to_string(k) + "]" : std::string()) +
           (std::isnan(row[k]) ? " is not a number" : " is infinite");
}

// The first number of a step that is NaN or infinite, as "copy 3's reward is
// not a number": the rewards, the observations and, of the copies whose
// episode ended, what they ended on. A reset gives observations alone (the
// others null). Empty: all are finite.
std::string BadStepNumber(const float* observations, const float* rewards, const uint8_t* terminated,
                          const uint8_t* truncated, const float* final_observations, size_t n, size_t obs_size) {
    const auto of_copy = [](size_t i, const std::string& bad) { return "copy " + std::to_string(i) + "'s " + bad; };
    if (rewards)
        if (const size_t i = FirstNonFinite(rewards, n); i < n) return of_copy(i, BadNumber(rewards + i, 1, "reward"));
    if (const size_t k = FirstNonFinite(observations, n * obs_size); k < n * obs_size) {
        const size_t i = k / obs_size;
        return of_copy(i, BadNumber(observations + i * obs_size, obs_size, "observation"));
    }
    if (!final_observations) return {};
    for (size_t i = 0; i < n; ++i) {
        if (!terminated[i] && !truncated[i]) continue;  // only an ended copy's row was written
        const std::string bad = BadNumber(final_observations + i * obs_size, obs_size, "final observation");
        if (!bad.empty()) return of_copy(i, bad);
    }
    return {};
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

std::vector<Tensor> NetworkWeights(const NamedNetworks& networks) {
    std::vector<Tensor> weights;
    for (const auto& [name, network] : networks)
        for (const auto& [key, tensor] : network->GetParameters()) weights.push_back(tensor);
    return weights;
}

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
    else if (const std::string rate = RateScheduleProblem(s.rate_schedule, s.learning_rate, s.final_rate); !rate.empty())
        error = rate + ".";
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
    ended_on_environment_number_ = false;
    ended_on_failed_step_ = false;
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

        LoopCopies copies{obs, &raw_obs, episode_return, episode_length};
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
            // New episodes come from a reset, whose numbers nobody has looked
            // at (saved copies were looked at before they were noted)
            if (const std::string bad = BadStepNumber(raw_obs.data(), nullptr, nullptr, nullptr, nullptr, n, obs_size);
                !bad.empty()) {
                error = info.name + ": " + bad +
                        " at the reset the run goes on with (a simulation that is not stable gives such numbers).";
                return false;
            }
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
            if (const std::string bad = BadStepNumber(obs.data(), nullptr, nullptr, nullptr, nullptr, n, obs_size);
                !bad.empty()) {
                error = info.name + ": " + bad +
                        " at the start of the run (a simulation that is not stable gives such numbers).";
                return false;
            }
            raw_obs = obs;
            normalizer_->Reset(obs.data());
        }
        if (before_first_step_ && !before_first_step_(error)) return false;
        auto report_start = std::chrono::steady_clock::now();
        // Why a run ends whose networks hold a NaN or an infinity; `seen`: where it showed
        const auto networks_not_finite = [&metrics](const std::string& seen) {
            const bool reported = metrics.report > 0;
            return "The networks became NaN/inf " +
                   (reported ? "after report " + std::to_string(metrics.report) : std::string("before the first report")) +
                   " (" + seen + "): the run ends without " + (reported ? "another report" : "a report") +
                   " (a learning rate too high, or rewards or observations too large).";
        };
        // False, with the reason: the learner's weights hold a NaN or an
        // infinity, and the run ends without this report. They are read once
        // per report, not after each gradient step (no read per step): with
        // Adam a gradient that is not finite always leaves a weight that is
        // not. Checkpoints, the best policy and previews are taken from
        // reports, so none of them holds such numbers.
        // with_copies: the copies are noted for a run that goes on later
        const auto report = [&](bool with_copies = true) {
            if (learned_since_report && NonFiniteCount(learner.Weights()) > 0.0f) {
                error = networks_not_finite("seen in the weights at gradient step " + std::to_string(metrics.updates));
                return false;
            }
            // A Stop's report comes early: a run that goes on reports again
            // when it would have without the Stop
            const int64_t due = last_report;
            const bool on_time = metrics.timesteps - due >= s.report_every || metrics.timesteps >= s.total_timesteps;
            ++metrics.report;
            learner.Report(metrics);
            metrics.learning_rate = static_cast<float>(learner.LearningRate());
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
                if (with_copies) p.copies = NoteCopies(environment_, *normalizer_, term_log, copies, algorithm_.c_str());
                progress_ = std::move(p);
            }
            if (on_report) on_report(metrics);
            return true;
        };
        // A training call from its gradient step `from` on
        const auto learn = [&](int from) {
            // A schedule's rate for the whole call, from the steps so far, as
            // Stable-Baselines3 sets it once a train(). The rest of a call that
            // a Stop cut has the same steps, and so the same rate
            if (s.rate_schedule == RateSchedule::Linear)
                learner.SetLearningRate(LinearRate(s.learning_rate, s.final_rate,
                                                   ProgressLeft(metrics.timesteps, s.total_timesteps)));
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
            // The learner's own numbers, before the environment gets them: an
            // action that is not finite comes from weights that are not
            if (const size_t bad = FirstNonFinite(actions.data(), actions.size()); bad < actions.size()) {
                const size_t copy = bad / act_size;
                error = networks_not_finite("copy " + std::to_string(copy) + "'s " +
                                            BadNumber(actions.data() + copy * act_size, act_size, "action") + " after " +
                                            std::to_string(metrics.timesteps) + " steps");
                return false;
            }
            for (size_t i = 0; i < n * act_size; ++i) {  // [-1, 1] to the environment's bounds; a choice as it is
                const size_t j = i % act_size;
                env_actions[i] = discrete ? actions[i]
                                          : low[j] + 0.5f * (actions[i] + 1.0f) * (high[j] - low[j]);
            }
            if (!environment_.step(env_actions.data(), out, error)) {
                // A step the environment failed is not counted. Where the run is, as a Stop reports it,
                // but without the copies, which are in no known state: the networks are sound
                const std::string why = error;
                if (metrics.timesteps > last_report || learned_since_report) {
                    if (!report(false)) return false;
                } else if (progress_) {
                    progress_->copies.reset();
                }
                error = why;
                ended_on_failed_step_ = true;
                return false;
            }
            // The environment's numbers, before they count: a NaN or an
            // infinity among them ends the run with this step left out of the
            // replay buffer, the statistics and the episodes
            if (const std::string bad = BadStepNumber(obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                                      final_obs.data(), n, obs_size);
                !bad.empty()) {
                // Where the run is, as a Stop reports it, but without the
                // copies: one of them holds that number
                if (metrics.timesteps > last_report || learned_since_report) {
                    if (!report(false)) return false;
                } else if (progress_) {
                    progress_->copies.reset();
                }
                error = info.name + ": " + bad + " after " + std::to_string(metrics.timesteps) +
                        " steps. The run ends there, with the networks as they were before that step (a simulation that is"
                        " not stable gives such numbers).";
                ended_on_environment_number_ = true;
                return false;
            }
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
            if (!report()) return false;
            if (metrics.reached_target) break;
        }
        // A Stop reports where it stopped, so the run's last numbers say so; and
        // so does a run that only ended a training call a Stop had cut (it
        // went on at its last step, or was stopped again): what it reports
        // last is where its networks are
        if (((stop_ && metrics.timesteps > last_report) || learned_since_report) && !report()) return false;
    } catch (const std::exception& e) {
        error = algorithm_ + " training failed: " + e.what();
        return false;
    }
    return true;
}

}  // namespace cyxwiz::rl
