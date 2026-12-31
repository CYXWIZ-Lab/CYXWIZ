#include "policy_evaluation.h"

#include "../../plugin/registries/plugin_environment_registry.h"
#include "../execution_device_context.h"
#include "../sha256_digest.h"
#include "../execution_device_preferences.h"
#include "rl_common.h"
#include "task_check.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <utility>

namespace cyxwiz::rl {
namespace {

using Settings = std::map<std::string, std::string>;

Settings Laid(Settings under, const Settings& over) {
    for (const auto& [key, value] : over) under[key] = value;
    return under;
}

// "0.50" and "0.5" are one setting
bool SameValue(const std::string& a, const std::string& b) {
    if (a == b) return true;
    char* end_a = nullptr;
    char* end_b = nullptr;
    const double x = std::strtod(a.c_str(), &end_a), y = std::strtod(b.c_str(), &end_b);
    return !a.empty() && !b.empty() && *end_a == '\0' && *end_b == '\0' && x == y;
}

// Whether two settings make the same environment, what is not set at its default
bool SameEnvironment(const plugin::PluginEnvironmentInfo& info, const Settings& a, const Settings& b) {
    Settings defaults;
    for (const auto& s : info.settings) defaults[s.key] = s.default_value;
    const Settings all_a = Laid(defaults, a), all_b = Laid(defaults, b);
    return all_a.size() == all_b.size() &&
           std::equal(all_a.begin(), all_a.end(), all_b.begin(),
                      [](const auto& x, const auto& y) { return x.first == y.first && SameValue(x.second, y.second); });
}

// What each policy of `spec` was trained with, by its name; without one, the baselines' settings
std::vector<std::pair<std::string, const Settings*>> TrainedOn(const EvaluationSpec& spec) {
    std::vector<std::pair<std::string, const Settings*>> trained;
    for (const auto& player : spec.players)
        if (player.policy) trained.emplace_back(player.name, &player.policy->config.environment_settings);
    if (trained.empty()) trained.emplace_back("the policy", &spec.environment_settings);
    return trained;
}

// What a baseline does. A copy's random actions come from (seed, copy) alone,
// as its start does, so they too are the same however many copies there are.
class Baseline {
public:
    Baseline(EvaluationPlayer::Kind kind, const plugin::PluginEnvironmentInfo& info, int copies, uint64_t seed)
        : kind_(kind), info_(info) {
        SplitMix64 seeds(seed);
        for (int i = 0; i < copies; ++i) draws_.emplace_back(seeds.Next());
    }

    std::vector<float> Actions() {
        const auto size = static_cast<size_t>(info_.ActionSize());
        std::vector<float> actions(draws_.size() * size, 0.0f);
        for (size_t copy = 0; copy < draws_.size(); ++copy)
            for (size_t k = 0; k < size; ++k) actions[copy * size + k] = Action(copy, k);
        return actions;
    }

private:
    float Action(size_t copy, size_t k) {
        const auto& action = info_.actions[k];
        if (action.choices > 0)
            return static_cast<float>(
                std::min(action.choices - 1, static_cast<int>(UniformFromBits(draws_[copy].Next()) * action.choices)));
        if (kind_ == EvaluationPlayer::Kind::NoAction) return std::min(std::max(0.0f, action.low), action.high);
        const ActionRange range = FiniteActionRange(action.low, action.high);
        return static_cast<float>(range.low + (range.high - range.low) * UniformFromBits(draws_[copy].Next()));
    }

    EvaluationPlayer::Kind kind_;
    const plugin::PluginEnvironmentInfo& info_;
    std::vector<SplitMix64> draws_;
};

// One player on one condition. False with the reason; a stop leaves false without one.
bool Play(const EvaluationSpec& spec, const EvaluationPlayer& player, const EvaluationCondition& condition,
          const std::stop_token& stop, const std::function<void(int episodes)>& told_ended, EvaluatedCondition& result,
          std::string& error) {
    TrainedPolicy* policy = player.policy.get();
    const int n = spec.episodes;
    auto batch = plugin::PluginEnvironmentRegistry::Instance().Create(
        spec.environment_key, Laid(policy ? policy->config.environment_settings : spec.environment_settings, condition.settings),
        n, error);
    if (!batch) {
        error = player.name + ": " + error;
        return false;
    }
    const auto& info = batch->Info();
    const auto copies = static_cast<size_t>(n);
    const auto obs_size = static_cast<size_t>(batch->ObservationSize());
    const auto act_size = static_cast<size_t>(batch->ActionSize());
    if (policy && (obs_size != policy->config.observation_size ||
                   act_size != static_cast<size_t>(policy->config.environment.ActionSize()))) {
        error = player.name + " was trained on " + std::to_string(policy->config.observation_size) +
                " observed values; the environment now gives " + std::to_string(obs_size) +
                ": its plugin or settings changed since.";
        return false;
    }

    std::vector<float> obs(copies * obs_size), final_obs(copies * obs_size), rewards(copies);
    std::vector<uint8_t> terminated(copies), truncated(copies), ended(copies, 0);
    std::vector<int32_t> ended_by(copies, -1);
    plugin::PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                             final_obs.data()};
    if (!info.endings.empty()) out.ended_by = ended_by.data();
    if (!batch->Reset(condition.seed, obs.data(), error)) return false;

    std::optional<Baseline> baseline;
    if (!policy) baseline.emplace(player.kind, info, n, condition.seed);
    result.endings = info.endings;
    result.episodes.assign(copies, {});
    // Compare starts without recording potentially large or private sensor values.
    for (size_t i = 0; i < copies; ++i) {
        Sha256Hasher hash;
        const auto* bytes = reinterpret_cast<const char*>(obs.data() + i * obs_size);
        if (!hash.Update({bytes, obs_size * sizeof(float)}, error) ||
            !hash.Finish(result.episodes[i].initial_observation_sha256, error)) return false;
    }
    size_t left = copies;
    for (int step = 1; left > 0; ++step) {
        if (stop.stop_requested()) return false;
        if (step > kMaxEvaluationSteps) {
            error = player.name + ", " + condition.name + ": an episode went on for more than " +
                    std::to_string(kMaxEvaluationSteps) + " steps. Give the environment a step limit.";
            return false;
        }
        // PolicyActions holds the policy's own lock while the networks run
        std::vector<float> actions = policy ? PolicyActions(*policy, obs, copies, true, 0) : baseline->Actions();
        actions.resize(copies * act_size);
        if (!batch->Step(actions.data(), out, error)) return false;
        const size_t left_before = left;
        for (size_t i = 0; i < copies; ++i) {
            if (ended[i]) continue;
            auto& episode = result.episodes[i];
            if (!std::isfinite(rewards[i])) {
                error = player.name + ", " + condition.name + ": the environment gave a reward that is not a finite number.";
                return false;
            }
            episode.total_return += rewards[i];
            episode.steps = step;
            if (!terminated[i] && !truncated[i]) continue;
            ended[i] = 1;
            --left;
            episode.terminated = terminated[i] != 0;
            if (episode.terminated && out.ended_by && ended_by[i] >= 0 && ended_by[i] < static_cast<int32_t>(info.endings.size()))
                episode.ending = ended_by[i];
        }
        if (told_ended && left != left_before) told_ended(static_cast<int>(copies - left));
    }
    result.stats = batch->Stats();
    return true;
}

}  // namespace

double EvaluatedCondition::MeanReturn() const {
    if (episodes.empty()) return 0.0;
    double sum = 0.0;
    for (const auto& e : episodes) sum += e.total_return;
    return sum / static_cast<double>(episodes.size());
}

std::string EvaluationProblem(const EvaluationSpec& spec) {
    if (spec.players.empty()) return "There is no policy to evaluate.";
    if (spec.conditions.empty()) return "There is no condition to evaluate on.";
    if (spec.episodes < 1 || spec.episodes > kMaxEvaluationEpisodes)
        return "Use 1 to " + std::to_string(kMaxEvaluationEpisodes) + " episodes a condition.";
    for (const auto& player : spec.players)
        if (player.kind == EvaluationPlayer::Kind::Policy && (!player.policy || !player.policy->policy))
            return player.name + " has no trained networks.";
    plugin::PluginEnvironmentRegistry::Environment env;
    if (!plugin::PluginEnvironmentRegistry::Instance().Find(spec.environment_key, env))
        return spec.environment_key + " is not available: load its plugin.";
    for (const auto& player : spec.players) {
        if (player.kind == EvaluationPlayer::Kind::Policy) {
            if (player.policy->config.environment_key != spec.environment_key)
                return player.name + " plays " + player.policy->config.environment_key + ", not " + spec.environment_key + ".";
        } else if (player.policy) {
            return player.name + " is a baseline and takes no policy.";
        } else if (player.kind == EvaluationPlayer::Kind::NoAction &&
                   std::any_of(env.info.actions.begin(), env.info.actions.end(), [](const auto& a) { return a.choices > 0; })) {
            return env.info.name + " always takes one of its actions, so there is no baseline without one. Use random actions.";
        }
    }
    for (const auto& condition : spec.conditions) {
        for (const auto& [key, value] : condition.settings)
            if (std::none_of(env.info.settings.begin(), env.info.settings.end(), [&](const auto& s) { return s.key == key; }))
                return condition.name + ": " + env.info.name + " has no setting \"" + key + "\".";
        if (condition.use == EvaluationUse::Unmarked) continue;
        for (const auto& player : spec.players)
            if (player.policy && RLSeed(player.policy->config) == condition.seed)
                return condition.name + ": seed " + std::to_string(condition.seed) + " is the one " + player.name +
                       " was trained with, so it has met these starts. Use another first seed.";
        if (condition.use != EvaluationUse::HeldOut) continue;
        for (const auto& [who, trained] : TrainedOn(spec)) {
            const std::string refused = condition.name + " cannot be held out: " + who;
            const Settings played = Laid(*trained, condition.settings);
            if (SameEnvironment(env.info, *trained, played)) return refused + " was trained with the same settings.";
            // What a range of settings covers is the environment's knowledge; without it, only the above is refused
            const auto told =
                plugin::PluginEnvironmentRegistry::Instance().CompareWithTraining(spec.environment_key, *trained, played);
            if (!told.known || !told.coverage.covered) continue;
            return refused +
                   (told.coverage.trained_on.empty() ? " met it in training" : " trained on " + told.coverage.trained_on) +
                   ". Mark it Seen in training, or choose a condition outside that.";
        }
    }
    return {};
}

std::vector<std::string> OwnSettings(const plugin::PluginEnvironmentInfo& info, const EvaluationSpec& spec,
                                     const EvaluationCondition& condition) {
    Settings defaults;
    for (const auto& s : info.settings) defaults[s.key] = s.default_value;
    const auto trained = TrainedOn(spec);
    const Settings first = Laid(defaults, *trained.front().second);
    std::vector<std::string> own;
    for (const auto& [name, settings] : trained) {
        const Settings other = Laid(defaults, *settings);
        const auto differs = [&](const std::string& key) {
            const auto a = first.find(key), b = other.find(key);
            return (a == first.end()) != (b == other.end()) || (a != first.end() && !SameValue(a->second, b->second));
        };
        for (const auto& [key, value] : Laid(first, other))
            if (!condition.settings.count(key) && differs(key) && std::find(own.begin(), own.end(), key) == own.end())
                own.push_back(key);
    }
    return own;
}

EvaluationUse SuggestedUse(const std::string& environment_key, const Settings& trained, const Settings& condition_settings) {
    const auto told = plugin::PluginEnvironmentRegistry::Instance().CompareWithTraining(environment_key, trained,
                                                                                        Laid(trained, condition_settings));
    return told.known && !told.coverage.covered ? EvaluationUse::HeldOut : EvaluationUse::SeenInTraining;
}

EvaluationOutcome RunPolicyEvaluation(
    const EvaluationSpec& spec, std::stop_token stop,
    const std::function<void(size_t player, size_t condition, const EvaluatedCondition& result)>& done,
    const std::function<void(size_t player, size_t condition, int episodes)>& ended) {
    using State = EvaluationOutcome::State;
    EvaluationOutcome outcome;
    const auto fail = [&outcome](std::string why) {
        outcome.state = State::Failed;
        outcome.message = std::move(why);
    };
    try {
        if (stop.stop_requested()) {  // before the environment's plugin is asked anything
            outcome.state = State::Stopped;
            return outcome;
        }
        if (std::string problem = EvaluationProblem(spec); !problem.empty()) {
            fail(std::move(problem));
            return outcome;
        }
        outcome.results.resize(spec.players.size());
        for (size_t p = 0; p < spec.players.size(); ++p) {
            const EvaluationPlayer& player = spec.players[p];
            std::optional<PolicyDeviceScope> device;  // this thread's own comes back after each player
            std::optional<ScopedActiveExecutionDeviceContext> in_use;
            std::optional<PolicyRunScopes> provider_scopes;
            if (player.policy) {
                // Act on the device the policy's networks live on, observed and policed as a training run is
                const auto& policy = *player.policy;
                try {
                    device.emplace(policy);
                } catch (const std::exception& e) {
                    fail(player.name + ": " + e.what());
                    return outcome;
                }
                in_use.emplace();
                provider_scopes.emplace(policy.device_type, policy.device_id,
                                        GetSessionExecutionPolicy().value_or(ExecutionPolicy::Compatibility));
            }
            for (size_t c = 0; c < spec.conditions.size(); ++c) {
                EvaluatedCondition result;
                std::string error;
                std::function<void(int)> told_ended;
                if (ended) told_ended = [&ended, p, c](int episodes) { ended(p, c, episodes); };
                if (stop.stop_requested() || !Play(spec, player, spec.conditions[c], stop, told_ended, result, error)) {
                    if (error.empty() && stop.stop_requested()) outcome.state = State::Stopped;
                    else fail(error.empty() ? player.name + ": the environment failed without a reason." : std::move(error));
                    return outcome;
                }
                outcome.results[p].push_back(std::move(result));
                if (done) done(p, c, outcome.results[p].back());
            }
        }
    } catch (const std::exception& e) {
        fail(std::string("The evaluation failed: ") + e.what());
    }
    return outcome;
}

ReturnDifference CompareReturns(const EvaluatedCondition& first, const EvaluatedCondition& second) {
    ReturnDifference d;
    const size_t n = std::min(first.episodes.size(), second.episodes.size());
    d.starts = static_cast<int>(n);
    if (n == 0) return d;
    const auto difference = [&](size_t i) { return second.episodes[i].total_return - first.episodes[i].total_return; };
    for (size_t i = 0; i < n; ++i) d.mean += difference(i) / static_cast<double>(n);
    double squares = 0.0;
    for (size_t i = 0; i < n; ++i) squares += (difference(i) - d.mean) * (difference(i) - d.mean);
    if (n > 1) d.deviation = std::sqrt(squares / static_cast<double>(n - 1));
    return d;
}

}  // namespace cyxwiz::rl
