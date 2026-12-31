// Policy evaluation (core/rl/policy_evaluation.h) on a scripted environment,
// played by the baselines: every episode's return, length and ending, the same
// starts for every player, what is refused, and stopping. Trained policies are
// evaluated in test_rl_graph_training.

#include "../src/core/rl/policy_evaluation.h"
#include "../src/plugin/environment_plugin.h"
#include "../src/plugin/registries/plugin_environment_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;
using namespace cyxwiz::rl;
using Kind = EvaluationPlayer::Kind;
using State = EvaluationOutcome::State;

constexpr const char* kTrack = "com.example.fake:Track-v0";
int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

struct Script {
    bool discrete = false;
    bool endless = false;
    bool named = true;
    int bad_reward_at = 0;  // a step; 0: never
    int fails_at = 0;
    std::function<void(int step)> on_step{};
    int alive = 0;
    std::vector<int> counts{};         // of each batch made
    std::vector<uint64_t> seeds{};     // of each reset
    std::vector<float> first_actions{};  // of the last batch's first step
};
Script g_script;

// Copy i starts (seed % 10) + i away from the end of a track and comes one
// closer a step. At the end it ends ("arrived"), or falls off when the "slope"
// setting is on. A step pays 1 plus its action. It is cut after 8 steps. What a
// copy does after its first episode pays 1000, which must reach no result.
class TrackBatch final : public plugin::IEnvironmentBatch {
public:
    TrackBatch(int count, bool slope) : slope_(slope), left_(static_cast<size_t>(count)), steps_(left_.size()), again_(left_.size()) {
        ++g_script.alive;
        g_script.counts.push_back(count);
    }
    int Count() const override { return static_cast<int>(left_.size()); }
    int ObservationSize() const override { return 1; }
    int ActionSize() const override { return 1; }
    int EndingCount() const override { return g_script.named ? 2 : 0; }
    std::string LastError() const override { return "The track is closed."; }
    void Release() override {
        --g_script.alive;
        delete this;
    }
    bool Reset(uint64_t seed, float* observations) override {
        g_script.seeds.push_back(seed);
        for (size_t i = 0; i < left_.size(); ++i) {
            left_[i] = static_cast<int>(seed % 10 + i);
            observations[i] = static_cast<float>(left_[i]);
        }
        return true;
    }
    bool Step(const float* actions, const plugin::PluginEnvironmentStepBuffers& out) override {
        ++step_;
        if (g_script.on_step) g_script.on_step(step_);
        if (step_ == g_script.fails_at) return false;
        if (step_ == 1) g_script.first_actions.assign(actions, actions + left_.size());
        for (size_t i = 0; i < left_.size(); ++i) {
            --left_[i];
            ++steps_[i];
            out.rewards[i] = again_[i] ? 1000.0f : 1.0f + actions[i];
            if (step_ == g_script.bad_reward_at) out.rewards[i] = std::numeric_limits<float>::quiet_NaN();
            const bool ends = !g_script.endless && left_[i] <= 0;
            const bool cut = !g_script.endless && !ends && steps_[i] >= 8;
            out.terminated[i] = ends ? 1 : 0;
            out.truncated[i] = cut ? 1 : 0;
            if (out.ended_by) out.ended_by[i] = ends ? (slope_ ? 1 : 0) : -1;
            if (ends || cut) {
                out.final_observations[i] = static_cast<float>(left_[i]);
                left_[i] = 1;
                steps_[i] = 0;
                again_[i] = 1;
            }
            out.observations[i] = static_cast<float>(left_[i]);
        }
        return true;
    }

private:
    bool slope_;
    int step_ = 0;
    std::vector<int> left_, steps_, again_;
};

class TrackProvider final : public plugin::IEnvironmentProvider {
public:
    std::vector<plugin::PluginEnvironmentInfo> GetEnvironments() override {
        plugin::PluginEnvironmentInfo info;
        info.id = "Track-v0";
        info.name = "Track";
        info.observation = {{"State", 1}};
        info.max_episode_steps = g_script.endless ? 0 : 8;
        if (g_script.discrete) info.actions = {{.choices = 3}};
        else info.actions = {{.low = 0.25f, .high = std::numeric_limits<float>::max()}};  // no action: the bound nearest to zero
        info.settings = {{"slope", "Slope", "0", "The end is a drop"}, {"wind", "Wind", "0.5", "Does nothing"}};
        if (g_script.named) info.endings = {"arrived", "fell"};
        return {info};
    }
    plugin::PluginEnvironmentCreateResult CreateEnvironments(const std::string&, const std::map<std::string, std::string>& settings,
                                                             int count) override {
        const auto slope = settings.find("slope");
        return {new TrackBatch(count, slope != settings.end() && slope->second == "1"), {}};
    }
};
TrackProvider g_provider;

// Training on wind w met every wind up to it
class TrackEvaluation final : public plugin::IEnvironmentEvaluationProvider {
public:
    bool words = true;
    bool knows = true;
    bool DescribeEvaluation(const std::string&, const std::map<std::string, std::string>&, plugin::PluginEnvironmentEvaluation&,
                            std::string&) override {
        return true;
    }
    bool CompareWithTraining(const std::string&, const std::map<std::string, std::string>& trained,
                             const std::map<std::string, std::string>& played, plugin::PluginTrainingCoverage& coverage,
                             std::string&) override {
        if (!knows) return false;
        coverage.covered = std::stod(played.at("wind")) <= std::stod(trained.at("wind"));
        if (words) coverage.trained_on = "wind up to " + trained.at("wind");
        return true;
    }
};
TrackEvaluation g_evaluation;

void Use(Script script, plugin::IEnvironmentEvaluationProvider* evaluation = nullptr) {
    g_script = std::move(script);
    auto& registry = plugin::PluginEnvironmentRegistry::Instance();
    registry.RemoveByPlugin("com.example.fake");
    static std::optional<plugin::PluginEnvironments> offered;
    offered.emplace(&g_provider, nullptr, evaluation);
    const auto offer = registry.Register("com.example.fake", offered->Api(), nullptr);
    if (offer.listed != 1) throw std::runtime_error(offer.words);
}

EvaluationSpec Spec() {
    EvaluationSpec spec;
    spec.environment_key = kTrack;
    spec.players = {{"No action", Kind::NoAction, nullptr}, {"Random actions", Kind::RandomActions, nullptr}};
    spec.conditions = {{"Flat", {}, 103}, {"Drop", {{"slope", "1"}}, 205}};
    spec.episodes = 7;
    return spec;
}

void ExpectFailed(const std::string& name, const EvaluationSpec& spec, const std::string& words) {
    const auto outcome = RunPolicyEvaluation(spec, {});
    Check(outcome.state == State::Failed && Has(outcome.message, words) && g_script.alive == 0, name + ": " + outcome.message);
}

void CheckEpisodes() {
    Use({});
    size_t told = 0;
    std::vector<std::vector<int>> ended(4);
    const auto outcome = RunPolicyEvaluation(
        Spec(), {},
        [&](size_t player, size_t condition, const EvaluatedCondition& part) {
            Check(player * 2 + condition == told && part.episodes.size() == 7, "a part is told as it ends");
            ++told;
        },
        [&](size_t player, size_t condition, int episodes) { ended[player * 2 + condition].push_back(episodes); });
    Check(outcome.state == State::Finished && told == 4 && g_script.alive == 0, "it finishes, no copy is left: " + outcome.message);
    // Flat starts 3 to 9 steps from the end, Drop 5 to 11; the step limit of 8 ends the rest together
    Check(ended[0] == std::vector<int>{1, 2, 3, 4, 5, 7} && ended[1] == std::vector<int>{1, 2, 3, 7} && ended[2] == ended[0] &&
              ended[3] == ended[1],
          "the episodes of a part that have ended are told each time more have");
    if (outcome.state != State::Finished) return;
    bool returns = true, ends = true;
    for (size_t c = 0; c < 2; ++c) {
        const auto& played = outcome.results[0][c];
        const int first = c == 0 ? 3 : 5;
        for (int i = 0; i < 7; ++i) {
            const auto& e = played.episodes[static_cast<size_t>(i)];
            const bool arrives = first + i <= 8;
            returns = returns && e.steps == std::min(first + i, 8) && e.total_return == 1.25 * e.steps;
            ends = ends && e.terminated == arrives && e.ending == (arrives ? static_cast<int>(c) : -1);
        }
        ends = ends && played.endings == std::vector<std::string>{"arrived", "fell"};
    }
    for (size_t i = 0; i < 7; ++i) {
        const auto& initial = outcome.results[0][0].episodes[i].initial_observation_sha256;
        Check(initial.size() == 64 && initial == outcome.results[1][0].episodes[i].initial_observation_sha256,
              "the reset observation matches across players");
    }
    Check(returns, "an episode keeps its own return and length, not what its copy did after");
    Check(ends, "and how it ended: by the condition's ending, or at the step limit");
    Check(g_script.seeds == std::vector<uint64_t>{103, 205, 103, 205}, "every player starts from the condition's seed");

    // Start i is the same however many are played, a baseline's random actions too
    auto fewer = Spec();
    fewer.episodes = 3;
    const auto part = RunPolicyEvaluation(fewer, {});
    bool same = part.state == State::Finished;
    for (size_t i = 0; same && i < 3; ++i)
        same = part.results[1][1].episodes[i].total_return == outcome.results[1][1].episodes[i].total_return;
    Check(same, "start i plays the same in a smaller batch");
    bool differ = false, within = true;
    for (const float a : g_script.first_actions) {
        differ = differ || a != g_script.first_actions[0];
        within = within && a >= 0.25f && a <= 1.25f;
    }
    Check(differ && within, "random actions differ by copy, within finite bounds");

    const auto d = CompareReturns(outcome.results[0][0], outcome.results[1][0]);
    double sum = 0.0;
    for (size_t i = 0; i < 7; ++i)
        sum += outcome.results[1][0].episodes[i].total_return - outcome.results[0][0].episodes[i].total_return;
    Check(d.starts == 7 && std::abs(d.mean - sum / 7.0) < 1e-9 && d.deviation > 0.0, "the difference is start by start");
    EvaluatedCondition a, b;
    a.episodes = {{10.0}, {500.0}};
    b.episodes = {{12.0}, {504.0}};
    const auto small = CompareReturns(a, b);
    Check(small.mean == 3.0 && std::abs(small.deviation - std::sqrt(2.0)) < 1e-12,
          "far apart starts do not hide a small steady difference");
    Check(CompareReturns(a, {}).starts == 0 && EvaluatedCondition{}.MeanReturn() == 0.0, "nothing to compare is no difference");

    Use({.named = false});
    const auto plain = RunPolicyEvaluation(Spec(), {});
    Check(plain.state == State::Finished && plain.results[0][0].episodes[0].terminated &&
              plain.results[0][0].episodes[0].ending == -1 && plain.results[0][0].endings.empty(),
          "an environment that names no endings still says it ended");
}

void CheckRefusals() {
    Use({});
    auto spec = Spec();
    spec.players.clear();
    ExpectFailed("no player", spec, "no policy");
    spec = Spec();
    spec.conditions.clear();
    ExpectFailed("no condition", spec, "no condition");
    for (const int episodes : {0, kMaxEvaluationEpisodes + 1}) {
        spec = Spec();
        spec.episodes = episodes;
        ExpectFailed("episodes out of range", spec, "1 to 1000 episodes");
    }
    spec = Spec();
    spec.environment_key = "com.example.fake:Gone";
    ExpectFailed("an environment that is not there", spec, "not available");
    spec = Spec();
    spec.players = {{"walk", Kind::Policy, nullptr}};
    ExpectFailed("a policy without networks", spec, "no trained networks");
    spec = Spec();
    spec.conditions[1].settings = {{"slop", "1"}};
    ExpectFailed("a setting the environment does not have", spec, "Drop: Track has no setting \"slop\"");

    // Held out: not with the training's settings, however they are written
    spec = Spec();
    spec.environment_settings = {{"wind", "0.50"}};
    spec.conditions[0].settings = {{"slope", "0.0"}};
    spec.conditions[0].use = EvaluationUse::HeldOut;
    ExpectFailed("the training's settings called held out", spec, "Flat cannot be held out");
    spec.conditions[0].use = EvaluationUse::SeenInTraining;
    spec.conditions[1].use = EvaluationUse::HeldOut;
    Check(EvaluationProblem(spec).empty(), "the training's settings are seen, others can be held out");
    Check(g_script.counts.empty(), "a refusal plays nothing");

    // What training covered, where the plugin can tell
    Use({}, &g_evaluation);
    spec = Spec();
    spec.environment_settings = {{"wind", "0.5"}};
    spec.conditions = {{"Breeze", {{"wind", "0.4"}}, 103, EvaluationUse::HeldOut}};
    ExpectFailed("a condition inside the training", spec,
                 "Breeze cannot be held out: the policy trained on wind up to 0.5. Mark it Seen in training");
    g_evaluation.words = false;
    ExpectFailed("the same without words", spec, "the policy met it in training.");
    spec.conditions[0].use = EvaluationUse::SeenInTraining;
    Check(EvaluationProblem(spec).empty(), "it can be called seen");
    spec.conditions[0].use = EvaluationUse::HeldOut;
    spec.conditions[0].settings["wind"] = "0.6";
    Check(EvaluationProblem(spec).empty(), "one outside the training can be held out");
    spec.conditions[0].settings["wind"] = "0.4";
    g_evaluation.knows = false;
    Check(EvaluationProblem(spec).empty(), "a plugin that cannot tell refuses nothing");

    // Cart Pole: longer episodes than it was trained on
    spec = Spec();
    spec.environment_key = "cyxwiz.builtin:CartPole-v1";
    spec.players = {spec.players[1]};
    spec.conditions = {{"Short", {{"max_episode_steps", "100"}}, 103, EvaluationUse::HeldOut}};
    ExpectFailed("shorter Cart Pole episodes", spec, "trained on episodes of up to 500 steps");
    spec.conditions[0].settings["max_episode_steps"] = "1000";
    Check(EvaluationProblem(spec).empty(), "longer Cart Pole episodes can be held out");

    Use({.discrete = true});
    ExpectFailed("no action where one is always taken", Spec(), "always takes one of its actions");
    spec = Spec();
    spec.players = {spec.players[1]};
    spec.episodes = 40;
    const auto random = RunPolicyEvaluation(spec, {});
    int seen[3] = {0, 0, 0};
    bool choices = random.state == State::Finished;
    for (const float a : g_script.first_actions) {
        choices = choices && (a == 0.0f || a == 1.0f || a == 2.0f);
        if (choices) ++seen[static_cast<int>(a)];
    }
    Check(choices && seen[0] && seen[1] && seen[2], "random choices are the environment's own, all of them");
}

void CheckFailuresAndStop() {
    Use({.fails_at = 3});
    ExpectFailed("a step that fails", Spec(), "The track is closed.");
    Use({.bad_reward_at = 2});
    ExpectFailed("a reward that is no number", Spec(), "No action, Flat: the environment gave a reward");
    Use({.endless = true});
    auto endless = Spec();
    endless.episodes = 1;
    ExpectFailed("an episode that never ends", endless, "Give the environment a step limit");

    std::stop_source stop;
    Script script;
    script.on_step = [&](int step) {
        if (g_script.counts.size() == 2 && step == 2) stop.request_stop();
    };
    Use(std::move(script));
    const auto stopped = RunPolicyEvaluation(Spec(), stop.get_token());
    Check(stopped.state == State::Stopped && stopped.message.empty() && stopped.results.size() == 2 &&
              stopped.results[0].size() == 1 && stopped.results[1].empty() && g_script.alive == 0,
          "a stop keeps the parts that ended and nothing of the one under way");
    Use({});
    auto broken = Spec();
    broken.players.clear();
    const auto before = RunPolicyEvaluation(broken, stop.get_token());
    Check(before.state == State::Stopped && before.results.empty() && g_script.counts.empty(), "stopped before it starts, it asks nothing");
}

}  // namespace

int main() {
    CheckEpisodes();
    CheckRefusals();
    CheckFailuresAndStop();
    if (failures == 0) std::printf("test_rl_policy_evaluation: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
