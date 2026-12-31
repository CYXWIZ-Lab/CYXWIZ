#include "rl_rules_presentation.h"

#include "../plugin/interfaces/i_task_provider.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <utility>

namespace cyxwiz::rl_rules {

namespace {

using plugin::PluginEnvironmentInfo;
using plugin::PluginRuleKind;
using plugin::PluginTaskGroup;
using rl_graph::Number;
using rl_graph::Plural;

constexpr const char* kDot = " \xC2\xB7 ";
constexpr const char* kValueOnly = "only a value network sees it, while it trains";
constexpr size_t kChoicesNamed = 6;  // more are counted, not listed

// "0.04 s per action"; two physics ticks at 60 Hz are "0.0333 s"
std::string StepText(double seconds) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.3g s per action", seconds);
    return buf;
}

// The parts that say something, with a dot between
std::string Joined(std::initializer_list<std::string> parts) {
    std::string out;
    for (const auto& part : parts)
        if (!part.empty()) out += (out.empty() ? "" : kDot) + part;
    return out;
}

// "Joint positions (6 values, rad)". A unit of "1" is a number without one, as a quantity's is
std::string Titled(const std::string& name, int size, const std::string& unit) {
    std::string beside = size > 1 ? Plural(size, "value", "values") : std::string();
    if (!unit.empty() && unit != "1") beside += (beside.empty() ? "" : ", ") + unit;
    return beside.empty() ? name : name + " (" + beside + ")";
}

// What the environment accepts for `size` actions from the `first` on
std::string Bounds(const PluginEnvironmentInfo& info, size_t first, size_t size) {
    if (size == 0 || first + size > info.actions.size()) return {};
    const float low = info.actions[first].low, high = info.actions[first].high;
    const int choices = info.actions[first].choices;
    for (size_t i = first; i < first + size; ++i)
        if (info.actions[i].low != low || info.actions[i].high != high || info.actions[i].choices != choices)
            return "each value has its own bounds";
    const auto& names = info.actions[first].choice_names;
    if (size == 1 && !names.empty() && names.size() <= kChoicesNamed) {
        std::string listed;
        for (const auto& name : names) listed += (listed.empty() ? "one of " : ", ") + name;
        return listed;
    }
    if (choices > 0) return (size > 1 ? "each one of " : "one of ") + Plural(choices, "choice", "choices");
    if (std::isfinite(low) && std::isfinite(high)) return Number(low) + " to " + Number(high);
    if (std::isfinite(low)) return Number(low) + " or more";
    if (std::isfinite(high)) return Number(high) + " or less";
    return "without bounds";
}

// The plugin's rules of a kind, as lines
std::vector<Line> Described(const Inputs& in, PluginRuleKind kind) {
    std::vector<Line> lines;
    if (!in.rules) return lines;
    size_t action = 0;
    int64_t observed = 0;
    for (const auto& rule : in.rules->rules) {
        if (rule.kind != kind) continue;
        std::string bounds, seen;
        if (kind == PluginRuleKind::Observation) {
            // What only a value network may see comes last
            if (observed >= in.info.PolicyObservationSize()) seen = kValueOnly;
            observed += rule.size;
        }
        if (kind == PluginRuleKind::Action) {
            bounds = Bounds(in.info, action, static_cast<size_t>(rule.size));
            action += static_cast<size_t>(rule.size);
        }
        lines.push_back({Titled(rule.name, rule.size, rule.unit), Joined({bounds, rule.text, seen})});
    }
    return lines;
}

// The task's Python terms of a group, which the Engine runs
std::vector<Line> PythonLines(const Inputs& in, PluginTaskGroup group) {
    std::vector<Line> lines;
    for (const auto& term : in.engine_terms) {
        if (term.kind.group != static_cast<int>(group)) continue;
        std::string figure;
        if (group == PluginTaskGroup::Rewards) figure = "weight " + Number(term.weight);
        if (group == PluginTaskGroup::Observations) figure = Plural(term.kind.size, "value", "values");
        lines.push_back({term.name, Joined({term.kind.label + ", a Python term the Engine runs", figure,
                                            term.kind.description})});
    }
    return lines;
}

void Append(std::vector<Line>& lines, std::vector<Line> more) {
    for (auto& line : more) lines.push_back(std::move(line));
}

// A task from the graph has no reward and no ending beside its terms: with Python terms alone the
// plugin leaves nothing undescribed
bool NothingBeside(const Inputs& in, const std::vector<Line>& python) {
    return !in.info.task_setting.empty() && !python.empty();
}

std::vector<Row> Rows(const Inputs& in) {
    const PluginEnvironmentInfo& info = in.info;
    Row start{"Start", Described(in, PluginRuleKind::Start)};
    if (start.lines.empty()) start.lines.push_back({"", kNotDescribed});

    Row observations{"Observations", Described(in, PluginRuleKind::Observation)};
    if (observations.lines.empty())
        for (const auto& group : info.observation)
            observations.lines.push_back(
                {Titled(group.name, group.size, group.unit), group.policy_sees ? "" : kValueOnly});
    auto python = PythonLines(in, PluginTaskGroup::Observations);
    if (observations.lines.empty() && python.empty()) observations.lines.push_back({"", kNotDescribed});
    Append(observations.lines, std::move(python));

    Row action{"Action", Described(in, PluginRuleKind::Action)};
    if (action.lines.empty() && std::any_of(info.actions.begin(), info.actions.end(),
                                            [](const auto& one) { return !one.name.empty(); })) {
        for (size_t k = 0; k < info.actions.size(); ++k) {
            const auto& one = info.actions[k];
            const std::string name = one.name.empty() ? "Action " + std::to_string(k + 1) : one.name;
            action.lines.push_back({Titled(name, 1, one.unit), Bounds(info, k, 1)});
        }
    }
    if (action.lines.empty()) {
        const std::string bounds = Bounds(info, 0, static_cast<size_t>(std::max(info.ActionSize(), 0)));
        action.lines.push_back({Plural(info.ActionSize(), "value", "values"), Joined({bounds, kNotDescribed})});
    }

    // Not every environment has any, so none is not missing
    Row during{"During the episode", Described(in, PluginRuleKind::During)};

    Row reward{"Reward", Described(in, PluginRuleKind::Reward)};
    if (reward.lines.empty())
        for (const auto& term : info.reward_terms) reward.lines.push_back({term.name, term.note});
    python = PythonLines(in, PluginTaskGroup::Rewards);
    if (reward.lines.empty() && !NothingBeside(in, python)) reward.lines.push_back({"", kNotDescribed});
    Append(reward.lines, std::move(python));

    Row end{"Episode end", Described(in, PluginRuleKind::Ending)};
    if (end.lines.empty())
        for (const auto& ending : info.endings) end.lines.push_back({ending, ""});
    python = PythonLines(in, PluginTaskGroup::Ends);
    if (end.lines.empty() && !NothingBeside(in, python))
        end.lines.push_back({"Before the step limit", kNotDescribed});
    Append(end.lines, std::move(python));
    end.lines.push_back(info.max_episode_steps > 0
                            ? Line{"Step limit", "Cut after " + Plural(info.max_episode_steps, "action", "actions")}
                            : Line{"Step limit", "None"});
    std::vector<Row> rows{std::move(start), std::move(observations), std::move(action)};
    if (!during.lines.empty()) rows.push_back(std::move(during));
    rows.push_back(std::move(reward));
    rows.push_back(std::move(end));
    return rows;
}

// What the learner does with an environment, as its trainer does it (core/rl): an episode that
// terminated is worth nothing more, one that was only cut goes on from its last observation
std::string Learns(const std::optional<RLAlgorithm>& learner) {
    if (!learner)
        return "No learner is wired to this environment. Join it through a Policy Head or a Q Head to a PPO, SAC, "
               "TD3 or DQN node.";
    // The three that learn from a replay buffer
    const std::string replay = " A terminal state ends the return. An episode that is only cut, by a step limit, could "
                               "have gone on: its return is estimated on from its last observation.";
    switch (*learner) {
        case RLAlgorithm::PPO:
            return "The policy turns the observations into an action. The value network estimates the return still to "
                   "come. PPO collects a rollout from every copy, then updates both networks from it. A terminal state "
                   "ends the return. An episode that is only cut, by a step limit, could have gone on: PPO adds the "
                   "value network's estimate for its last observation.";
        case RLAlgorithm::SAC:
            return "The policy turns the observations into an action with some chance in it. Two Q networks estimate "
                   "the return of an action, and the lower estimate counts. SAC keeps its steps in a replay buffer, "
                   "learns from batches drawn from it, and pays the policy for keeping its actions varied (the entropy "
                   "weight)." +
                   replay;
        case RLAlgorithm::TD3:
            return "The policy turns the observations into one action, the same each time; exploration noise, if any, is "
                   "added only while it trains. Two Q networks estimate the return of an action, and the lower "
                   "estimate counts. TD3 keeps its steps in a replay buffer and learns from batches drawn from it: the "
                   "Q networks at each update, the policy as often as its Policy every setting says." +
                   replay;
        case RLAlgorithm::DQN:
            return "One Q network estimates the return of each choice, and the policy takes the highest; a share of "
                   "the choices is random, to explore. DQN keeps its steps in a replay buffer and learns from batches "
                   "drawn from it, toward the best next choice as a slower target copy of the network sees it." +
                   replay;
    }
    return {};
}

}  // namespace

Page BuildPage(const Inputs& in) {
    const PluginEnvironmentInfo& info = in.info;
    Page page;
    page.from = in.from == From::Run
                    ? "The environment of the run that trains now, as it started."
                    : "The graph's Environment node, with its settings.";
    page.title = info.name.empty() ? info.id : info.name;
    const std::string physics = in.rules ? in.rules->physics : std::string();
    page.subtitle = Joined({physics.empty() ? "Physics: not described by the plugin" : physics,
                            info.step_seconds > 0.0 ? StepText(info.step_seconds) : std::string()});
    if (!in.rules) page.description = info.description;
    page.problem = in.rules_problem;

    int64_t observed = info.PolicyObservationSize();
    for (const auto& term : in.engine_terms)
        if (term.kind.group == static_cast<int>(PluginTaskGroup::Observations)) observed += term.kind.size;
    page.flow = {{{"Environment", Plural(static_cast<int>(observed), "observation", "observations")},
                  {"Engine policy", info.OneChoice()
                                        ? "1 of " + Plural(info.ChoiceCount(), "choice", "choices")
                                        : Plural(info.ActionSize(), "action", "actions")},
                  {"Simulation", "Reward + state"}}};
    page.rows = Rows(in);
    page.learns = Learns(in.learner);
    page.source = {{"Provider key", in.key},
                   {"Rule source", in.rules && !in.rules->source.empty() ? in.rules->source : kNotDescribed}};
    return page;
}

Page NoEnvironment() {
    Page page;
    page.empty = "Add an Environment node to the graph to see its task's rules here.";
    return page;
}

Page Unavailable(const std::string& key, const std::string& reason) {
    Page page;
    page.title = key;
    page.problem = reason;
    return page;
}

}  // namespace cyxwiz::rl_rules
