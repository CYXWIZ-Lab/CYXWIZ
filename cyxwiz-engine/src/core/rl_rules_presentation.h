#pragma once

// What the RL Training Dashboard's Task rules tab says (TOFIX273 4n): what an
// environment simulates, what a policy sees and gives there, what is rewarded
// and what ends an episode, and what the graph's learner makes of it. The
// words come from the plugin (IEnvironmentRulesProvider) when it gives them;
// else from the environment's description, and what neither tells is said to be
// not described. Pure data in and out (no ImGui, no plugin call).

#include "rl/engine_terms.h"
#include "rl_graph_compile.h"
#include "rl_graph_presentation.h"
#include "../plugin/interfaces/i_environment_rules_provider.h"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::rl_rules {

inline constexpr const char* kNotDescribed = "Not described by the plugin";

// Whose environment the page is about
enum class From { Graph, Run };

struct Inputs {
    From from = From::Graph;
    std::string key;  // "<provider>:<id>"
    // As its plugin describes it, without the task's Python terms (or with
    // them, and engine_terms empty: a run whose plugin can no longer be asked)
    plugin::PluginEnvironmentInfo info;
    std::optional<plugin::PluginEnvironmentRules> rules;  // absent: the plugin gives none
    std::string rules_problem;                 // why the plugin's rules are not here; empty: it offers none
    std::vector<rl::EngineTerm> engine_terms;  // the task's Python terms
    std::optional<RLAlgorithm> learner;        // absent: none is wired to the environment
};

struct FlowFact {
    std::string label, value;  // "Environment", "4 observations"
};

// One rule: its name, and its text beside or under it. No name: a remark.
struct Line {
    std::string name, text;
};
struct Row {
    std::string label;  // "Start", "Observations", "Action", "During the episode", "Reward", "Episode end"
    std::vector<Line> lines;
};

// What a check of the page's task steps (core/rl/task_check), and what its
// result holds for: the same settings, plugins and Python terms
struct Target {
    std::string key;  // empty: nothing to check
    std::map<std::string, std::string> settings;
    uint64_t environments = 0;  // the registries' change counts
    uint64_t engine_terms = 0;
    bool operator==(const Target&) const = default;
};

struct Page {
    Target target;      // of a graph's page whose environment could be described
    std::string empty;  // no environment to show: what to do about it, and nothing else is filled
    std::string from;   // whose rules these are
    std::string title, subtitle;
    std::string description;  // the plugin's own words, when it gives no rules
    std::string problem;      // the environment or its rules could not be described: why
    std::array<FlowFact, 3> flow;
    std::vector<Row> rows;  // empty when the environment could not be described
    std::string learns;
    std::vector<rl_graph::Fact> source;  // the provider key and where the rules are written
};

Page BuildPage(const Inputs& in);
// The graph has no Environment node, and no run is here
Page NoEnvironment();
// An environment that cannot be described: its plugin is not loaded, or it refuses the settings
Page Unavailable(const std::string& key, const std::string& reason);

}  // namespace cyxwiz::rl_rules
