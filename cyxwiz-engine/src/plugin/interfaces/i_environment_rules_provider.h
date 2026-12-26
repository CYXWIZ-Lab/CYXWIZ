// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// The rules of an environment, in words (optional). An environment's
// description (i_environment_provider.h) says how many numbers a policy sees
// and gives; this says what they are: how an episode starts, each observation
// and action with its unit, what is rewarded and what ends an episode. The
// Engine shows them on the RL Training Dashboard, before and during training.
//
// The Engine finds this through
// IPlugin::QueryInterface("IEnvironmentRulesProvider") when the plugin starts,
// for a plugin that also offers IEnvironmentProvider (Training permission). It
// changes no other type of the SDK: a plugin without it works as before, and
// an Engine that does not know it never asks. The Engine then shows what the
// description says and "Not described by the plugin" for the rest.
//
// Lifetime. The provider is the plugin's own object, as IEnvironmentProvider
// is: it lives until OnShutdown, and the Engine keeps the library loaded while
// it calls. The Engine copies the words during the call and keeps nothing else.
//
// Threads. The Engine calls it from its main thread, one call at a time, and
// may call it while a training run steps the plugin's environments on other
// threads: what the two share is the plugin's to guard. The Engine asks when
// the user looks at an environment's rules, when the environment or its
// settings change, and when a run starts, never every frame: answer from what
// you already know, without a long file read.

#include "i_environment_provider.h"

#include <map>
#include <string>
#include <vector>

namespace cyxwiz::plugin {

// What a rule is about.
//   Start        how an episode starts (what is set, what is random)
//   Observation  numbers the policy sees
//   Action       numbers the policy gives
//   Reward       a part of a step's reward
//   Ending       a terminal state: a reason an episode ends early
//   During       what else happens while an episode runs (pushes, sensor
//                noise, a delayed action); the Engine shows it only when given
// The step limit is not an ending: the Engine shows it from
// PluginEnvironmentInfo::max_episode_steps.
enum class PluginRuleKind { Start = 0, Observation = 1, Action = 2, Reward = 3, Ending = 4, During = 5 };

// One rule, for people (UTF-8).
struct PluginEnvironmentRule {
    PluginRuleKind kind = PluginRuleKind::Start;
    std::string name;    // "Pole angle"; never empty
    std::string text{};  // one sentence: "How far the pole leans from upright"; may be empty
    std::string unit{};  // of an Observation's or an Action's numbers, as SI text: "rad", "m/s"; empty when they have
                         // none or you do not know it. The other kinds say their units in the text.
    int size = 1;        // how many numbers it covers, 1 or more ("Joint positions": 6)
};

// The rules of one environment with one set of settings. Leave out what you
// cannot tell: the Engine then says it is not described, and never guesses.
struct PluginEnvironmentRules {
    std::string physics{};  // what simulates it, with its version ("MuJoCo 4.0.1"); empty: not told
    std::string source{};   // where the rules are written, for a reader who wants to change them
                            // ("inverted_pendulum.xml and its task preset"); empty: not told
    // In the order to show them. The Observation rules together cover the
    // observation, in its order: their sizes add up to those of
    // PluginEnvironmentInfo::observation. The Action rules cover
    // PluginEnvironmentInfo::actions the same way (1 for a choice), and the
    // Engine shows each one's bounds from there.
    // A kind without a rule is one you do not describe; for an environment
    // that never ends early, say so in an Ending rule.
    std::vector<PluginEnvironmentRule> rules{};
};

class IEnvironmentRulesProvider {
public:
    virtual ~IEnvironmentRulesProvider() = default;

    // The rules of environment `id` as these settings make it: the settings
    // IEnvironmentProvider::DescribeEnvironment gets, the task of an
    // environment that takes one from the graph included. Terms of a task
    // that are written in Python are the Engine's: it lists them itself, and
    // the sizes here are yours alone, as in DescribeEnvironment. False with
    // error when you cannot tell. The Engine refuses the whole answer, and
    // says why, when a rule has no name or no numbers, or when the sizes do
    // not add up to what DescribeEnvironment gives for the same settings.
    virtual bool DescribeRules(const std::string& id, const std::map<std::string, std::string>& settings,
                               PluginEnvironmentRules& rules, std::string& error) = 0;
};

}  // namespace cyxwiz::plugin
