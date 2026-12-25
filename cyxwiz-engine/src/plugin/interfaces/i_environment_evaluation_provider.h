// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// What a fair test of a policy needs to know about an environment (optional):
// conditions worth playing, what a policy's training already covered, and
// which endings are the goal. Only the plugin knows what its settings mean;
// the Engine plays the episodes and keeps the results.
//
// The Engine finds this through
// IPlugin::QueryInterface("IEnvironmentEvaluationProvider") when the plugin
// starts, for a plugin that also offers IEnvironmentProvider (Training
// permission). It changes no other type of the SDK: a plugin without it works
// as before, and an Engine that does not know it never asks. Without it a
// user writes the conditions, the Engine refuses as held out only settings
// equal to the training's, and no ending is called the goal.
//
// Lifetime. The provider is the plugin's own object, as IEnvironmentProvider
// is: it lives until OnShutdown, and the Engine keeps the library loaded while
// it calls. The Engine copies the answer during the call and keeps nothing else.
//
// Threads. The Engine calls it from its main thread and from the thread an
// evaluation runs on, possibly both at once and while a training run steps the
// plugin's environments: answer from what you already know, without a long
// file read, and guard what the calls share.

#include "i_environment_provider.h"

#include <map>
#include <string>
#include <vector>

namespace cyxwiz::plugin {

// One condition to play policies on, for people (UTF-8).
struct PluginEvaluationCondition {
    std::string name;    // "Slopes, difficulty 0.5"; never empty, and no two the same
    std::string text{};  // one sentence: what it tests; may be empty
    // The settings that differ from those DescribeEvaluation was asked about,
    // by PluginEnvironmentSetting::key
    std::map<std::string, std::string> settings{};
};

struct PluginEnvironmentEvaluation {
    std::vector<PluginEvaluationCondition> conditions{};  // in the order to show them; may be empty
    // The endings that mean success, by their names in
    // PluginEnvironmentInfo::endings. Empty: none does. The step limit is no
    // ending, so an environment whose policy should last names none.
    std::vector<std::string> goals{};
};

// How a condition stands to a training.
struct PluginTrainingCoverage {
    // Whether training could have met any part of the condition. Settings that
    // draw from a range cover everything in it, and an overlap is enough. An
    // episode longer than the training's is not covered: training met none of
    // the steps past its limit.
    bool covered = false;
    // What training met, to read after "trained on": "rough ground of
    // difficulty 0 to 0.5"; may be empty
    std::string trained_on{};
};

class IEnvironmentEvaluationProvider {
public:
    virtual ~IEnvironmentEvaluationProvider() = default;

    // Conditions worth playing for a policy trained on environment `id` with
    // these settings (the ones DescribeEnvironment gets), and its goals. False
    // with error when you cannot tell. The Engine refuses the whole answer,
    // and says why, when a condition has no name or another's, or sets what
    // the environment does not have, or when a goal is not one of its endings.
    virtual bool DescribeEvaluation(const std::string& id, const std::map<std::string, std::string>& settings,
                                    PluginEnvironmentEvaluation& evaluation, std::string& error) = 0;

    // Whether a policy trained with the settings `trained` could have met the
    // condition `played`: whole settings, not only what differs; one that is
    // missing is at its default. The seeds are the Engine's to check. False
    // with error when you cannot tell: the Engine then says so.
    virtual bool CompareWithTraining(const std::string& id, const std::map<std::string, std::string>& trained,
                                     const std::map<std::string, std::string>& played, PluginTrainingCoverage& coverage,
                                     std::string& error) = 0;
};

}  // namespace cyxwiz::plugin
