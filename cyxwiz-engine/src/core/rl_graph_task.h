#pragma once

// A task put together in the graph: the task nodes (Observations, Rewards,
// Ends, Start, Actions) wired into an Environment node's five task pins, and
// the rest of the task kept on the Environment node (its model, its own
// numbers, its settings). Read here into one task document
// (core/rl/task_document.h), which is what the plugin behind the environment
// takes. Pure data in and out: the compiler, Properties and the tests agree.

#include "graph_model.h"
#include "rl/task_document.h"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz::rl_graph {

// The Environment node's parameters of a task from the graph, and a task
// node's one parameter
inline constexpr const char* kTaskModelParam = "task_model";
inline constexpr const char* kTaskFieldsParam = "task_fields";
inline constexpr const char* kTaskSettingsParam = "task_settings";
inline constexpr const char* kTaskAboutParam = "task_about";
inline constexpr const char* kTaskTermsParam = "terms";

struct GraphTask {
    rl::TaskDocument document;
    // The task node wired into each task pin, in the document's group order; -1: none
    std::array<int, rl::kTaskGroupCount> node_ids{{-1, -1, -1, -1, -1}};
};

// What is wrong, and the node it is about (-1: none in particular)
struct GraphTaskProblem {
    std::string message;
    int node_id = -1;
};

// The task as the graph has it now. False with what is wrong: a task pin fed
// by two nodes or by a node of another kind, text that is not a list of
// terms, damaged numbers or settings.
bool ReadGraphTask(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                   const gui::MLNode& environment, GraphTask& task, GraphTaskProblem& problem);

// The node of a task's group (the Environment node when the pin is not wired)
int GraphTaskNode(const GraphTask& task, const gui::MLNode& environment, int group);

// The Environment node's settings as the graph makes them: its stored ones
// and, for an environment that takes its task from the graph (`task_setting`
// is its PluginEnvironmentInfo::task_setting), the task document under that
// key. False with what is wrong in the task as the Engine can see it (see
// rl::FindTaskProblem); `settings` then still holds the stored ones.
bool EnvironmentSettings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const gui::MLNode& environment, const std::string& task_setting,
                         std::map<std::string, std::string>& settings, GraphTaskProblem& problem);

// Whether a task node feeds this Environment node (any of its task pins)
bool HasTaskNodes(const std::vector<gui::NodeLink>& links, const gui::MLNode& environment);

// The Environment node a task node feeds; null when it feeds none
const gui::MLNode* TaskEnvironment(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                   const gui::MLNode& task_node);

// Why a link from `from`'s output pin into `to`'s input pin `to_input` (its
// place among the inputs) cannot be: a task node's terms go to the task pin
// of their own kind on an Environment node, and nothing else goes there.
// Empty: the task rules allow the link (it is not about tasks, or it fits).
std::string TaskLinkProblem(const gui::MLNode& from, const gui::NodePin& from_pin, const gui::MLNode& to,
                            size_t to_input);

}  // namespace cyxwiz::rl_graph
