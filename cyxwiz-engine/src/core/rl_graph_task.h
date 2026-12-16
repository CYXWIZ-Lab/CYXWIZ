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

// The term of this group and name on a task node that feeds an Environment,
// and the node it is on (-1: none has it). `index`: its place in the node's list.
int FindGraphTerm(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int group,
                  const std::string& name, int& index, rl::TaskTerm& term);

// The Environment node's settings as the graph makes them: its stored ones
// and, for an environment that takes its task from the graph (`task_setting`
// is its PluginEnvironmentInfo::task_setting), the task document under that
// key, without the task's Python terms, which go under rl::kEngineTermsSetting.
// False with what is wrong in the task as the Engine can see it (see
// rl::FindTaskProblem and rl::FindEngineTermProblem); `settings` then still
// holds the stored ones.
bool EnvironmentSettings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const gui::MLNode& environment, const std::string& task_setting,
                         std::map<std::string, std::string>& settings, GraphTaskProblem& problem);

// What WriteGraphTask added: the new task node of each group, by its id in
// the edited graph (-1: the group had its node already, or has no terms)
struct GraphTaskEdit {
    std::array<int, rl::kTaskGroupCount> added{{-1, -1, -1, -1, -1}};
};

// Puts `document` into the graph as the task of the Environment node
// `environment_id` (a task file opened as nodes): its model, its own numbers,
// its settings and its words go onto the Environment node, each group's terms
// onto the task node wired into its pin. A group with terms and no node gets
// a new node of its kind, wired in, with ids above every id in the graph. A
// wired node whose group the document leaves empty stays, with no terms.
// False when the graph has no such Environment node.
bool WriteGraphTask(std::vector<gui::MLNode>& nodes, std::vector<gui::NodeLink>& links, int environment_id,
                    const rl::TaskDocument& document, GraphTaskEdit& edit);

// Whether a task node feeds this Environment node (any of its task pins)
bool HasTaskNodes(const std::vector<gui::NodeLink>& links, const gui::MLNode& environment);

// The Environment nodes a task node feeds (in the order of the links)
std::vector<const gui::MLNode*> TaskEnvironments(const std::vector<gui::MLNode>& nodes,
                                                 const std::vector<gui::NodeLink>& links, const gui::MLNode& task_node);
// Whether a task node feeds this Environment node
bool FeedsEnvironment(const std::vector<gui::NodeLink>& links, const gui::MLNode& task_node, int environment_id);

// Why a link from `from`'s output pin into `to`'s input pin `to_input` (its
// place among the inputs) cannot be: a task node's terms go to the task pin
// of their own kind on an Environment node, and nothing else goes there.
// Empty: the task rules allow the link (it is not about tasks, or it fits).
std::string TaskLinkProblem(const gui::MLNode& from, const gui::NodePin& from_pin, const gui::MLNode& to,
                            size_t to_input);

}  // namespace cyxwiz::rl_graph
