#pragma once

// The task a task node or an Environment node belongs to, with what the
// plugin behind the environment says about it: the kinds of term it has and
// its check of the task as the graph has it now, with the Engine's own terms
// (Python bundles) among the plugin's. The canvas rows and
// Properties read the same view, so they agree. The plugin is asked when the
// task changes (and now and then while it does not fit, so a model added
// outside the graph is seen), never every frame. Main thread only.

#include "../core/graph_model.h"
#include "../core/rl/engine_terms.h"
#include "../core/rl_graph_task.h"
#include "../plugin/interfaces/i_task_provider.h"

#include <map>
#include <string>
#include <vector>

namespace gui {

struct TaskView {
    // The Environment node the task belongs to; -1: the task node feeds none
    int environment_id = -1;
    // The environment picked there is one a loaded plugin (or the Engine) offers
    bool environment_known = false;
    // The environment picked there takes its task from the graph
    bool takes_task = false;
    // The plugin whose kinds of term the task is made of; empty: none is known
    // (no plugin offers task terms, or several do and the node feeds no
    // Environment that picks one)
    std::string plugin_id{};
    bool described = false;
    cyxwiz::plugin::PluginTaskDescription description{};

    // The task as the graph has it; `read` false: it could not be read
    // (`engine_problem` says why)
    bool read = false;
    cyxwiz::rl_graph::GraphTask task{};
    // The task in its two parts: the plugin's terms, and the Engine's (Python bundles)
    cyxwiz::rl::SplitTask split{};
    // The plugin's part as one document's text (what the plugin is handed); empty when not read
    std::string written{};
    // What the Engine sees is wrong before the plugin is asked; empty: nothing
    std::string engine_problem{};
    int engine_group = -1;
    int engine_term = -1;
    int engine_node = -1;

    // The plugin's check, as a check of the whole task (rl_task::WholeTaskCheck);
    // `checked` false: not asked, or it failed (`plugin_error`)
    bool checked = false;
    cyxwiz::plugin::PluginTaskCheck check{};
    std::string plugin_error{};

    // What the environment measures, for the Engine's terms to read. Asked for
    // only when the task has such a term and the plugin's part fits.
    bool quantities_known = false;
    std::vector<cyxwiz::plugin::PluginEnvironmentQuantity> quantities{};

    const cyxwiz::plugin::PluginTaskDescription* Description() const { return described ? &description : nullptr; }
    const cyxwiz::plugin::PluginTaskCheck* Check() const { return checked ? &check : nullptr; }
};

// The view of the task `node` belongs to: `node` is an Environment node or
// one of the five task nodes (one that feeds several Environment nodes: the
// first that takes its task from the graph). The reference stays good until
// the next call. `watched`: a panel shows this task to be put right, so one
// that does not fit is asked about again every 2 s (a model added in the
// plugin's panel is then seen); the canvas, which draws every task node every
// frame, never makes the plugin work again by itself.
const TaskView& TaskViewOf(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& node,
                           bool watched = false);

// An Environment node's settings as the graph makes them: its stored ones and,
// for an environment that takes its task from the graph (`task_setting` is its
// PluginEnvironmentInfo::task_setting), the task its task nodes describe: what
// the plugin's DescribeEnvironment is asked with. As
// rl_graph::EnvironmentSettings makes them, from the view's reading of the task
// (a panel asks every frame): the task goes in when the Engine sees nothing
// wrong with it, else `problem` says what is.
std::map<std::string, std::string> GraphEnvironmentSettings(const std::vector<MLNode>& nodes,
                                                            const std::vector<NodeLink>& links, const MLNode& environment,
                                                            const std::string& task_setting, bool watched,
                                                            std::string* problem = nullptr);

// A task node's own terms, read from its parameter (kept until the text
// changes). False with the reason when the text is no list of terms.
bool ReadTaskNodeTerms(const MLNode& node, std::vector<cyxwiz::rl::TaskTerm>& terms, std::string& error);

}  // namespace gui
