#pragma once

// The task a task node or an Environment node belongs to, with what the
// plugin behind the environment says about it: the kinds of term it has and
// its check of the task as the graph has it now. The canvas rows and
// Properties read the same view, so they agree. The plugin is asked when the
// task changes (and now and then while it does not fit, so a model added
// outside the graph is seen), never every frame. Main thread only.

#include "../core/graph_model.h"
#include "../core/rl_graph_task.h"
#include "../plugin/interfaces/i_task_provider.h"

#include <string>
#include <vector>

namespace gui {

struct TaskView {
    // The Environment node the task belongs to; -1: the task node feeds none
    int environment_id = -1;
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
    // What the Engine sees is wrong before the plugin is asked; empty: nothing
    std::string engine_problem{};
    int engine_group = -1;
    int engine_term = -1;
    int engine_node = -1;

    // The plugin's check; `checked` false: not asked, or it failed (`plugin_error`)
    bool checked = false;
    cyxwiz::plugin::PluginTaskCheck check{};
    std::string plugin_error{};

    const cyxwiz::plugin::PluginTaskDescription* Description() const { return described ? &description : nullptr; }
    const cyxwiz::plugin::PluginTaskCheck* Check() const { return checked ? &check : nullptr; }
};

// The view of the task `node` belongs to: `node` is an Environment node or
// one of the five task nodes. The reference stays good until the next call.
const TaskView& TaskViewOf(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& node);

// A task node's own terms, read from its parameter (for a node that feeds no
// Environment). False with the reason when the text is no list of terms.
bool ReadTaskNodeTerms(const MLNode& node, std::vector<cyxwiz::rl::TaskTerm>& terms, std::string& error);

}  // namespace gui
