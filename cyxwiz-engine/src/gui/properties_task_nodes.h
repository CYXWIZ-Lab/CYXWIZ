#pragma once

// Properties of a task built in the graph: a task node's terms (Observations,
// Rewards, Ends, Start, Actions) and the Environment node's task (its model,
// whether it fits, its own numbers and settings). What is shown comes from
// the presentation model (core/rl_task_presentation.h) and the task view
// (rl_task_view.h); this file draws it and writes the edits back into the
// node's parameters.

namespace gui {

class NodeEditor;
struct MLNode;

namespace properties_task_nodes {

// A task node's settings: what its group is, the term picked on the node,
// "Add a term" and the task's status. True when the node's terms changed.
bool RenderTaskNode(MLNode& node, NodeEditor& editor);

// Whether the environment picked on this Environment node takes its task
// from the graph (the three calls below draw nothing otherwise)
bool TakesTaskFromGraph(const MLNode& environment, NodeEditor& editor);
// The "Model" row, in the Environment node's first rows
bool RenderTaskModelRow(MLNode& environment, NodeEditor& editor);
// The TASK section (does the task fit) and TASK SETTINGS (the task's own
// numbers and its settings), as rows of the Environment node's table
bool RenderTaskSections(MLNode& environment, NodeEditor& editor);

}  // namespace properties_task_nodes
}  // namespace gui
