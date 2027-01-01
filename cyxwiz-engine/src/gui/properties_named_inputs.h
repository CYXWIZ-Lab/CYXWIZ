#pragma once

// The "Inputs" list of a node whose user adds, names and removes its inputs
// (core/named_inputs.h), for any Properties panel. The words come from
// core/named_inputs_presentation.h; the edits go through the NodeEditor, one
// Undo step each.

#include "../core/named_inputs_presentation.h"
#include "node_editor.h"
#include "properties.h"

#include <string>
#include <utility>
#include <vector>

namespace gui {

// The last edit that was refused, shown under its row until the next one.
struct NamedInputsState {
    int refused_pin = -1;  // -1: "Add input"
    std::string refusal;
};

// What puts a source on a row: the node's input pins in their order, and the
// links on them. Compare it with the last frame's and read the context again
// when it differs: a name left out of a list typed into the settings moves the
// inputs after it up without a link coming or going.
struct InputWiring {
    std::vector<int> pins;
    std::vector<std::pair<int, int>> links;  // source node, input pin
    bool operator==(const InputWiring&) const = default;
};
InputWiring InputWiringOf(const NodeEditor& editor, const MLNode& node);

// The list as it is now. `context`: the node's neighbours in the executable
// graph (NodeEditor::GetDataStepContext).
cyxwiz::named_inputs::View NamedInputsView(const NodeEditor& editor, const MLNode& node,
                                           const cyxwiz::NamedInputsDefinition& inputs,
                                           const NodeEditor::DataStepContext& context);

// One row per input and "Add input" below, under the caller's section title.
// True when it changed the node: read its context again.
bool RenderNamedInputs(NodeEditor& editor, const MLNode& node, const cyxwiz::named_inputs::View& view,
                       const NodeEditor::DataStepContext& context, const Properties::OpenTableCallback& open_table,
                       NamedInputsState& state);

}  // namespace gui
