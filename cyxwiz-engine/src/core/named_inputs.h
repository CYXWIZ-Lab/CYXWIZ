#pragma once

// Named inputs (TOFIX145): a node whose user decides how many inputs it has
// and names each one, such as an SQL step's tables. The names live in the
// node's saved parameters, one input pin each, in order. A node type declares
// it (NodeMetadata::named_inputs); the pins, the canvas and Properties work
// from the declaration, never from the node type.
//
// Internal to the Engine for now: the plugin SDK sees only the name of the
// struct. No ImGui, no globals.

#include "graph_model.h"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// In the texts, {name} stands for an input's name and {node} for the node's.
struct NamedInputsDefinition {
    // The parameter with the names of two or more inputs, as a list
    // (column_list.h). It wins when it is not blank.
    const char* list_parameter = "";
    // The parameter with the name of a single input; "" when the list holds
    // that one too.
    const char* single_parameter = "";
    // The first input's name until the user gives it one.
    const char* default_name = "input";
    // An added input is called this plus 2, 3, ...: the first one not taken.
    const char* new_name_prefix = "input";
    size_t min_count = 1;
    size_t max_count = 1;
    ::gui::PinType pin_type = ::gui::PinType::Dataset;  // there is a cyxwiz::gui too
    // What a pin brings: its tooltip on the canvas.
    const char* pin_description = "";
    // Why a link was removed: the name of its pin left the settings.
    const char* removed_reason = "";
    // What a name is for, under the list in Properties.
    const char* hint = "";
    // What to do instead of adding one more at max_count.
    const char* full_advice = "";
    // Why a name cannot be used, "" when it can. Null: any name can.
    std::string (*name_problem)(const std::string& name) = nullptr;
};

// The names, in pin order. With nothing set, the default name.
std::vector<std::string> NamedInputNames(const std::map<std::string, std::string>& parameters,
                                         const NamedInputsDefinition& inputs);

// Each edit changes the parameters, or changes nothing and says why; "" when
// it was done. One name is written to single_parameter, two or more to
// list_parameter, so a graph from before the list existed reads the same.
std::string AddNamedInput(std::map<std::string, std::string>& parameters, const NamedInputsDefinition& inputs);
// The name is trimmed. Two names that differ only in upper and lower case
// count as the same.
std::string RenameNamedInput(std::map<std::string, std::string>& parameters, const NamedInputsDefinition& inputs,
                             size_t index, const std::string& name);
std::string RemoveNamedInput(std::map<std::string, std::string>& parameters, const NamedInputsDefinition& inputs,
                             size_t index);

// Why input `index` cannot keep its name or its place (a list typed into the
// settings can hold what the edits above refuse); "" when it can.
std::string NamedInputProblem(const std::vector<std::string>& names, const NamedInputsDefinition& inputs, size_t index);
// Why no input can be added now, or why none can be removed; "" when one can.
std::string AddNamedInputBlock(size_t count, const NamedInputsDefinition& inputs);
std::string RemoveNamedInputBlock(size_t count, const NamedInputsDefinition& inputs);

std::string NamedInputPinDescription(const NamedInputsDefinition& inputs, const std::string& name);
std::string NamedInputRemovedReason(const NamedInputsDefinition& inputs, const std::string& name,
                                    const std::string& node_name);

// The free pin: a node that can take one more input shows one pin after its
// last, a place to drop a link on. It is drawn, never stored: it is not one of
// the node's inputs, so no file, check or run sees it. Its id is made from the
// node's, below -1 ("no pin") where no real pin id is.
inline constexpr const char* kFreeInputPinHint = "Drop a link here to add an input";
constexpr int FreeInputPinId(int node_id) { return -2 - node_id; }
// The node whose free pin has this id, or -1: a real pin, or no pin.
constexpr int NodeOfFreeInputPin(int pin_id) { return pin_id <= -2 ? -2 - pin_id : -1; }

}  // namespace cyxwiz
