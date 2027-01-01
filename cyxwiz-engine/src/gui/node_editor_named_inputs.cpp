// Named inputs on the canvas (TOFIX145): adding, naming and removing the inputs
// of a node that declares them (core/named_inputs.h), and the free pin a link is
// dropped on to add one.
#include "node_editor.h"

#include "properties.h"
#include "ui_tokens.h"
#include "../core/graph_node_factory.h"
#include "../core/named_inputs.h"
#include "../core/node_metadata_registry.h"

#include <imgui.h>
#include <imnodes.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <utility>

namespace gui {

namespace {
constexpr const char* kNotOnCanvas = "This step is no longer on the canvas.";
}

void NodeEditor::NamedInputsChanged() {
    SyncParameterDrivenPins();
    RebuildPinLookup();  // a rename or a removal moves pins without adding one
    ClearValidationState();
    if (properties_panel_) properties_panel_->NotifyEdited();
}

std::string NodeEditor::AddNamedInput(int node_id) {
    MLNode* node = FindNodeById(node_id);
    const auto* inputs = node ? cyxwiz::NamedInputsOf(node->type) : nullptr;
    if (!inputs) return kNotOnCanvas;
    auto parameters = node->parameters;
    if (std::string why = cyxwiz::AddNamedInput(parameters, *inputs); !why.empty()) return why;
    SaveUndoState();
    node->parameters = std::move(parameters);
    NamedInputsChanged();
    return {};
}

std::string NodeEditor::RenameNamedInput(int node_id, size_t index, const std::string& name) {
    MLNode* node = FindNodeById(node_id);
    const auto* inputs = node ? cyxwiz::NamedInputsOf(node->type) : nullptr;
    if (!inputs) return kNotOnCanvas;
    auto parameters = node->parameters;
    if (std::string why = cyxwiz::RenameNamedInput(parameters, *inputs, index, name); !why.empty()) return why;
    if (parameters == node->parameters) return {};
    SaveUndoState();
    node->parameters = std::move(parameters);
    NamedInputsChanged();
    return {};
}

std::string NodeEditor::RemoveNamedInput(int node_id, size_t index) {
    MLNode* node = FindNodeById(node_id);
    if (!node) return kNotOnCanvas;
    // An expanded subgraph takes its data in through this pin: without it the
    // group could be neither collapsed nor saved.
    if (index < node->inputs.size()) {
        const int pin = node->inputs[index].id;
        for (const auto& subgraph : subgraphs_) {
            const auto& entries = subgraph.input_pin_mappings;
            if (std::find(entries.begin(), entries.end(), pin) == entries.end()) continue;
            const MLNode* group = FindNodeById(subgraph.subgraph_node_id);
            return "Data enters the subgraph" + (group ? " '" + group->name + "'" : std::string()) +
                   " through this input, so it has to stay.";
        }
    }
    MLNode edited = *node;
    RemovedPin removed;
    if (std::string why = gui::RemoveNamedInput(edited, index, removed); !why.empty()) return why;
    SaveUndoState();
    *node = std::move(edited);
    std::erase_if(links_, [&](const NodeLink& link) { return link.to_node == node_id && link.to_pin == removed.id; });
    spdlog::info("Removed input '{}' of '{}'", removed.name, node->name);
    NamedInputsChanged();
    return {};
}

NodeEditor::NewNamedInput NodeEditor::NewNamedInputFor(int from_pin, int to_node) const {
    NewNamedInput added{};
    const MLNode* node = FindNodeById(to_node);
    const auto* inputs = node ? cyxwiz::NamedInputsOf(node->type) : nullptr;
    const auto [from, source] = FindPinAndNode(from_pin);
    if (!inputs || !source) {
        added.refusal = kNotOnCanvas;
        return added;
    }
    // The link is checked against the pin it would get, on a copy of the node.
    added.node = *node;
    added.next_pin_id = next_pin_id_;
    added.refusal = cyxwiz::AddNamedInput(added.node.parameters, *inputs);
    if (!added.refusal.empty()) return added;
    (void)SyncNamedInputPins(added.node, added.next_pin_id);
    added.refusal = LinkRefusal(*from, *source, added.node, added.node.inputs.back());
    return added;
}

std::string NodeEditor::LinkToNewNamedInput(int from_node, int from_pin, int to_node) {
    NewNamedInput added = NewNamedInputFor(from_pin, to_node);
    if (!added.refusal.empty()) return added.refusal;
    SaveUndoState();
    MLNode& node = *FindNodeById(to_node);
    node = std::move(added.node);
    next_pin_id_ = added.next_pin_id;
    CreateLink(from_pin, node.inputs.back().id, from_node, to_node);
    spdlog::info("Added input '{}' to '{}' with link {}", node.inputs.back().name, node.name, links_.back().id);
    NamedInputsChanged();
    return {};
}

bool NodeEditor::ShowsFreeInputPin(const MLNode& node) {
    const auto* inputs = cyxwiz::NamedInputsOf(node.type);
    return inputs && cyxwiz::NamedInputNames(node.parameters, *inputs).size() < inputs->max_count;
}

void NodeEditor::RenderFreeInputPin(int node_id, float row_height) {
    // A dashed ring in the accent tone: it is not one of the node's inputs yet.
    // imnodes keeps the pin itself (picking, the end of a dragged link) and
    // fills it under the pointer.
    const ImU32 accent = cyxwiz::ui::ToU32(cyxwiz::ui::CurrentTokens().accent_text);
    ImNodes::PushColorStyle(ImNodesCol_Pin, IM_COL32(0, 0, 0, 0));
    ImNodes::PushColorStyle(ImNodesCol_PinHovered, accent);
    ImNodes::BeginInputAttribute(cyxwiz::FreeInputPinId(node_id), ImNodesPinShape_CircleFilled);
    ImGui::Dummy(ImVec2(0, row_height));
    ImNodes::EndInputAttribute();
    ImNodes::PopColorStyle();
    ImNodes::PopColorStyle();

    const ImNodesStyle& style = ImNodes::GetStyle();
    const ImVec2 min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
    const ImVec2 centre(min.x - style.PinOffset, (min.y + max.y) * 0.5f);
    const float radius = style.PinCircleRadius;
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    if (radius < 3.0f) {  // zoomed out: dashes would be dots
        draw_list->AddCircle(centre, radius, accent, 0, style.PinLineThickness);
        return;
    }
    constexpr int kDashes = 5;
    constexpr float kStep = 2.0f * 3.14159265f / kDashes;
    for (int i = 0; i < kDashes; ++i) {
        const float from = kStep * static_cast<float>(i);
        draw_list->PathArcTo(centre, radius, from, from + kStep * 0.6f);
        draw_list->PathStroke(accent, false, style.PinLineThickness);
    }
}

}  // namespace gui
