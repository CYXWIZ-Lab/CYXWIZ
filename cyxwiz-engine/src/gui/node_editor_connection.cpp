// node_editor_connection.cpp
// Connection Tracking Module for NodeEditor
//
// This module contains connection tracking and validation functions for variadic pins
// in the visual node editor. It provides utilities to query pin connections, validate
// new connections, and manage connection limits.

#include "node_editor.h"
#include "../core/language_graph.h"
#include "subgraph_presentation.h"
#include "icons.h"
#include "separate_windows.h"
#include "ui_tokens.h"
#include "../core/fitted_state_link.h"
#include "../core/named_inputs.h"
#include "../core/rl_graph_task.h"
#include <imgui.h>
#include <imnodes.h>
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace gui {

namespace {
constexpr const char* kNeedsFlatten = "Shape mismatch - Flatten needed";
}

// ========== Connection Tracking for Variadic Pins ==========

std::pair<const MLNode*, const NodePin*> NodeEditor::FindPinAndNode(int pin_id) const {
    for (const auto& node : nodes_) {
        for (const auto& pin : node.inputs) {
            if (pin.id == pin_id) {
                return {&node, &pin};
            }
        }
        for (const auto& pin : node.outputs) {
            if (pin.id == pin_id) {
                return {&node, &pin};
            }
        }
    }
    return {nullptr, nullptr};
}

const NodePin* NodeEditor::FindPinById(int pin_id) const { return FindPinAndNode(pin_id).second; }

int NodeEditor::GetConnectionCount(int pin_id) const {
    int count = 0;
    for (const auto& link : links_) {
        const auto display = detail::DisplaySubgraphLink(link, nodes_, subgraphs_);
        if (link.from_pin == pin_id || link.to_pin == pin_id ||
            (display && (display->from_pin == pin_id || display->to_pin == pin_id))) {
            count++;
        }
    }
    return count;
}

std::vector<int> NodeEditor::GetConnectedPins(int pin_id) const {
    std::vector<int> connected;
    for (const auto& link : links_) {
        if (link.from_pin == pin_id) {
            connected.push_back(link.to_pin);
        } else if (link.to_pin == pin_id) {
            connected.push_back(link.from_pin);
        }
    }
    return connected;
}

bool NodeEditor::IsPinFull(int pin_id) const {
    const NodePin* pin = FindPinById(pin_id);
    return !pin || IsPinFull(*pin);  // Unknown pin is considered full
}

bool NodeEditor::IsPinFull(const NodePin& pin) const {
    if (pin.max_connections == PIN_UNLIMITED) {
        return false;  // Never full
    }

    return GetConnectionCount(pin.id) >= pin.max_connections;
}

bool NodeEditor::IsPinConnected(int pin_id) const {
    return GetConnectionCount(pin_id) > 0;
}

bool NodeEditor::CanAcceptConnection(int pin_id) const {
    return !IsPinFull(pin_id);
}

std::vector<NodeLink> NodeEditor::GetLinksToPin(int pin_id) const {
    std::vector<NodeLink> result;
    for (const auto& link : links_) {
        if (link.to_pin == pin_id) {
            result.push_back(link);
        }
    }
    return result;
}

std::vector<NodeLink> NodeEditor::GetLinksFromPin(int pin_id) const {
    std::vector<NodeLink> result;
    for (const auto& link : links_) {
        if (link.from_pin == pin_id) {
            result.push_back(link);
        }
    }
    return result;
}

bool NodeEditor::ValidateLink(int from_pin, int to_pin, std::string& error) const {
    const auto [from_node, source] = FindPinAndNode(from_pin);
    const auto [to_node, target] = FindPinAndNode(to_pin);

    if (!source || !target) {
        error = "Invalid pin ID";
        return false;
    }

    std::string refusal = LinkRefusal(*from_node, *source, *to_node, *target);
    if (refusal.empty()) return true;
    if (refusal == kNeedsFlatten) {
        // Store pending connection for auto-insert dialog
        const_cast<NodeEditor*>(this)->pending_flatten_from_node_ = from_node->id;
        const_cast<NodeEditor*>(this)->pending_flatten_to_node_ = to_node->id;
        const_cast<NodeEditor*>(this)->pending_flatten_from_pin_ = from_pin;
        const_cast<NodeEditor*>(this)->pending_flatten_to_pin_ = to_pin;
        const_cast<NodeEditor*>(this)->show_auto_insert_flatten_dialog_ = true;
    }
    error = std::move(refusal);
    return false;
}

std::string NodeEditor::LinkRefusal(const MLNode& from, const NodePin& source, const MLNode& to,
                                    const NodePin& target) const {
    if (detail::CrossesExpandedSubgraphBoundary(from.id, to.id, subgraphs_))
        return "Collapse the subgraph before changing external connections.";

    // Source must be output, target must be input
    if (source.is_input) return "Source must be an output pin";
    if (!target.is_input) return "Target must be an input pin";

    if (!cyxwiz::language_graph::LinkAllowed(from, source, to, target))
        return "Connect matching language training ports.";

    // Fitted values reach only the State input of the same kind of node.
    if (std::string words = cyxwiz::StateLinkRefusal({from.type, source.type}, {to.type, target.type}); !words.empty())
        return words;

    // A task node's terms go to the task pin of their kind on an Environment
    // node, and nothing else goes there (before the Tensor rule: it lets any
    // type meet a Tensor)
    if (source.type == PinType::Task || target.type == PinType::Task) {
        const auto pin = std::find_if(to.inputs.begin(), to.inputs.end(),
                                      [&](const NodePin& input) { return input.id == target.id; });
        const auto to_input = static_cast<size_t>(pin - to.inputs.begin());
        if (std::string words = cyxwiz::rl_graph::TaskLinkProblem(from, source, to, to_input); !words.empty())
            return words;
    }

    // Tensor is compatible with most data types for flexibility
    if (source.type != target.type && source.type != PinType::Tensor && target.type != PinType::Tensor)
        return "Incompatible pin types";

    // Check if target pin can accept more connections
    if (IsPinFull(target)) return "Target pin has reached maximum connections";

    // Check for duplicate links
    for (const auto& link : links_) {
        if (link.from_pin == source.id && link.to_pin == target.id) return "Connection already exists";
    }

    if (from.id == to.id) return "Cannot connect node to itself";

    // Shape-based validation: Check for Conv2D/MaxPool2D (4D) → Dense (2D) mismatch
    if (Is4DOutputNode(from.type) && Expects2DInput(to.type)) return kNeedsFlatten;

    return {};
}

std::string NodeEditor::StateLinkRefusalFor(int from_pin, int to_pin) const {
    const MLNode* from_node = nullptr;
    const MLNode* to_node = nullptr;
    const NodePin* source = nullptr;
    const NodePin* target = nullptr;
    for (const auto& node : nodes_) {
        for (const auto& pin : node.outputs)
            if (pin.id == from_pin) from_node = &node, source = &pin;
        for (const auto& pin : node.inputs)
            if (pin.id == to_pin) to_node = &node, target = &pin;
    }
    if (!source || !target) return {};
    return cyxwiz::StateLinkRefusal({from_node->type, source->type}, {to_node->type, target->type});
}

void NodeEditor::TrackLinkDrag() {
    int started = -1;
    if (ImNodes::IsLinkStarted(&started)) link_drag_pin_ = started;
    if (link_drag_pin_ < 0) return;
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        link_drag_pin_ = -1;
        return;
    }
    // Over a pin the dragged link cannot reach: say why before the drop.
    int hovered = -1;
    if (!ImNodes::IsPinHovered(&hovered) || hovered == link_drag_pin_) return;
    const NodePin* start = FindPinById(link_drag_pin_);
    if (!start) return;
    std::string words;
    if (const int node = cyxwiz::NodeOfFreeInputPin(hovered); node >= 0) {
        // Over a free pin: what the drop does, or why it will be refused. (A
        // drag that began at one has a negative id, so it stopped above: it
        // needs no words.)
        if (start->is_input) return;
        words = NewNamedInputFor(link_drag_pin_, node).refusal;
        if (words.empty()) {
            ImGui::SetTooltip("%s", cyxwiz::kFreeInputPinHint);
            return;
        }
    } else {
        const NodePin* over = FindPinById(hovered);
        if (!over || start->is_input == over->is_input) return;
        words = start->is_input ? StateLinkRefusalFor(hovered, link_drag_pin_)
                                : StateLinkRefusalFor(link_drag_pin_, hovered);
        if (words.empty()) return;
    }
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.0f);
    ImGui::TextColored(t.error, "%s Cannot link", ICON_FA_CIRCLE_XMARK);
    ImGui::TextUnformatted(words.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

void NodeEditor::RenderLinkRefusalNotice() {
    if (link_refusal_text_.empty()) return;
    if (ImGui::GetTime() > link_refusal_until_) {
        link_refusal_text_.clear();
        return;
    }
    const auto& t = cyxwiz::ui::CurrentTokens();
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                                   ImGuiWindowFlags_NoMove;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, t.rounding_card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, t.card_padding);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, t.bg_raised);
    ::gui::NextWindowFollowsCurrent();
    // Centred at the top of the canvas, clear of the search bar at its left.
    const float wrap = std::max(160.0f, std::min(ImGui::GetFontSize() * 34.0f, canvas_size_.x - 48.0f));
    ImGui::SetNextWindowPos(ImVec2(canvas_origin_.x + canvas_size_.x * 0.5f, canvas_origin_.y + 12.0f), ImGuiCond_Always,
                            ImVec2(0.5f, 0.0f));
    if (ImGui::Begin("##LinkRefusalNotice", nullptr, flags)) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
        ImGui::TextColored(t.error, "%s Cannot link", ICON_FA_CIRCLE_XMARK);
        ImGui::TextUnformatted(link_refusal_text_.c_str());
        ImGui::PopTextWrapPos();
        // Hovering keeps it up.
        if (ImGui::IsWindowHovered()) link_refusal_until_ = ImGui::GetTime() + 3.0;
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
}

}  // namespace gui
