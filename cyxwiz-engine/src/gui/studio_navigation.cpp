#include "studio_navigation.h"
#include "../core/live_graph_compile.h"
#include "icons.h"
#include "node_editor.h"
#include "properties.h"
#include "separate_windows.h"
#include "ui_tokens.h"
#include <imgui_internal.h>
#include <imnodes.h>
#include <algorithm>

namespace gui {
namespace {
using Page = StudioPage;
struct Destination {
    Page page;
    const char* label;
    const char* tip;
};
constexpr Destination canvas{Page::Canvas, ICON_FA_DIAGRAM_PROJECT " Studio", "Return to the Studio canvas"};
constexpr Destination locate{Page::Canvas, ICON_FA_DIAGRAM_PROJECT " Locate in Studio", "Select and center this graph node"};
constexpr Destination outline{Page::Outline, ICON_FA_LIST " Graph outline", "Find a node in this graph by name or ID"};
constexpr Destination model{Page::Model, ICON_FA_CUBE " Viewport", "Orbit the current compiled dense network"};
constexpr Destination data{Page::Data, ICON_FA_DATABASE " Data Studio", "Focus Data Studio without changing its open tabs"};
constexpr Destination systemInfo{Page::System, ICON_FA_CIRCLE_INFO " System Information", "Inspect devices, runtime and training details in the Viewport"};
constexpr Destination training{Page::Training, ICON_FA_CHART_LINE " Training", "Focus the Training Dashboard without starting a run"};
constexpr Destination console{Page::Console, ICON_FA_TERMINAL " Console", "Show the existing Console session and log"};
constexpr Destination panels{Page::Panels, ICON_FA_MAGNIFYING_GLASS " Panels", "Find panels and commands in the command palette"};
constexpr Destination properties{Page::Properties, ICON_FA_SLIDERS " Properties", "Open settings for this node"};
constexpr Destination info{Page::Info, ICON_FA_CIRCLE_INFO " Node Info", "Show documentation for this node"};
constexpr Destination debug{Page::Debugger, ICON_FA_BUG " Debugger", "Inspect this node without starting a debug run"};
constexpr Destination view{Page::Model, ICON_FA_CUBE " View in 3D", "Show the dense network. Input and dense layers are selectable."};

bool Button(const char* label, const char* tip, bool active = false) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    if (active) ImGui::PushStyleColor(ImGuiCol_Button, t.accent);
    const bool click = ImGui::Button(label);
    if (active) ImGui::PopStyleColor();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", tip);
    return click;
}
float Width(const char* label) {
    return ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2;
}
} // namespace

void StudioNavigation::Sync(NodeEditor& e) {
    if (generation_ == e.GraphGeneration()) return;
    generation_ = e.GraphGeneration();
    current_ = {};
    restore_ = {};
    history_.clear();
    search_[0] = 0;
    pressed_ = -1;
}

void StudioNavigation::RememberCamera(float zoom, float x, float y) {
    current_.zoom = zoom;
    current_.x = x;
    current_.y = y;
}

void StudioNavigation::BeginCanvas(NodeEditor& e) {
    if (restore_.zoom <= 0.f) return;
    auto place = std::move(restore_);
    restore_ = {};
    const auto* n = e.FindNodeById(place.id);
    if (place.id >= 0 && (!n || place.type != static_cast<int>(n->type) ||
                          place.extension != n->extension_type_id)) return;
    e.pending_focus_node_id_ = -1;
    e.pending_show_nodes_.clear();
    ImGui::GetStateStorage()->SetFloat(ImGui::GetID("##OpeningFitZoom"), 0.f);
    e.zoom_ = place.zoom;
    ImNodes::EditorContextResetPanning({place.x, place.y});
    ImNodes::ClearNodeSelection();
    if (n && e.cached_node_positions_.count(place.id)) ImNodes::SelectNode(place.id);
}

void StudioNavigation::Activate(NodeEditor& e, Page page, int id) {
    Sync(e);
    if (page == Page::Panels) {
        if (open_) open_(page);
        return;
    }
    if (id >= 0 && !e.FindNodeById(id)) return;
    Place from = current_;
    from.id = e.GetSelectedNodeId();
    if (const auto* n = e.FindNodeById(from.id)) {
        from.type = static_cast<int>(n->type);
        from.extension = n->extension_type_id;
    }
    if (page != from.page || (id >= 0 && id != from.id)) {
        if (history_.size() >= 32) history_.erase(history_.begin());
        history_.push_back(std::move(from));
    }
    OpenPlace(e, page, id, false);
}

void StudioNavigation::Back(NodeEditor& e) {
    Sync(e);
    while (!history_.empty()) {
        auto place = std::move(history_.back());
        history_.pop_back();
        const auto* n = e.FindNodeById(place.id);
        if (place.id >= 0 && (!n || static_cast<int>(n->type) != place.type ||
                             n->extension_type_id != place.extension)) continue;
        restore_ = place;
        OpenPlace(e, place.page, place.id, true);
        return;
    }
}

void StudioNavigation::OpenPlace(NodeEditor& e, Page page, int id, bool restore) {
    current_.page = page;
    if (page == Page::Canvas) {
        if (!restore && id >= 0) e.FocusNode(id);
        else e.Raise();
        return;
    }
    if (page == Page::Outline) {
        outline_ = true;
        BringToFront("Graph outline");
        return;
    }
    if (page == Page::Model || page == Page::System) model_ = page == Page::Model;
    using Action = studio_cards::PanelAction;
    const auto action = page == Page::Properties ? Action::Properties : page == Page::Info ? Action::Info :
                        page == Page::Debugger ? Action::Debugger : Action::None;
    if (action != Action::None) {
        auto* node = e.FindNodeById(id);
        if (!node) return;
        if (!restore && e.GetSelectedNodeId() != id) {
            if (current_.zoom > 0.f && e.cached_node_positions_.count(id)) {
                restore_ = current_;
                restore_.id = id;
                restore_.type = static_cast<int>(node->type);
                restore_.extension = node->extension_type_id;
            } else {
                e.FocusNode(id, false);
            }
        }
        if (e.properties_panel_ && id != e.GetSelectedNodeId()) e.properties_panel_->SetSelectedNode(node);
        if (e.node_selected_callback_) e.node_selected_callback_(node, action);
    } else if (open_) {
        open_(page);
    }
}

void StudioNavigation::DrawBar(NodeEditor& e, Page source, int id) {
    Sync(e);
    ImGui::PushID("StudioRoutes");
    const bool selected = id >= 0 && e.FindNodeById(id);
    const bool compact = ImGui::GetContentRegionAvail().x < 330.f;
    const float right = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const char* back = compact ? ICON_FA_ARROW_LEFT : ICON_FA_ARROW_LEFT " Back";
    ImGui::BeginDisabled(history_.empty());
    if (Button(back, "Return to the previous view and selection (Alt+Left)")) Back(e);
    ImGui::EndDisabled();
    constexpr auto more = ICON_FA_LIST " Links";
    std::vector<Destination> hidden;
    auto link = [&](Destination dest) {
        if (!hidden.empty() || ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x +
                                   2 * gap + Width(dest.label) + Width(more) > right) {
            hidden.push_back(dest);
            return;
        }
        ImGui::SameLine();
        if (Button(dest.label, dest.tip, dest.page == source)) {
            current_.page = source;
            Activate(e, dest.page, id);
        }
    };
    if (source == Page::Canvas) {
        link(outline); link(model); link(data); link(systemInfo); link(training); link(console); link(panels);
    } else if (source == Page::Data) {
        if (selected) link({Page::Canvas, ICON_FA_DIAGRAM_PROJECT " Locate input", "Center the training input for this compiled graph"});
        link(outline); link(model); link(panels);
    } else if (source == Page::Properties) {
        link(locate); link(view); link(info); link(debug);
    } else {
        link(selected ? locate : canvas);
        if (selected) { link(properties); link(info); link(debug); }
        link(training); link(console); link(data); link(panels);
    }
    if (!hidden.empty()) {
        if (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + gap + Width(more) <= right) ImGui::SameLine();
        if (Button(more, "More links to engine panels")) ImGui::OpenPopup("##MoreLinks");
        if (ImGui::BeginPopup("##MoreLinks")) {
            for (const auto& dest : hidden) {
                if (ImGui::MenuItem(dest.label)) {
                    current_.page = source;
                    Activate(e, dest.page, id);
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", dest.tip);
            }
            ImGui::EndPopup();
        }
    }
    ImGui::PopID();
}

void StudioNavigation::DrawCanvasLinks(NodeEditor& e) {
    DrawBar(e, Page::Canvas, -1);
}
void StudioNavigation::DrawDataLinks(NodeEditor& e) {
    const auto* live = e.GetLiveCompile();
    const auto* config = live ? live->CleanConfig() : nullptr;
    DrawBar(e, Page::Data, config ? config->data_source_node_id : -1);
}
void StudioNavigation::DrawPropertiesLinks(NodeEditor& e, int id) {
    DrawBar(e, Page::Properties, id);
}
bool StudioNavigation::DrawViewport(NodeEditor& e) {
    Sync(e);
    const char* title = ICON_FA_CUBE " 3D model";
    if (Button(title, model.tip, model_)) {
        current_.page = model_ ? Page::Model : Page::System;
        Activate(e, Page::Model);
    }
    if (ImGui::GetContentRegionAvail().x >= Width(title) + Width(systemInfo.label) + ImGui::GetStyle().ItemSpacing.x)
        ImGui::SameLine();
    const char* system = ImGui::GetContentRegionAvail().x < Width(systemInfo.label) ?
        ICON_FA_CIRCLE_INFO " System" : systemInfo.label;
    if (Button(system, systemInfo.tip, !model_)) {
        current_.page = model_ ? Page::Model : Page::System;
        Activate(e, Page::System);
    }
    DrawBar(e, model_ ? Page::Model : Page::System, e.GetSelectedNodeId());
    ImGui::Separator();
    if (model_) DrawModel(e);
    return model_;
}

void StudioNavigation::DrawOutline(NodeEditor& e) {
    Sync(e);
    if (!history_.empty() && !ImGui::GetIO().WantTextInput && ImGui::GetIO().KeyAlt &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) && ImGui::IsKeyPressed(ImGuiKey_LeftArrow, false))
        Back(e);
    if (!outline_) return;
    if (auto* host = ImGui::FindWindowByName("Asset Browser"); host && host->DockId)
        ImGui::SetNextWindowDockID(host->DockId, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(270, 420), ImGuiCond_FirstUseEver);
    NextWindowMayLeave("Graph outline");
    const bool expanded = ImGui::Begin("Graph outline", &outline_);
    TabMenu("Graph outline", &outline_);
    if (expanded) {
        ImGui::SetNextItemWidth(-1.f);
        ImGui::InputTextWithHint("##Find", "Find in graph", search_, sizeof search_);
        const auto& t = cyxwiz::ui::CurrentTokens();
        ImGui::TextDisabled("%zu nodes / %zu links", e.GetNodes().size(), e.GetLinks().size());
        ImGui::Separator();
        std::size_t count = 0;
        for (const auto& node : e.GetNodes()) {
            const auto label = node.name + "   #" + std::to_string(node.id);
            if (*search_ && !ImStristr(label.c_str(), nullptr, search_, nullptr)) continue;
            ++count;
            ImGui::PushID(node.id);
            const bool active = node.id == e.GetSelectedNodeId();
            const auto start = ImGui::GetCursorScreenPos();
            if (ImGui::Selectable("##row", active, 0, {0, ImGui::GetFrameHeight()})) {
                current_.page = Page::Outline;
                Activate(e, Page::Canvas, node.id);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Locate %s in Studio", label.c_str());
            const auto end = ImGui::GetItemRectMax();
            auto* draw = ImGui::GetWindowDrawList();
            draw->AddCircleFilled({start.x + 6, start.y + ImGui::GetFrameHeight() * .5f}, 4,
                                  ImGui::GetColorU32(NodeCategoryColour(node.category)));
            draw->PushClipRect(start, end, true);
            draw->AddText({start.x + 18, start.y + ImGui::GetStyle().FramePadding.y},
                          ImGui::GetColorU32(active ? t.accent_text : t.text), label.c_str());
            draw->PopClipRect();
            ImGui::PopID();
        }
        if (!count) ImGui::TextWrapped("%s", e.GetNodes().empty() ? "This graph is empty." : "No matching nodes.");
    }
    ImGui::End();
}
} // namespace gui
