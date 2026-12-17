#include "studio_navigation.h"
#include "../core/live_graph_compile.h"
#include "../core/studio_toolbar_presentation.h"
#include "../core/studio_inspector_presentation.h"
#include "icons.h"
#include "appearance_settings.h"
#include "node_editor.h"
#include "properties.h"
#include "separate_windows.h"
#include "ui_tokens.h"
#include <imgui_internal.h>
#include <imnodes.h>
#include <algorithm>
#include <cmath>

namespace gui {
namespace inspector = cyxwiz::studio_inspector;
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
    inspector_page_ = Page::Properties;
    inspector_node_ = -1;
    inspector_focus_ = false;
    wide_camera_ = {};
    narrow_ = fit_requested_ = false;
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
    if (page != current_.page || (id >= 0 && id != e.GetSelectedNodeId()))
        RememberPlace(e, current_.page);
    OpenPlace(e, page, id, false);
}

void StudioNavigation::RememberPlace(NodeEditor& e, StudioPage source) {
    Place from = current_;
    from.page = source;
    from.id = e.GetSelectedNodeId();
    if (const auto* n = e.FindNodeById(from.id)) {
        from.type = static_cast<int>(n->type);
        from.extension = n->extension_type_id;
    }
    if (history_.size() >= 32) history_.erase(history_.begin());
    history_.push_back(std::move(from));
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

void StudioNavigation::FocusInspector(StudioPage page) {
    current_.page = page;
    inspector_page_ = page;
    inspector_focus_ = true;
}

bool StudioNavigation::DrawInspector(NodeEditor& e, const MLNode& node) {
    Sync(e);
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto color = [&](Page page) {
        return page == Page::Debugger ? t.warning : page == Page::Info ? t.info : t.accent_text;
    };
    const auto tab = [&](Page page, const char* label, const char* tip, bool first = false) {
        if (!first && ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + Width(label) <=
                      ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x)
            ImGui::SameLine();
        const bool active = inspector_page_ == page;
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Text, color(page));
            ImGui::PushStyleColor(ImGuiCol_Button, cyxwiz::ui::Mix(t.bg_panel, color(page), .16f));
        }
        if (Button(label, tip)) FocusInspector(page);
        if (active) {
            ImGui::PopStyleColor(2);
            const auto a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddLine({a.x, b.y}, b, ImGui::GetColorU32(color(page)), 2.f);
        }
    };
    tab(Page::Properties, ICON_FA_SLIDERS " Settings", properties.tip, true);
    tab(Page::Info, ICON_FA_CIRCLE_INFO " Info", info.tip);
    tab(Page::Debugger, ICON_FA_BUG " Debug", debug.tip);
    if (inspector_focus_ || inspector_node_ != node.id) {
        inspector_focus_ = false;
        inspector_node_ = node.id;
        focus_time_ = ImGui::GetTime();
        ImGui::SetScrollY(0);
    }
    const auto cue = color(inspector_page_);
    const auto title = inspector::InstanceName(e.GetNodes(), node) + "  #" + std::to_string(node.id);
    const char* mode = inspector_page_ == Page::Info ? "Node information" :
                       inspector_page_ == Page::Debugger ? "Studio Debugger" : "Properties";
    const auto start = ImGui::GetCursorScreenPos();
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(cue, "%s   /   %s", mode, title.c_str());
    ImGui::PopTextWrapPos();
    if (ImGui::GetTime() - focus_time_ < .9)
        ImGui::GetWindowDrawList()->AddLine({start.x - 3, start.y},
            {start.x - 3, ImGui::GetItemRectMax().y}, ImGui::GetColorU32(cue), 2.f);
    if (inspector_page_ == Page::Properties || !inspector_) {
        DrawPropertiesLinks(e, node.id);
        return true;
    }

    if (Button(locate.label, locate.tip)) Activate(e, Page::Canvas, node.id);
    const bool is_debug = inspector_page_ == Page::Debugger;
    const char* full = is_debug ? "Open Studio Debugger" : "Open Info panel";
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + Width(full) <=
        ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x) ImGui::SameLine();
    if (Button(full, is_debug ? "Inspect this node in the full debugger without starting a run" :
                               "Open the separate Info window for this node"))
        inspector_(inspector_page_, node, true);
    ImGui::Separator();
    inspector_(inspector_page_, node, false);
    if (is_debug) {
        if (const auto it = node.parameters.find("units"); it != node.parameters.end()) {
            ImGui::SeparatorText("Graph context");
            ImGui::TextWrapped("Units   %s", it->second.c_str());
        } else if (node.type == NodeType::ReLU) {
            ImGui::SeparatorText("Graph context");
            ImGui::TextWrapped("ReLU   max(0, x)");
        }
    }
    ImGui::SeparatorText("Inputs and outputs");
    int count = 0;
    for (const auto& link : e.GetLinks()) {
        if (link.to_node != node.id && link.from_node != node.id) continue;
        const bool incoming = link.to_node == node.id;
        const auto* other = e.FindNodeById(incoming ? link.from_node : link.to_node);
        if (!other) continue;
        ++count;
        ImGui::PushID(link.id);
        const auto name = inspector::InstanceName(e.GetNodes(), *other) + "  #" + std::to_string(other->id);
        const auto label = std::string(incoming ? ICON_FA_ARROW_LEFT " In   " : ICON_FA_ARROW_RIGHT " Out  ") + name;
        if (ImGui::Selectable(label.c_str())) Activate(e, Page::Canvas, other->id);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Locate %s in Studio", name.c_str());
        const auto pin = [](const std::vector<NodePin>& pins, int id) {
            for (const auto& p : pins)
                if (p.id == id && !p.name.empty()) return p.name;
            return "Pin #" + std::to_string(id);
        };
        const auto out = pin(incoming ? other->outputs : node.outputs, link.from_pin);
        const auto in = pin(incoming ? node.inputs : other->inputs, link.to_pin);
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("%s  " ICON_FA_ARROW_RIGHT "  %s", out.c_str(), in.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopID();
    }
    if (!count) ImGui::TextDisabled("No connected pins");
    return false;
}

bool StudioNavigation::TakeFit() {
    const bool pending = fit_requested_;
    fit_requested_ = false;
    return pending;
}

void StudioNavigation::DrawViewControls(NodeEditor& e) {
    namespace st = cyxwiz::studio_toolbar;
    const auto fit_id = ImGui::GetID("##OpeningFitZoom");
    ImGui::PushID("StudioView");
    const auto gap = ImGui::GetStyle().ItemSpacing.x;
    const float available = ImGui::GetContentRegionAvail().x;
    const auto fit = [&] { fit_requested_ = true; };
    const auto narrow = [&] {
        narrow_ = !narrow_;
        if (narrow_) {
            wide_camera_ = current_;
            fit();
        } else if (wide_camera_.zoom > 0.f) {
            e.zoom_ = wide_camera_.zoom;
            ImNodes::EditorContextResetPanning({wide_camera_.x, wide_camera_.y});
            ImGui::GetStateStorage()->SetFloat(fit_id, 0.f);
            wide_camera_ = {};
        } else fit();
    };
    const auto preset = [&](int percent) {
        const ImVec2 pan = ImNodes::EditorContextGetPanning();
        const ImVec2 center((e.canvas_size_.x * .5f - pan.x) / e.zoom_,
                            (e.canvas_size_.y * .5f - pan.y) / e.zoom_);
        e.zoom_ = percent / 100.f;
        const int id = e.GetSelectedNodeId();
        if (id >= 0 && e.cached_node_positions_.count(id)) e.FocusNode(id, false);
        else e.CenterViewOn(center);
    };
    const char* narrow_label = ICON_FA_DESKTOP " Narrow";
    const char* map_label = ICON_FA_BORDER_ALL " Minimap";
    const char* fit_label = ICON_FA_EXPAND " Fit";
    const auto pct = std::to_string(static_cast<int>(std::lround(e.zoom_ * 100))) + "%";
    const float essential = Width(fit_label) + Width(ICON_FA_MINUS) + Width(ICON_FA_PLUS) +
        Width("200%") + Width(narrow_label) + Width(map_label) + gap * 5;
    float all = essential;
    for (int p : inspector::zoom_presets)
        all += Width((std::to_string(p) + "%").c_str()) + gap;
    const bool compact = available < essential;
    if (!compact) {
        if (Button(fit_label, "Fit all nodes in the current canvas")) fit();
        ImGui::SameLine();
        ImGui::BeginDisabled(!st::ZoomOut(e.zoom_).enabled);
        if (Button(ICON_FA_MINUS, "Zoom out around the center (-)")) e.ZoomAroundCentre(-1);
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (Button(pct.c_str(), "Choose a zoom level for the selected node")) ImGui::OpenPopup("Presets");
        ImGui::SameLine();
        ImGui::BeginDisabled(!st::ZoomIn(e.zoom_).enabled);
        if (Button(ICON_FA_PLUS, "Zoom in around the center (+)")) e.ZoomAroundCentre(1);
        ImGui::EndDisabled();
        if (available >= all) {
            for (int p : inspector::zoom_presets) {
                ImGui::SameLine();
                const auto label = std::to_string(p) + "%";
                ImGui::PushID(p);
                if (Button(label.c_str(), "Zoom to this scale and center the selection", pct == label)) preset(p);
                ImGui::PopID();
            }
        }
        ImGui::SameLine();
        if (Button(narrow_label, narrow_ ? "Restore the previous canvas width and framing" :
                   "Preview the graph in a 466 px canvas without resizing the engine", narrow_)) narrow();
        ImGui::SameLine();
        if (Button(map_label, "Show or hide the existing graph navigator (M)", e.show_minimap_))
            e.show_minimap_ = !e.show_minimap_;
    } else {
        if (Button(("View  " + pct + "##view").c_str(), "Fit, zoom, narrow canvas and minimap"))
            ImGui::OpenPopup("Presets");
        if (available >= Width("View  200%") + gap + Width(narrow_label)) {
            ImGui::SameLine();
            if (Button(narrow_label, "Toggle the 466 px canvas preview", narrow_)) narrow();
        }
    }
    if (ImGui::BeginPopup("Presets")) {
        if (ImGui::MenuItem("Fit all nodes")) fit();
        if (ImGui::MenuItem("Narrow canvas", nullptr, narrow_)) narrow();
        if (ImGui::MenuItem("Minimap", "M", e.show_minimap_)) e.show_minimap_ = !e.show_minimap_;
        ImGui::Separator();
        for (int p : inspector::zoom_presets) {
            const auto label = std::to_string(p) + "%";
            if (ImGui::MenuItem(label.c_str(), nullptr, pct == label)) preset(p);
        }
        ImGui::EndPopup();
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
        ImGui::InputTextWithHint("##Find", "Find by name or #ID", search_, sizeof search_);
        const auto& t = cyxwiz::ui::CurrentTokens();
        ImGui::TextDisabled("%zu nodes / %zu links", e.GetNodes().size(), e.GetLinks().size());
        ImGui::Separator();
        auto* icons = NodeIconFont(static_cast<IconPack>(NodeIconPack()));
        if (!icons) icons = ImGui::GetFont();
        std::size_t count = 0;
        for (size_t group = 0; group < inspector::headings.size(); ++group) {
            bool heading = false;
            int dense = 0, relu = 0;
            for (const auto& node : e.GetNodes()) {
                const int ordinal = node.type == NodeType::Dense ? ++dense : node.type == NodeType::ReLU ? ++relu : 0;
                if (static_cast<size_t>(inspector::Stage(node)) != group) continue;
                const auto name = inspector::DisplayName(node, ordinal);
                if (!inspector::Matches(search_, node, name)) continue;
                if (!heading) {
                    ImGui::Spacing();
                    ImGui::TextDisabled("%s", inspector::headings[group]);
                    heading = true;
                }
                ++count;
                ImGui::PushID(node.id);
                const bool active = node.id == e.GetSelectedNodeId();
                const auto id = "#" + std::to_string(node.id);
                const auto units = node.parameters.find("units");
                const auto value = node.type == NodeType::Dense && units != node.parameters.end()
                                     ? units->second : std::string();
                const auto start = ImGui::GetCursorScreenPos();
                if (ImGui::Selectable("##row", active, 0, {0, ImGui::GetFrameHeight()})) {
                    current_.page = Page::Outline;
                    Activate(e, Page::Canvas, node.id);
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Locate %s %s in Studio%s%s", name.c_str(), id.c_str(),
                                      value.empty() ? "" : "\nOutput units  ", value.c_str());
                if (ImGui::IsItemVisible()) {
                    const auto end = ImGui::GetItemRectMax();
                    auto* draw = ImGui::GetWindowDrawList();
                    const float y = start.y + ImGui::GetStyle().FramePadding.y;
                    const float text_x = start.x + ImGui::GetFontSize() + 10;
                    const float id_x = end.x - ImGui::CalcTextSize(id.c_str()).x - 5;
                    draw->PushClipRect(start, end, true);
                    draw->AddText(icons, ImGui::GetFontSize(), {start.x + 3, y},
                                  ImGui::GetColorU32(NodeCategoryColour(node.category)),
                                  e.GetNodeIcon(node.type));
                    draw->AddText({id_x, y}, ImGui::GetColorU32(t.text_dim), id.c_str());
                    float right = id_x - 6;
                    const float badge = ImGui::CalcTextSize(value.c_str()).x + 10;
                    if (!value.empty() && right - badge > text_x + 36) {
                        draw->AddRectFilled({right - badge, y - 1}, {right, y + ImGui::GetFontSize() + 1},
                                            ImGui::GetColorU32(t.bg_raised), 4);
                        draw->AddText({right - badge + 5, y}, ImGui::GetColorU32(t.text), value.c_str());
                        right -= badge + 5;
                    }
                    if (right > text_x) {
                        draw->PushClipRect({text_x, start.y}, {right, end.y}, true);
                        draw->AddText({text_x, y}, ImGui::GetColorU32(active ? t.accent_text : t.text), name.c_str());
                        draw->PopClipRect();
                    }
                    draw->PopClipRect();
                }
                ImGui::PopID();
            }
        }
        if (!count) ImGui::TextWrapped("%s", e.GetNodes().empty() ? "This graph is empty." : "No matching nodes.");
    }
    ImGui::End();
}
} // namespace gui
