#include "studio_navigation.h"
#include "../core/live_graph_compile.h"
#include "../core/studio_toolbar_presentation.h"
#include "../core/studio_canvas_layout.h"
#include "../core/studio_inspector_presentation.h"
#include "icons.h"
#include "appearance_settings.h"
#include "node_editor.h"
#include "studio_groups.h"
#include "properties.h"
#include "separate_windows.h"
#include "ui_tokens.h"
#include "ui_buttons.h"
#include <imgui_internal.h>
#include <imnodes.h>
#include <algorithm>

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
constexpr Destination model{Page::Model, ICON_FA_CUBE " Viewport", "Inspect the compiled network or explore a read-only architecture pattern"};
constexpr Destination data{Page::Data, ICON_FA_DATABASE " Data Studio", "Focus Data Studio without changing its open tabs"};
constexpr Destination systemInfo{Page::System, ICON_FA_CIRCLE_INFO " System Information", "Inspect devices, runtime and training details in the Viewport"};
constexpr Destination training{Page::Training, ICON_FA_CHART_LINE " Training", "Focus the Training Dashboard without starting a run"};
constexpr Destination console{Page::Console, ICON_FA_TERMINAL " Console", "Show the existing Console session and log"};
constexpr Destination panels{Page::Panels, ICON_FA_MAGNIFYING_GLASS " Panels", "Find panels and commands in the command palette"};
constexpr Destination properties{Page::Properties, ICON_FA_SLIDERS " Properties", "Open settings for this node"};
constexpr Destination info{Page::Info, ICON_FA_CIRCLE_INFO " Node Info", "Show documentation for this node"};
constexpr Destination debug{Page::Debugger, ICON_FA_BUG " Debugger", "Inspect this node without starting a debug run"};
constexpr Destination view{Page::Model, ICON_FA_CUBE " View in 3D", "Inspect this node in the compiled model. The current filter may hide it."};

// A selected dock tab can be visible without having keyboard focus. Reveal a
// background tab or minimized window first, so the toggle never hides it unseen.
bool PanelShown(const char* name, bool open) {
    const auto* w = open ? ImGui::FindWindowByName(name) : nullptr;
    return w && !w->Collapsed && (!w->DockIsActive || w->DockTabIsVisible) &&
           !(w->Viewport && (w->Viewport->Flags & ImGuiViewportFlags_IsMinimized));
}

enum class CanvasIcon { Outline, Map, Inspector };

// Reserve the same glyph slot for all three icons, independent of the node font pack.
constexpr auto iconSlot = "    ";
bool CanvasToggle(CanvasIcon icon, bool on, const char* tip, bool enabled = true) {
    namespace ui = cyxwiz::ui;
    ImGui::PushID(static_cast<int>(icon));
    const bool clicked = ui::GhostButton(iconSlot, enabled, "Node inspector is unavailable", on);
    const auto a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    const float x = (a.x + b.x) * .5f, y = (a.y + b.y) * .5f;
    const float r = std::min(b.x - a.x, b.y - a.y) * .28f;
    const auto& t = ui::CurrentTokens();
    const ImU32 ink = ui::ToU32(on ? t.accent_text : enabled ? t.text : t.text_dim);
    auto* d = ImGui::GetWindowDrawList();
    if (icon == CanvasIcon::Map) {
        const ImVec2 points[] = {{x-r,y-r*.65f}, {x-r/3,y-r}, {x+r/3,y-r*.65f}, {x+r,y-r},
                                 {x+r,y+r*.65f}, {x+r/3,y+r}, {x-r/3,y+r*.65f}, {x-r,y+r}};
        d->AddPolyline(points, 8, ink, ImDrawFlags_Closed, 1.4f);
        d->AddLine(points[1], points[6], ink, 1.2f);
        d->AddLine(points[2], points[5], ink, 1.2f);
    } else {
        d->AddRect({x-r,y-r}, {x+r,y+r}, ink, 2.f, 0, 1.5f);
        const float split = x + (icon == CanvasIcon::Outline ? -.35f : .35f) * r;
        d->AddLine({split,y-r}, {split,y+r}, ink, 1.4f);
    }
    if (enabled && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
    ImGui::PopID();
    return clicked;
}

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
    LeaveBlock();
    inspector_page_ = Page::Properties;
    inspector_node_ = -1;
    inspector_focus_ = false;
    fit_requested_ = false;
}

void StudioNavigation::RememberCamera(float zoom, float x, float y, float width, float height, bool fitted) {
    if (width <= 0 || height <= 0) return;
    current_.width = width;
    current_.height = height;
    current_.fitted = fitted;
    current_.zoom = zoom;
    current_.x = x;
    current_.y = y;
}

bool StudioNavigation::BeginCanvas(NodeEditor& e, float width, float height) {
    if (restore_.zoom <= 0.f || width <= 0 || height <= 0) return false;
    auto place = std::move(restore_);
    restore_ = {};
    const auto* n = e.FindNodeById(place.id);
    if (place.id >= 0 && (!n || place.type != static_cast<int>(n->type) ||
                          place.extension != n->extension_type_id)) return false;
    e.pending_focus_node_id_ = -1;
    e.pending_show_nodes_.clear();
    using cyxwiz::studio_canvas::RestoredPan;
    const bool resized = width != place.width || height != place.height;
    // Use the normal post-layout Fit pass for a fitted view. Manual views
    // keep their scale, even when Studio was hidden throughout the resize.
    // Locate clears Fit even when the dock size is unchanged. Restore it
    // on Back so a later maximize continues to follow the graph.
    if (place.fitted) fit_requested_ = true;
    e.zoom_ = place.zoom;
    ImNodes::EditorContextResetPanning({RestoredPan(place.x, place.width, width),
                                       RestoredPan(place.y, place.height, height)});
    ImNodes::ClearNodeSelection();
    if (n && e.placed_this_frame_.count(place.id)) {
        e.group_view_->Reveal(place.id);
        ImNodes::SelectNode(place.id);
    }
    return resized;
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
    from.yaw = yaw_;
    from.pitch = pitch_;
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
        if (place.page == Page::Model || place.page == Page::System) {
            yaw_ = place.yaw;
            pitch_ = place.pitch;
            e.selected_node_id_ = place.id;
            if (e.properties_panel_) e.properties_panel_->SetSelectedNode(e.FindNodeById(place.id));
        }
        OpenPlace(e, place.page, place.id, true);
        return;
    }
}

void StudioNavigation::OpenPlace(NodeEditor& e, Page page, int id, bool restore) {
    current_.page = page;
    if (page == Page::Canvas) {
        if (!restore && id >= 0) {
            restore_ = {};  // An explicit Locate takes priority over deferred canvas selection.
            e.FocusNode(id);
        }
        else e.Raise();
        return;
    }
    if (page == Page::Outline) {
        outline_ = true;
        BringToFront("Graph outline");
        return;
    }
    if (page == Page::Model || page == Page::System) model_ = page == Page::Model;
    if (page == Page::Model && id >= 0 && !restore) {
        pattern_id_.clear();
        LeaveBlock();
    }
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
        // A central Viewport hides Studio. Publish the ID now so a second
        // shortcut cannot read the previous selection before BeginCanvas.
        if (id != e.GetSelectedNodeId()) {
            e.selected_node_id_ = id;
            if (e.properties_panel_) e.properties_panel_->SetSelectedNode(node);
        }
        e.PublishNodeSelection(node, action);
    } else if (open_) {
        open_(page);
    }
}

void StudioNavigation::DrawBar(NodeEditor& e, Page source, int id) {
    Sync(e);
    ImGui::PushID("StudioRoutes");
    const bool selected = id >= 0 && e.FindNodeById(id);
    const bool in_viewport = source == Page::Model || source == Page::System;
    const bool compact = ImGui::GetContentRegionAvail().x < 330.f;
    const float right = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const char* back = compact ? ICON_FA_ARROW_LEFT : ICON_FA_ARROW_LEFT " Back";
    auto route_button = [&](const char* label, const char* tip, bool active = false) {
        if (!in_viewport) return Button(label, tip, active);
        const bool hit = cyxwiz::ui::GhostButton(label, true, nullptr, active);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        return hit;
    };
    const auto width = [&](const char* label) {
        return in_viewport ? cyxwiz::ui::ButtonWidth(label, cyxwiz::ui::ButtonSize::Small) : Width(label);
    };
    ImGui::BeginDisabled(history_.empty());
    if (route_button(back, "Return to the previous view and selection (Alt+Left)")) Back(e);
    ImGui::EndDisabled();
    constexpr auto more = ICON_FA_LIST " Links";
    if (source == Page::Model && selected) {
        const auto title = inspector::InstanceName(e.GetNodes(), *e.FindNodeById(id)) + "  #" + std::to_string(id);
        if (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::CalcTextSize(title.c_str()).x +
            width(more) + 2 * gap < right) ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(cyxwiz::ui::CurrentTokens().accent_text, "%s", title.c_str());
        ImGui::PopTextWrapPos();
    }
    std::vector<Destination> hidden;
    auto link = [&](Destination dest) {
        if (!hidden.empty() || ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x +
                                   2 * gap + width(dest.label) + width(more) > right) {
            hidden.push_back(dest);
            return;
        }
        ImGui::SameLine();
        if (route_button(dest.label, dest.tip, dest.page == source)) {
            current_.page = source;
            Activate(e, dest.page, id);
        }
    };
    if (source == Page::Canvas) {
        link(model);
        link(training);
    } else if (source == Page::Data) {
        if (selected) link({Page::Canvas, ICON_FA_DIAGRAM_PROJECT " Locate input", "Center the training input for this compiled graph"});
        link(outline); link(model); link(panels);
    } else if (source == Page::Properties) {
        link(locate); link(view); link(info); link(debug);
    } else {
        link(selected ? locate : canvas);
        if (selected) { link(properties); link(info); link(debug); }
        if (source == Page::System) link(training);
        else hidden.push_back(training);
        hidden.insert(hidden.end(), {outline, console, data, panels});
    }
    if (!hidden.empty()) {
        if (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + gap + width(more) <= right) ImGui::SameLine();
        if (route_button(more, "More links to engine panels")) ImGui::OpenPopup("##MoreLinks");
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
    ImGui::PushID("StudioView");
    const auto gap = ImGui::GetStyle().ItemSpacing.x;
    const float available = ImGui::GetContentRegionAvail().x;
    namespace ui = cyxwiz::ui;
    const auto pct = st::ZoomText(e.zoom_);
    const auto out = st::ZoomOut(e.zoom_), in = st::ZoomIn(e.zoom_);
    const auto width = [](const char* label) { return ui::ButtonWidth(label, ui::ButtonSize::Small); };
    constexpr auto fit_label = ICON_FA_EXPAND " Fit";
    const float icon = width(iconSlot);
    const float zoom_width = width(fit_label) + width(ICON_FA_MINUS) + ImGui::CalcTextSize("200%").x +
                             width(ICON_FA_PLUS) + 3 * gap;
    const bool compact = inspector::FoldCanvasTools(available, zoom_width, icon, gap);
    const float right = ImGui::GetCursorPosX() + available;
    const bool outline_shown = PanelShown("Graph outline", outline_);
    if (CanvasToggle(CanvasIcon::Outline, outline_shown, outline_shown ? "Hide graph outline" :
                     "Show graph outline to find a node by name or ID")) {
        if (outline_shown) outline_ = false;
        else {
            current_.page = Page::Canvas;
            Activate(e, Page::Outline);
        }
    }
    ImGui::SameLine();
    if (compact) {
        if (ui::GhostButton((pct + " " ICON_FA_CHEVRON_DOWN "###CanvasZoom").c_str()))
            ImGui::OpenPopup("CanvasTools");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit, zoom and minimap");
        if (ImGui::BeginPopup("CanvasTools")) {
            e.group_view_->Controls(e, true);
            if (ImGui::MenuItem("Fit all nodes", "F")) fit_requested_ = true;
            if (ImGui::MenuItem("Zoom out", "-", false, out.enabled)) e.ZoomAroundCentre(-1);
            if (ImGui::MenuItem("Zoom in", "+", false, in.enabled)) e.ZoomAroundCentre(1);
            if (ImGui::MenuItem("Minimap", "M", e.show_minimap_)) e.show_minimap_ = !e.show_minimap_;
            ImGui::EndPopup();
        }
    } else {
        if (ui::GhostButton(fit_label)) fit_requested_ = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit all nodes in the current canvas (F)");
        ImGui::SameLine();
        if (ui::GhostButton(ICON_FA_MINUS, out.enabled, out.reason.c_str())) e.ZoomAroundCentre(-1);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom out around the center (-)");
        ImGui::SameLine();
        const float scale_x = ImGui::GetCursorPosX();
        const float scale_w = ImGui::CalcTextSize("200%").x;
        ImGui::SetCursorPosX(scale_x + (scale_w - ImGui::CalcTextSize(pct.c_str()).x) * .5f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(pct.c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Use the mouse wheel over the canvas to zoom around the pointer.");
        ImGui::SameLine(scale_x + scale_w + gap);
        if (ui::GhostButton(ICON_FA_PLUS, in.enabled, in.reason.c_str())) e.ZoomAroundCentre(1);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom in around the center (+)");
        const float tools_right = right - 2 * icon - gap;
        const float x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + gap;
        if (x + width(ICON_FA_OBJECT_GROUP) + gap < tools_right) {
            ImGui::SameLine();
            e.group_view_->Controls(e, false);
        }
        ImGui::SameLine(tools_right);
        if (CanvasToggle(CanvasIcon::Map, e.show_minimap_, "Show or hide the minimap (M)"))
            e.show_minimap_ = !e.show_minimap_;
    }
    if (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + gap + icon <= right)
        ImGui::SameLine(right - icon);
    bool* visible = e.properties_panel_ ? e.properties_panel_->GetVisiblePtr() : nullptr;
    const bool inspecting = PanelShown("Properties", visible && *visible);
    if (CanvasToggle(CanvasIcon::Inspector, inspecting, inspecting ? "Hide node inspector" :
                     "Show node inspector for Settings, Info and Debug", visible != nullptr)) {
        *visible = !inspecting;
        if (*visible) BringToFront("Properties");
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
void StudioNavigation::PrepareViewport() {
    // Apply only explicit layout requests, before Begin. Ordinary panel links
    // must respect the user's saved dock or detached window.
    const ImGuiID target = viewport_target_;
    viewport_target_ = 0;
    if (!target) return;
    if (auto* leaf = ImGui::DockBuilderGetNode(target); leaf && leaf->IsLeafNode()) {
        ImGui::SetNextWindowDockID(target, ImGuiCond_Always);
        ImGui::SetNextWindowFocus();
    }
}

bool StudioNavigation::DrawViewport(NodeEditor& e) {
    Sync(e);
    namespace ui = cyxwiz::ui;
    auto* studio = ImGui::FindWindowByName(NodeEditor::kWindowId);
    const auto dock = ImGui::GetWindowDockID();
    const bool central = studio && dock && studio->DockId == dock;
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const auto width = [](const char* label) { return ui::ButtonWidth(label, ui::ButtonSize::Small); };
    const bool compact = ImGui::GetContentRegionAvail().x < 700.f;
    bool first = true;
    auto next = [&](const char* label) {
        if (!first && ImGui::GetItemRectMax().x + gap + width(label) <= right) ImGui::SameLine();
        first = false;
    };
    auto tool = [&](const char* label, const char* tip, bool on = false) {
        next(label);
        const bool hit = ui::GhostButton(label, true, nullptr, on);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        if (on) {
            const auto end = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddLine({ImGui::GetItemRectMin().x, end.y}, end,
                ImGui::GetColorU32(ui::CurrentTokens().accent_text), 2.f);
        }
        return hit;
    };
    if (tool(ICON_FA_CUBE " Model", model.tip, model_) && !model_) {
        current_.page = Page::System;
        Activate(e, Page::Model);
    }
    if (tool(compact ? ICON_FA_CIRCLE_INFO " System" : systemInfo.label, systemInfo.tip, !model_) && model_) {
        current_.page = Page::Model;
        Activate(e, Page::System);
    }
    const char* layout = central ? ICON_FA_COMPRESS " Dock below" : ICON_FA_EXPAND " Return to center";
    if (model_ && layout_ == Layout::Orbit) {
        if (tool(compact ? ICON_FA_ROTATE_LEFT : ICON_FA_ROTATE_LEFT " Reset orbit",
                 "Reset the model camera. Drag or focus the scene and use arrow keys to orbit.")) {
            yaw_ = .53f;
            pitch_ = .29f;
        }
    }
    if (tool(layout, central ? "Dock below Studio to see the graph and model together" :
                              "Return the Viewport to the Studio tab group above")) {
        if (!studio || !studio->DockId || !studio->DockNode) {
            e.Raise();
        } else if (!central) {
            viewport_home_ = dock;
            viewport_target_ = studio->DockId;
        } else {
            // Reuse the lower tab group when possible. A one-tab group can
            // disappear on expansion. Fall back to a new resizable split.
            auto* root = ImGui::DockNodeGetRootNode(studio->DockNode);
            auto below = [&](ImGuiID id) {
                auto* n = id ? ImGui::DockBuilderGetNode(id) : nullptr;
                return n && n->IsLeafNode() && ImGui::DockNodeGetRootNode(n) == root &&
                       n->Pos.y > studio->Pos.y && n->Pos.x < studio->Pos.x + studio->Size.x &&
                       n->Pos.x + n->Size.x > studio->Pos.x;
            };
            if (below(viewport_home_)) viewport_target_ = viewport_home_;
            else if (auto* console_window = ImGui::FindWindowByName("Console");
                     console_window && below(console_window->DockId)) viewport_target_ = console_window->DockId;
            else if (auto* dashboard = ImGui::FindWindowByName("Training Dashboard");
                     dashboard && below(dashboard->DockId) && dashboard->DockNode &&
                     dashboard->DockNode->Size.x > 48.f * ImGui::GetFontSize()) {
                // When expansion removed the last tab on the lower left,
                // restore that split beside the plots, leaving Studio its height.
                ImGui::DockContextQueueDock(GImGui, nullptr, dashboard->DockNode, ImGui::GetCurrentWindow(),
                                            ImGuiDir_Left, .58f, false);
            } else ImGui::DockContextQueueDock(GImGui, nullptr, studio->DockNode, ImGui::GetCurrentWindow(),
                                             ImGuiDir_Down, .5f, false);
            e.Raise();
        }
    }
    next(iconSlot);
    const bool shown = PanelShown("Graph outline", outline_);
    if (CanvasToggle(CanvasIcon::Outline, shown, shown ? "Hide graph outline" : "Show graph outline")) {
        outline_ = !shown;
        if (outline_) BringToFront("Graph outline");
    }
    next(iconSlot);
    bool* visible = e.properties_panel_ ? e.properties_panel_->GetVisiblePtr() : nullptr;
    const bool inspecting = PanelShown("Properties", visible && *visible);
    if (CanvasToggle(CanvasIcon::Inspector, inspecting, inspecting ? "Hide node inspector" :
                     "Show node inspector", visible != nullptr)) {
        *visible = !inspecting;
        if (*visible) BringToFront("Properties");
    }
    if (model_) DrawModel(e);
    if (!model_ || pattern_id_.empty()) DrawBar(e, model_ ? Page::Model : Page::System, e.GetSelectedNodeId());
    return model_;
}

void StudioNavigation::DrawOutline(NodeEditor& e) {
    Sync(e);
    if (!history_.empty() && !ImGui::GetIO().WantTextInput && ImGui::GetIO().KeyAlt &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) && ImGui::IsKeyPressed(ImGuiKey_LeftArrow, false))
        Back(e);
    if (!outline_) return;
    // The debugger owns its recording outline while occupying the Studio dock.
    // Keep the live canvas outline available beside a detached debugger.
    const auto* debugger = ImGui::FindWindowByName("###StudioDebuggerPanel");
    const auto* canvas_window = ImGui::FindWindowByName(NodeEditor::kWindowId);
    if (debugger && debugger->WasActive && canvas_window && canvas_window->DockId && debugger->DockId == canvas_window->DockId &&
        PanelShown("###StudioDebuggerPanel", true)) return;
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
                    const auto* studio = ImGui::FindWindowByName(NodeEditor::kWindowId);
                    const auto* viewport = ImGui::FindWindowByName("Viewport");
                    const bool in_model = model_ && pattern_id_.empty() && viewport && viewport->WasActive &&
                        PanelShown("Viewport", true) && studio && studio->DockId && studio->DockId == viewport->DockId;
                    current_.page = in_model ? Page::Model : Page::Outline;
                    Activate(e, in_model ? inspector_page_ : Page::Canvas, node.id);
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Select %s %s in Studio%s%s", name.c_str(), id.c_str(),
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
