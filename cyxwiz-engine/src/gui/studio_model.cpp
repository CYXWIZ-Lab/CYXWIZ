#include "studio_navigation.h"
#include "../core/live_graph_compile.h"
#include "../core/studio_model_presentation.h"
#include "icons.h"
#include "node_editor.h"
#include "ui_tokens.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace gui {
namespace {
using cyxwiz::studio_model::Layer;

std::vector<Layer> DensePath(NodeEditor& editor) {
    const auto* live = editor.GetLiveCompile();
    const auto* config = live ? live->CleanConfig() : nullptr;
    std::vector<Layer> path;
    if (!config) return path;
    auto add = [&](int id, std::size_t size) {
        if (size && editor.GetNodeForConfiguration(id)) path.push_back({id, size});
    };
    // An empty shape multiplies to one in the graph compiler before the
    // schema is available. A real one-feature input has a known shape.
    if (editor.GetNodeForConfiguration(config->data_source_node_id))
        path.push_back({config->data_source_node_id, config->input_shape.empty() ? 0 : config->input_size});
    for (const auto& layer : config->layers) {
        if (layer.type == NodeType::Dense && layer.units > 0)
            add(layer.node_id, static_cast<std::size_t>(layer.units));
    }
    return path;
}

ImU32 Tint(ImVec4 color, float alpha = 1.f) {
    color.w *= alpha;
    return ImGui::GetColorU32(color);
}
} // namespace

void StudioNavigation::DrawModel(NodeEditor& editor) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto path = DensePath(editor);
    if (path.empty() || (path.size() == 1 && editor.GetNodeForConfiguration(path[0].node)->type != NodeType::Dense)) {
        ImGui::TextWrapped("The 3D model shows the input and dense layers of the current compiled network.");
        ImGui::TextWrapped("Open a graph with dense layers and check its compile status in Studio.");
        return;
    }

    const int selected = editor.GetSelectedNodeId();
    const auto focus = std::find_if(path.begin(), path.end(), [=](const Layer& l) { return l.node == selected; });
    // Limit drawing cost for deep models. Every layer remains reachable in the picker.
    constexpr std::size_t limit = 16;
    const std::size_t pos = focus == path.end() ? 0 : static_cast<std::size_t>(focus - path.begin());
    const auto first = path.size() <= limit || pos < limit / 2 ? 0 : std::min(pos - limit / 2, path.size() - limit);
    const auto last = std::min(first + limit, path.size());
    const std::vector<Layer> layers(path.begin() + first, path.begin() + last);
    auto label = [&](const Layer& l) {
        const auto* n = editor.GetNodeForConfiguration(l.node);
        return n->name + "  #" + std::to_string(l.node) + "   /   " +
               (l.units ? std::to_string(l.units) : "Width pending");
    };
    const float reset = ImGui::GetFrameHeight();
    ImGui::SetNextItemWidth(std::max(32.f, ImGui::GetContentRegionAvail().x - reset - ImGui::GetStyle().ItemSpacing.x));
    const std::string preview = focus == path.end() ? "Select a layer" : label(*focus);
    if (ImGui::BeginCombo("##Layer", preview.c_str(), ImGuiComboFlags_HeightRegular)) {
        for (const auto& l : path) {
            ImGui::PushID(l.node);
            if (ImGui::Selectable(label(l).c_str(), selected == l.node)) {
                current_.page = StudioPage::Model;
                Activate(editor, StudioPage::Properties, l.node);
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Choose a layer to focus its Properties. The number after / is the unit count.");
    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_ROTATE_LEFT "##orbit", {reset, reset})) {
        yaw_ = .53f;
        pitch_ = .29f;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Reset the 3D camera");
    std::string widths;
    for (const auto& l : layers) {
        if (!widths.empty()) widths += "  >  ";
        widths += l.units ? std::to_string(l.units) : "Input pending";
    }
    if (path.size() > limit) widths += "  (selected section)";
    ImGui::TextWrapped("%s   /   Sampled dense network", widths.c_str());

    const auto scene = cyxwiz::studio_model::Project(layers, yaw_, pitch_);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const auto room = ImGui::GetContentRegionAvail();
    const ImVec2 size{std::max(1.f, room.x), std::max(112.f, room.y - ImGui::GetTextLineHeightWithSpacing())};
    ImGui::InvisibleButton("##NetworkOrbit", size);
    auto* draw = ImGui::GetWindowDrawList();
    const ImVec2 end{origin.x + size.x, origin.y + size.y};
    draw->PushClipRect(origin, end, true);
    draw->AddRectFilled(origin, end, Tint(t.plot_bg), 6.f);
    const float scale = .45f * std::min(size.x / scene.extent_x, size.y / scene.extent_y);
    const float radius = std::clamp(5.f * scale, 1.6f, 5.f);
    const auto mouse = ImGui::GetMousePos();
    const bool hovered = ImGui::IsItemHovered();
    float nearest = 14.f * 14.f;
    int hit = -1;
    std::vector<ImVec2> points;
    points.reserve(scene.points.size());
    for (const auto& p : scene.points) {
        const ImVec2 screen{origin.x + size.x * .5f + p.x * scale, origin.y + size.y * .5f + p.y * scale};
        points.push_back(screen);
        const float dx = mouse.x - screen.x, dy = mouse.y - screen.y;
        const float dist = dx * dx + dy * dy;
        if (hovered && dist < nearest) {
            nearest = dist;
            hit = static_cast<int>(p.layer);
        }
    }
    for (std::size_t j = 1; j < layers.size(); ++j) {
        const auto count = scene.offsets[j] - scene.offsets[j - 1];
        const bool active = layers[j].node == selected || layers[j - 1].node == selected;
        const auto line = Tint(active ? t.accent_text : t.info, active ? .18f : .09f);
        for (auto i = scene.offsets[j]; i < scene.offsets[j + 1]; ++i) {
            for (std::size_t k = 0; k < std::min<std::size_t>(count, 5); ++k) {
                const auto source = scene.offsets[j - 1] + ((i - scene.offsets[j]) * 3 + k * 13) % count;
                draw->AddLine(points[source], points[i], line);
            }
        }
    }
    std::vector<std::size_t> order(points.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return scene.points[a].depth < scene.points[b].depth; });
    for (const auto i : order) {
        const auto j = scene.points[i].layer;
        const bool active = layers[j].node == selected || static_cast<int>(j) == hit;
        const auto color = active ? t.accent_text : cyxwiz::ui::SeriesColour(t, static_cast<int>((first + j) % 6));
        if (active) draw->AddCircleFilled(points[i], radius * 2.1f, Tint(color, .16f), 10);
        draw->AddCircleFilled(points[i], radius, Tint(color), 10);
    }
    draw->PopClipRect();
    if (ImGui::IsItemActivated()) pressed_ = hit;
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0, 4.f)) {
        pressed_ = -1;
        const auto delta = ImGui::GetIO().MouseDelta;
        yaw_ += delta.x * .008f;
        pitch_ = std::clamp(pitch_ - delta.y * .008f, -1.35f, 1.35f);
    }
    if (hit >= 0 && !ImGui::IsMouseDragging(0, 4.f)) {
        ImGui::SetTooltip("%s units\nClick for Properties or drag to orbit", label(layers[hit]).c_str());
        if (ImGui::IsItemDeactivated() && pressed_ == hit) {
            current_.page = StudioPage::Model;
            Activate(editor, StudioPage::Properties, layers[hit].node);
        }
    }
    if (!ImGui::IsMouseDown(0)) pressed_ = -1;
    ImGui::TextDisabled("Drag to orbit  /  Click to inspect");
}
} // namespace gui
