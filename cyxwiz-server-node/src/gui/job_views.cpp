#include "gui/job_views.h"

#include "gui/look.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cyxwiz::servernode::gui {

namespace ui = cyxwiz::ui;

namespace {

float Room() { return ImGui::GetContentRegionAvail().x; }

// The loss of each epoch so far. The one under the mouse says its number.
void Curve(const std::vector<core::JobNow::Point>& points, float height) {
    const auto& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float width = Room(), line = Px(2.0f);
    ImGui::Dummy({width, height});
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImU32 ground = ImGui::GetColorU32(ui::Mix(CurrentSurfaces().card, t.text, 0.10f));
    draw->AddRectFilled({at.x, at.y + height - Px(1.0f)}, {at.x + width, at.y + height}, ground);
    const int first = points.front().epoch, last = points.back().epoch;
    std::vector<ImVec2> path;
    for (const auto& point : points) {
        const float along = last > first ? float(point.epoch - first) / float(last - first) : 0.0f;
        path.push_back({at.x + line + along * (width - 2.0f * line), at.y + line + (1.0f - point.height) * (height - 3.0f * line)});
    }
    const ImU32 ink = ImGui::GetColorU32(t.accent_text);
    draw->AddPolyline(path.data(), static_cast<int>(path.size()), ink, ImDrawFlags_None, line);
    if (!ImGui::IsItemHovered()) return;
    const float x = ImGui::GetIO().MousePos.x;
    size_t nearest = 0;
    for (size_t i = 1; i < path.size(); ++i) {
        if (std::abs(path[i].x - x) < std::abs(path[nearest].x - x)) nearest = i;
    }
    draw->AddCircleFilled(path[nearest], Px(4.0f), ink);
    ImGui::SetTooltip("Epoch %d: %.4g", points[nearest].epoch, points[nearest].loss);
}

}  // namespace

void BeginJobCard(const core::JobNow& job, int index) {
    const auto& t = ui::CurrentTokens();
    BeginCard(("##job" + std::to_string(index)).c_str(), Room());
    const bool curve = !job.curve.empty() || !job.loss.empty();
    const float room = Room(), gap = Px(32.0f);
    const bool beside = curve && room - gap >= Px(620.0f);
    const float width = beside ? std::floor((room - gap) * 0.516f) : room;  // 320 to 300, as they grow

    ImGui::BeginGroup();
    {
        const float left = ImGui::GetCursorScreenPos().x, state = WidthOf(Face::Body, job.state);
        SayIn(width - state - Px(12.0f), Face::Title, t.text_bright, job.name);
        At(width - state, left);
        Say(Face::Body, t.text_dim, job.state);
        Gap(12.0f);
        Bar(job.fraction, t.running, 6.0f, width);
        const float column = std::floor((width - Px(20.0f)) * 0.5f);
        for (size_t i = 0; i < job.facts.size(); ++i) {
            if (i % 2 == 0) Gap(i == 0 ? 12.0f : 10.0f);
            else At(column + Px(20.0f), left);
            ImGui::BeginGroup();
            SayIn(column, Face::Small, t.text_dim, job.facts[i].first);
            SayIn(column, Face::Body, t.text, job.facts[i].second);
            ImGui::EndGroup();
        }
    }
    ImGui::EndGroup();
    if (curve) {
        if (beside) ImGui::SameLine(0.0f, gap);
        else Gap(18.0f);
        ImGui::BeginGroup();
        const float left = ImGui::GetCursorScreenPos().x, right = Room(), loss = WidthOf(Face::Body, job.loss);
        SayIn(right - loss, Face::Small, t.text_dim, "Training loss");
        At(right - loss, left);
        Say(Face::Body, t.text, job.loss);
        Gap(6.0f);
        if (!job.curve.empty()) Curve(job.curve, Px(110.0f));
        ImGui::EndGroup();
    }
}

bool EndedJobRows(int count, const std::function<core::EndedJob(int)>& job_of, bool lead_somewhere) {
    const auto& t = ui::CurrentTokens();
    bool pressed = false;
    // The device has no place in a narrow window; the row says it when the mouse is on it
    const float room = Room(), gap = Px(12.0f), inset = Px(10.0f), high = Px(40.0f);
    const bool devices = room >= Px(660.0f);
    const float when = Px(116.0f), took = Px(84.0f);
    const float free = room - when - took - (devices ? 4.0f : 3.0f) * gap, parts = devices ? 5.2f : 3.7f;
    const float name = std::floor(free * 2.2f / parts), other = std::floor(free * 1.5f / parts);
    ImGuiListClipper clipper;
    clipper.Begin(count, high);
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const auto job = job_of(i);
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const float top = at.y + std::floor((high - LineOf(Face::Body)) * 0.5f);
            ImGui::PushID(i);
            ImGui::SetCursorScreenPos({at.x - inset, at.y});
            ImGui::SetNextItemAllowOverlap();
            if (lead_somewhere) {
                pressed |= ImGui::InvisibleButton("##row", {room + 2.0f * inset, high}, ImGuiButtonFlags_EnableNav);
            } else {
                ImGui::Dummy({room + 2.0f * inset, high});
            }
            if (ImGui::IsItemHovered()) {
                if (lead_somewhere) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::GetWindowDrawList()->AddRectFilled({at.x - inset, at.y}, {at.x + room + inset, at.y + high},
                                                          ImGui::GetColorU32(ui::Mix(CurrentSurfaces().card, t.text, 0.06f)),
                                                          t.rounding_button);
            }
            std::string more = !devices && !job.device.empty() ? "Ran on " + job.device : "";
            if (!lead_somewhere) more += (more.empty() ? "Its id: " : "\nIts id: ") + job.id;
            if (!more.empty()) ui::Tooltip(more.c_str());
            float x = at.x;
            const auto cell = [&](float width, const ImVec4& colour, const std::string& text) {
                ImGui::SetCursorScreenPos({x, top});
                SayIn(width, Face::Body, colour, text);
                x += width + gap;
            };
            cell(name, t.text, job.name);
            if (devices) cell(other, t.text_dim, job.device);
            cell(when, t.text_dim, job.when);
            cell(took, t.text_dim, job.took);
            cell(other, ToneColour(job.tone), job.result);
            ImGui::SetCursorScreenPos({at.x, at.y + high});
            ImGui::PopID();
        }
    }
    ImGui::Dummy({0.0f, 0.0f});
    return pressed;
}

}  // namespace cyxwiz::servernode::gui
