#include "gui/panels/hardware_panel.h"

#include "gui/look.h"
#include "gui/ui_tokens.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;

namespace {

using Facts = std::vector<std::pair<std::string, std::string>>;

template <typename... Values>
std::string Text(const char* format, Values... values) {
    char text[64];
    std::snprintf(text, sizeof(text), format, values...);
    return text;
}

std::string UsedOf(std::uint64_t used, std::uint64_t all) {
    constexpr double kGigabyte = 1024.0 * 1024.0 * 1024.0;
    if (used == 0) return Text("%.1f GB", static_cast<double>(all) / kGigabyte);  // the system does not say it
    return Text("%.1f of %.1f GB", static_cast<double>(used) / kGigabyte, static_cast<double>(all) / kGigabyte);
}

void Card(const std::string& name, const Facts& facts, int index) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    Gap(12.0f);
    BeginCard(("##hardware" + std::to_string(index)).c_str(), ImGui::GetContentRegionAvail().x);
    const float left = ImGui::GetCursorScreenPos().x, room = ImGui::GetContentRegionAvail().x;
    SayIn(room, Face::Title, t.text_bright, name);
    const float column = room / 4.0f;
    for (size_t i = 0; i < facts.size(); ++i) {
        if (i % 4 == 0) Gap(10.0f);
        else At(static_cast<float>(i % 4) * column, left);
        ImGui::BeginGroup();
        SayIn(column - Px(8.0f), Face::Small, t.text_dim, facts[i].first);
        SayIn(column - Px(8.0f), Face::Body, t.text, facts[i].second);
        ImGui::EndGroup();
    }
    EndCard();
}

}  // namespace

void RenderHardware(const core::NodeAnswers& answers) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto& metrics = answers.status.metrics();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Say(Face::Title, t.text_bright, "This machine");
    int index = 0;
    for (const auto& gpu : metrics.gpus()) {
        // What the system does not say is left out, not shown as nothing
        Facts facts;
        if (gpu.vram_total_bytes() > 0) facts.push_back({"Its memory", UsedOf(gpu.vram_used_bytes(), gpu.vram_total_bytes())});
        if (gpu.usage_known()) facts.push_back({"Busy", Text("%.0f%%", gpu.usage_3d() * 100.0)});
        if (gpu.temperature_celsius() > 0) facts.push_back({"Temperature", Text("%.0f \xC2\xB0""C", gpu.temperature_celsius())});
        if (gpu.power_watts() > 0) facts.push_back({"Power", Text("%.0f W", gpu.power_watts())});
        Card(gpu.name(), facts, index++);
    }
    if (answers.devices) {
        for (const auto& device : answers.devices->devices()) {
            if (device.choice().device_type() != pb::DEVICE_TYPE_CPU) continue;
            Card(device.choice().device_name(),
                 {{"Threads", std::to_string(device.choice().cores_total())}, {"Busy", Text("%.0f%%", metrics.cpu_usage() * 100.0)}},
                 index++);
        }
    }
    if (metrics.ram_total_bytes() > 0) {
        Card("Memory", {{"In use", UsedOf(metrics.ram_used_bytes(), metrics.ram_total_bytes())}}, index++);
    }
    ImGui::PopStyleVar();
}

}  // namespace cyxwiz::servernode::gui
