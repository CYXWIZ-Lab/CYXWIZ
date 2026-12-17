// Preferences > Studio (TOFIX129 B9-10): how the canvas starts. The menus
// change these for the session; here is what every start uses.

#include "toolbar.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"

#include "../../core/engine_config.h"

#include <imgui.h>

namespace cyxwiz {

void ToolbarPanel::RenderStudioPreferences() {
    auto& config = core::EngineConfig::Instance();
    const core::StudioConfig saved = config.GetStudio();
    core::StudioConfig studio = saved;

    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("How the Studio starts. The menus change these for the session; here is what every start "
                        "uses.");
    ImGui::PopTextWrapPos();

    ImGui::Spacing();
    ImGui::Text("Saving");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Checkbox("Auto Save on when the Engine starts", &studio.auto_save_at_start);
    ImGui::TextDisabled("File > Auto Save saves open scripts and the graph every minute.");

    ImGui::Spacing();
    ImGui::Text("Canvas");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Checkbox("Show the canvas minimap", &studio.minimap);
    ImGui::TextDisabled("View > Minimaps > Studio Minimap (M) shows or hides it for the session.");
    ImGui::Checkbox("Animate the canvas while training", &studio.animate_training);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("Lights run along the training path: the data forward, the gradients back. Off: the path's "
                        "links take the running colour and hold still.");
    ImGui::PopTextWrapPos();
    ImGui::Checkbox("Show values on the wires", &studio.wire_values);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("While a graph trains: the batch shapes, the loss and the accuracy or mean return on the "
                        "canvas.");
    ImGui::PopTextWrapPos();

    ImGui::Spacing();
    ImGui::Text("Canvas node detail");
    ImGui::Separator();
    ImGui::TextDisabled("Choose when nodes show more information as you zoom in. "
                        "Zooming out reverses the same steps.");
    using studio_canvas::Thresholds;
    auto detail = pending_node_detail_.value_or(saved.node_detail);
    const auto percentage = [](const char* label, int& value, int low, int high, const char* hint) {
        const float width = 5.f * ImGui::GetFontSize();
        const float space = ImGui::GetContentRegionAvail().x;
        const bool fits = space >= ImGui::CalcTextSize(label).x + width + ImGui::GetStyle().ItemSpacing.x;
        if (fits) ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(label);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) ImGui::SetTooltip("%s", hint);
        if (fits) ImGui::SameLine(ImGui::GetCursorPosX() + space - width);
        ui::NumberField(label, &value, low, high, 0, (std::min)(space, width), hint);
    };
    percentage("Show previews at (%)", detail.preview, Thresholds::kMinPreview, Thresholds::kMaxPreview,
               "Below this zoom, nodes use compact icons and a single actions menu.");
    percentage("Show full details at (%)", detail.full, Thresholds::kMinPreview + Thresholds::kGap,
               Thresholds::kMaxFull, "Show extra labels and values when space permits. Keep at least 10 points between levels.");
    if (ui::LinkButton("Restore node detail defaults")) detail = {};
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
        ImGui::SetTooltip("Restore previews at %d%% and full details at %d%%.", Thresholds{}.preview, Thresholds{}.full);

    if (detail.Valid()) {
        studio.node_detail = detail;
        pending_node_detail_.reset();
    } else {
        pending_node_detail_ = detail;
        ImGui::TextWrapped("Full details must start at least %d percentage points after previews. "
                           "Your previous settings remain active.", Thresholds::kGap);
    }
    ImGui::TextDisabled("Icons below %d%%    Previews from %d%%    Full details from %d%%",
                        studio.node_detail.preview, studio.node_detail.preview, studio.node_detail.full);
    ImGui::TextDisabled("Tightly spaced nodes may keep compact controls to avoid overlap.");

    ImGui::Spacing();
    ImGui::Text("Before Train");
    ImGui::Separator();
    ImGui::Spacing();
    bool require = config.RequireDebugBeforeTrain();
    if (ImGui::Checkbox("Require a passing Local Debug run before Train", &require)) {
        config.SetRequireDebugBeforeTrain(require);
        config.Save();
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("Off: Train warns when the graph has no passing Local Debug (F6) run, or changed since. On: "
                        "Train refuses to start until it has one.");
    ImGui::PopTextWrapPos();

    if (!(studio == saved)) {
        config.SetStudio(studio);
        config.Save();
    }
}

}  // namespace cyxwiz
