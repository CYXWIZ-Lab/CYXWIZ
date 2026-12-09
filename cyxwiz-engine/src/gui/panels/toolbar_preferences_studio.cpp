// Preferences > Studio (TOFIX129 B9-10): how the canvas starts. The menus
// change these for the session; here is what every start uses.

#include "toolbar.h"

#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include "../../core/engine_config.h"
#include "../../core/plot/plot_model.h"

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

    // A Plot node on images (TOFIX137): what a new Plot window shows; each
    // node's window can change its own.
    ImGui::Spacing();
    ImGui::Text("Plot node pictures");
    ImGui::Separator();
    ImGui::Spacing();
    const auto number = [](const char* label, const char* id, int* value, int min, int max, int step, const char* hint) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(label);
        ImGui::SameLine(200.0f);
        ui::NumberField(id, value, min, max, step, 60.0f, hint);
    };
    number("Before and after: images", "##plot_image_samples", &studio.plot_image_samples, plot::kImageSamplesMin,
           plot::kImageSamplesMax, 1, "Samples a Plot node on an image step shows");
    number("Before and after: size (px)", "##plot_image_size", &studio.plot_image_size, plot::kImageSizeMin,
           plot::kImageSizeMax, 16, "A picture's longest side");
    number("Gallery: images a page", "##plot_gallery_per_page", &studio.plot_gallery_per_page, plot::kImagePerPageMin,
           plot::kImagePerPageMax, 4, "Images a Plot node on an image folder shows a page");
    number("Gallery: size (px)", "##plot_gallery_tile", &studio.plot_gallery_tile, plot::kImageTileMin,
           plot::kImageTileMax, 8, "A gallery picture's side");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Which images");
    ImGui::SameLine(200.0f);
    static const char* const kOrder[] = {"In file order", "Random"};
    int order = studio.plot_image_random ? 1 : 0;
    if (ui::SegmentedControl("##plot_image_order", kOrder, 2, &order)) studio.plot_image_random = order == 1;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What a Plot node on images shows when opened. Each node's Plot window can change its own.");
    ImGui::PopTextWrapPos();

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
