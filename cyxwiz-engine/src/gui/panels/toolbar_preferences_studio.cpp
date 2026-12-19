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

    // A Plot node's decision boundary (TOFIX134 slice S1).
    ImGui::Spacing();
    ImGui::Text("Plot node decision boundary");
    ImGui::Separator();
    ImGui::Spacing();
    number("Grid points a side", "##plot_boundary_grid", &studio.plot_boundary_grid, plot::kBoundaryGridMin,
           plot::kBoundaryGridMax, 50, "The model runs on every grid point: 200 a side is 40,000 points");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Shading");
    ImGui::SameLine(200.0f);
    static const char* const kShading[] = {"Class", "Probability"};
    int shading = studio.plot_boundary_probability ? 1 : 0;
    if (ui::SegmentedControl("##plot_boundary_shading", kShading, 2, &shading)) studio.plot_boundary_probability = shading == 1;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Rows on top");
    ImGui::SameLine(200.0f);
    static const char* const kRowsOnTop[] = {"Test rows", "Training sample"};
    int rows_on_top = studio.plot_boundary_test_rows ? 0 : 1;
    if (ui::SegmentedControl("##plot_boundary_rows", kRowsOnTop, 2, &rows_on_top)) studio.plot_boundary_test_rows = rows_on_top == 0;
    ImGui::NewLine();
    ImGui::SameLine(200.0f);
    ImGui::Checkbox("Only the wrong rows##plot_boundary_only_wrong", &studio.plot_boundary_only_wrong);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("View");
    ImGui::SameLine(200.0f);
    static const char* const kBoundaryView[] = {"Slice", "PCA map"};
    int boundary_view = studio.plot_boundary_pca_map ? 1 : 0;
    if (ui::SegmentedControl("##plot_boundary_view", kBoundaryView, 2, &boundary_view))
        studio.plot_boundary_pca_map = boundary_view == 1;
    if (ImGui::IsItemHovered()) ui::Tooltip("With three or more features (two features always draw the slice)");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Others held at");
    ImGui::SameLine(200.0f);
    static const char* const kHeldAt[] = {"Median", "A row"};
    int held_at = studio.plot_boundary_held_row ? 1 : 0;
    if (ui::SegmentedControl("##plot_boundary_held", kHeldAt, 2, &held_at)) studio.plot_boundary_held_row = held_at == 1;
    if (ImGui::IsItemHovered())
        ui::Tooltip("A slice of three or more features: the features not on X or Y at their training median, or at "
                    "the values of the first training row (each window can pick another row)");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What a Plot node's Decision boundary draws when opened. Each node's Plot window can change its own.");
    ImGui::PopTextWrapPos();

    // Data Studio > Explore > Time to event (TOFIX269 269.3).
    ImGui::Spacing();
    ImGui::Text("Explore time to event");
    ImGui::Separator();
    ImGui::Spacing();
    number("Number groups", "##time_to_event_quantile_groups", &studio.time_to_event_quantile_groups, 2, 10, 1,
           "A number column with more than 12 values, compared by group, is cut into this many groups of about equal rows");
    ImGui::NewLine();
    ImGui::SameLine(200.0f);
    ImGui::Checkbox("Tick censored rows##time_to_event_censor_ticks", &studio.time_to_event_censor_ticks);
    if (ImGui::IsItemHovered())
        ui::Tooltip("A short upright tick on the Kaplan-Meier curves at each time with rows whose follow-up ended without the event");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What Data Studio's Explore > Time to event starts with. The view can change them for the session.");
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
