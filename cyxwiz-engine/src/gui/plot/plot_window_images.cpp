// The Plot window on images (TOFIX137, the mockup approved 2026-12-09): the
// plot-type list's Images group (Before and after or Gallery, then the
// pixel-columns kind) and the table kinds, disabled while pictures show.
#include "plot_window.h"

#include "plot_images_view.h"

#include "../ui_tokens.h"

#include <imgui.h>

namespace cyxwiz::plot {

void PlotWindow::SetImageSource(const std::optional<ImageSource>& source) {
    has_images_ = source.has_value();
    if (source) images_->SetSource(*source);
}

void PlotWindow::DrawImageKinds() {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool gallery = images_->Source().gallery;
    ImGui::Spacing();
    ImGui::TextColored(t.text_dim, "%s", GroupLabel(Group::Images));
    // The node's own pictures: one of the two, by what the node is.
    const auto entry = [&](const char* label, bool applies, const char* why_not) {
        ImGui::BeginDisabled(!applies);
        const bool clicked = ImGui::Selectable(label, applies && ShowsImages());
        ImGui::EndDisabled();
        if (!applies && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", why_not);
        if (clicked && applies && spec_.image_file_list) {
            spec_.image_file_list = false;
            if (on_spec_changed) on_spec_changed(spec_);
        }
    };
    entry("Before and after", !gallery, "For an image step: connect the Plot to a step below the Data Input.");
    entry("Gallery", gallery, "For the image-folder Data Input itself: connect the Plot to it.");
    for (const auto& k : Kinds()) {
        if (k.group != Group::Images) continue;
        const bool selected = spec_.kind == k.kind && !ShowsImages();
        const bool enabled = !ShowsImages();
        ImGui::BeginDisabled(!enabled);
        const bool clicked = ImGui::Selectable(k.label, selected);
        ImGui::EndDisabled();
        if (!enabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Needs a table: this node gives images. Use File list for the table.");
        if (clicked && !selected) ChooseKind(k);
    }
}

}  // namespace cyxwiz::plot
