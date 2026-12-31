#include "data_loader_widgets.h"

#include "../core/data_types.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <climits>

namespace gui::data_loader_ui {

namespace view = cyxwiz::loader_view;

void Field(const char* label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "%s", label);
    ImGui::SameLine(190.0f);
}

ImVec4 TypeColour(size_t place) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    return place < cyxwiz::TypesOfData::Instance().All().size() ? cyxwiz::ui::SeriesColour(t, place) : t.warning;
}

void TypeDot(size_t place) {
    const float line = ImGui::GetTextLineHeight();
    const float radius = line * 0.22f;
    ImGui::AlignTextToFramePadding();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float middle = at.y + ImGui::GetStyle().FramePadding.y + line * 0.5f;
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(at.x + radius, middle), radius, cyxwiz::ui::ToU32(TypeColour(place)));
    ImGui::Dummy(ImVec2(radius * 2.0f, line));
    ImGui::SameLine(0.0f, line * 0.35f);
}

void TypeWord(const std::string& word, size_t place) {
    TypeDot(place);
    ImGui::TextUnformatted(word.c_str());
}

const char* WhyPinStays(const view::NodePins& node, size_t pins) {
    if (node.fixed) return view::kFixedPinsNote;
    return pins < 2 ? "A Data Loader gives at least one pin." : nullptr;
}

bool StopAfterEditor(view::Settings& settings, float width) {
    const char* choices[] = {"All epochs", "Steps", "Minutes"};
    int choice = static_cast<int>(view::StopAfterOf(settings));
    const float number = ImGui::CalcTextSize("0000000").x + ImGui::GetStyle().FramePadding.x * 2.0f;
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    bool changed = false;
    ImGui::SetNextItemWidth(width <= 0.0f ? 130.0f : choice == 0 ? width : (width - number - spacing));
    if (ImGui::Combo("##stop_after", &choice, choices, 3)) {
        view::ChooseStopAfter(settings, static_cast<view::StopAfter>(choice));
        changed = true;
    }
    const view::StopAfter after = view::StopAfterOf(settings);
    if (after == view::StopAfter::AllEpochs) return changed;
    const bool steps = after == view::StopAfter::Steps;
    const char* key = steps ? cyxwiz::loader_keys::kStopAfterSteps : cyxwiz::loader_keys::kStopAfterMinutes;
    int value = settings.Int(key);
    ImGui::SameLine();
    if (cyxwiz::ui::NumberField("##stop_after_value", &value, 1, steps ? INT_MAX : 525600, 0, number,
                                steps ? "Optimizer steps of the run" : "Minutes of training")) {
        settings.Set(key, value);
        changed = true;
    }
    return changed;
}

}  // namespace gui::data_loader_ui
