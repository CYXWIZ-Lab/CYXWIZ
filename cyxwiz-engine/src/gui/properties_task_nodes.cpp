#include "properties_task_nodes.h"

#include "icons.h"
#include "node_editor.h"
#include "node_editor_task_nodes.h"
#include "properties_rows.h"
#include "python_bundle_ui.h"
#include "rl_task_view.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/file_dialogs.h"
#include "../core/rl/engine_terms.h"
#include "../core/rl_graph_task.h"
#include "../core/rl_task_presentation.h"
#include "../plugin/registries/plugin_panel_registry.h"
#include "../plugin/registries/plugin_task_registry.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <map>
#include <string>
#include <vector>

namespace gui::properties_task_nodes {

namespace {

namespace rows = properties_rows;
namespace model = cyxwiz::rl_task;
using cyxwiz::plugin::PluginTaskParameterKind;
using cyxwiz::rl::TaskSetting;
using cyxwiz::rl::TaskTerm;
using cyxwiz::rl::TaskValue;

constexpr float kGap = 6.0f;
constexpr const char* kTimes = "\xC3\x97";  // the multiplication sign
constexpr int kObservationGroup = static_cast<int>(cyxwiz::plugin::PluginTaskGroup::Observations);
constexpr int kRewardGroup = static_cast<int>(cyxwiz::plugin::PluginTaskGroup::Rewards);
constexpr int kEndGroup = static_cast<int>(cyxwiz::plugin::PluginTaskGroup::Ends);

std::string Param(const MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    if (text.empty()) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

// The next item on the same line when `width` still fits there, else on the
// next line: nothing is cut off in a narrow panel
void Beside(float width) {
    ImGui::SameLine(0.0f, kGap);
    if (ImGui::GetContentRegionAvail().x < width) ImGui::NewLine();
}

// A wrapped line in the editor column, in `colour` (rows::Note is the muted one)
void ColouredNote(const std::string& text, const ImVec4& colour) {
    if (text.empty()) return;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(1);
    Wrapped(colour, text);
}

// A line across the whole row of the settings table, wrapped at the panel, with a status dot
// before it when `dot` is given: the editor column alone breaks a sentence every few words
void WideLine(const std::string& text, const ImVec4& colour, const ImVec4* dot = nullptr) {
    if (text.empty()) return;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(1);
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    ImGui::TableSetColumnIndex(0);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float indent = dot ? 16.0f : 0.0f;
    const float wrap = std::max(60.0f, right - at.x - indent);
    const ImVec2 size = ImGui::CalcTextSize(text.c_str(), nullptr, false, wrap);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const properties_rows::RowClip clip = properties_rows::WideRowClip();
    dl->PushClipRect(clip.min, clip.max);
    if (dot)
        dl->AddCircleFilled(ImVec2(at.x + 5.0f, at.y + ImGui::GetTextLineHeight() * 0.5f), 3.5f, cyxwiz::ui::ToU32(*dot));
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(at.x + indent, at.y), cyxwiz::ui::ToU32(colour), text.c_str(),
                nullptr, wrap);
    dl->PopClipRect();
    ImGui::Dummy(ImVec2(1.0f, size.y));
}

// A dot in the status colour and the line beside it
void StatusLine(bool fits, const std::string& text) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float line = ImGui::GetTextLineHeight();
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(at.x + 5.0f, at.y + line * 0.5f), 3.5f,
                                                cyxwiz::ui::ToU32(fits ? t.success : t.caution));
    ImGui::SetCursorScreenPos(ImVec2(at.x + 16.0f, at.y));
    Wrapped(fits ? t.text : t.caution, text);
}

// "A step gives 0 to 2": a term's own line, on a surface one step off the panel
void DetailLine(const std::string& text) {
    if (text.empty()) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    const float pad = 8.0f;
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = ImGui::CalcTextSize(text.c_str(), nullptr, false, std::max(40.0f, width - 2.0f * pad)).y + 2.0f * pad;
    ImGui::GetWindowDrawList()->AddRectFilled(at, ImVec2(at.x + width, at.y + height), cyxwiz::ui::ToU32(t.bg_raised), 4.0f);
    ImGui::SetCursorScreenPos(ImVec2(at.x + pad, at.y + pad));
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + std::max(40.0f, width - 2.0f * pad));
    ImGui::TextColored(t.text, "%s", text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::SetCursorScreenPos(ImVec2(at.x, at.y + height + 4.0f));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
}

std::string SettingLabel(const TaskSetting& setting) { return setting.label.empty() ? setting.key : setting.label; }

// The number field every task number uses: typed, ten significant digits shown
bool TypedNumber(const char* id, double* value, float width, const TaskSetting* bounds = nullptr) {
    cyxwiz::ui::NumberFieldOptions options;
    options.format = "%.10g";
    options.width = width;
    if (bounds && bounds->has_min) options.min = bounds->min;
    if (bounds && bounds->has_max) options.max = bounds->max;
    return cyxwiz::ui::NumberField(id, value, options);
}

// A number, or a task setting times a factor. A value that may be left out
// also offers the term's default. True when `value` changed.
bool NumberOrSetting(TaskValue& value, bool required, const std::string& default_text, const std::string& unit,
                     const std::vector<TaskSetting>& settings) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const bool is_setting = value.kind == TaskValue::Kind::Setting;
    const bool is_number = value.kind == TaskValue::Kind::Number;
    const char* shown = is_setting ? "Setting" : is_number ? "Number" : required ? "Not set" : "Default";
    bool changed = false;
    ImGui::SetNextItemWidth(92.0f);
    if (ImGui::BeginCombo("##form", shown)) {
        if (!required && ImGui::Selectable("Default", !is_setting && !is_number) && (is_setting || is_number)) {
            value = TaskValue{};
            changed = true;
        }
        if (ImGui::Selectable("Number", is_number) && !is_number) {
            double now = 0.0;
            if (!cyxwiz::rl::ResolveTaskNumber(value, settings, now) && !model::ReadNumber(default_text, now)) now = 0.0;
            value = TaskValue::Number(now);
            changed = true;
        }
        if (ImGui::Selectable("Setting", is_setting, settings.empty() ? ImGuiSelectableFlags_Disabled : 0) && !is_setting) {
            value = TaskValue::Setting(settings.front().key, 1.0);
            changed = true;
        }
        if (settings.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("The task has no settings yet: add one in the Environment node's task settings.");
        ImGui::EndCombo();
    }
    if (changed) return true;  // drawn in its new form on the next frame
    if (is_number) {
        Beside(96.0f);
        double number = value.number;
        if (TypedNumber("##number", &number, 96.0f)) {
            value = TaskValue::Number(number);
            changed = true;
        }
        if (!unit.empty()) {
            ImGui::SameLine(0.0f, kGap);
            ImGui::TextColored(t.text_dim, "%s", unit.c_str());
        }
    } else if (is_setting) {
        const TaskSetting* picked = nullptr;
        for (const auto& setting : settings)
            if (setting.key == value.text) picked = &setting;
        Beside(120.0f);
        ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x, 120.0f, 200.0f));
        if (ImGui::BeginCombo("##setting", picked ? SettingLabel(*picked).c_str() : value.text.c_str())) {
            for (const auto& setting : settings) {
                ImGui::PushID(setting.key.c_str());  // two settings may share a label
                if (ImGui::Selectable(SettingLabel(setting).c_str(), setting.key == value.text) && setting.key != value.text) {
                    value = TaskValue::Setting(setting.key, value.number);
                    changed = true;
                }
                if (!setting.description.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
                    ImGui::SetTooltip("%s", setting.description.c_str());
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        Beside(90.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(kTimes);
        ImGui::SameLine(0.0f, kGap);
        double factor = value.number;
        if (TypedNumber("##factor", &factor, 64.0f)) {
            value = TaskValue::Setting(value.text, factor);
            changed = true;
        }
    } else {
        ImGui::SameLine(0.0f, kGap);
        ImGui::AlignTextToFramePadding();
        if (required) ImGui::TextColored(t.caution, "needs a value");
        else ImGui::TextColored(t.text_dim, "%s", default_text.empty() ? "not used" : (default_text + (unit.empty() ? "" : " " + unit)).c_str());
    }
    return changed;
}

// "0.5, 0, 0.25" as numbers; false when a piece is not a number
bool ReadNumbers(const std::string& text, std::vector<double>& numbers) {
    numbers.clear();
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find_first_of(",;", start);
        if (end == std::string::npos) end = text.size();
        const std::string piece = text.substr(start, end - start);
        if (piece.find_first_not_of(" \t") != std::string::npos) {
            double number = 0.0;
            if (!model::ReadNumber(piece, number)) return false;
            numbers.push_back(number);
        }
        start = end + 1;
    }
    return true;
}

std::string NumbersText(const std::vector<double>& numbers) {
    std::string text;
    for (const double number : numbers) text += (text.empty() ? "" : ", ") + model::NumberText(number);
    return text;
}

// One parameter's editor, by its kind. True when `value` changed (None: the
// term uses its default again).
bool FieldEditor(const model::FieldRow& row, TaskValue& value, const std::vector<TaskSetting>& settings) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    bool changed = false;
    switch (row.kind) {
        case PluginTaskParameterKind::Number:
            return NumberOrSetting(value, row.required, row.default_text, row.unit, settings);
        case PluginTaskParameterKind::Numbers: {
            if (row.count > 0) {
                // A place, a size: `count` typed numbers side by side
                std::vector<double> numbers = value.kind == TaskValue::Kind::Numbers ? value.numbers : std::vector<double>{};
                const bool given = !numbers.empty();
                if (!given && !ReadNumbers(row.default_text, numbers)) numbers.clear();
                numbers.resize(static_cast<size_t>(row.count), 0.0);
                for (int i = 0; i < row.count; ++i) {
                    if (i > 0) Beside(64.0f);
                    ImGui::PushID(i);
                    if (TypedNumber("##n", &numbers[static_cast<size_t>(i)], 64.0f)) changed = true;
                    ImGui::PopID();
                }
                if (changed) value = TaskValue::Numbers(numbers);
                if (!row.unit.empty()) {
                    ImGui::SameLine(0.0f, kGap);
                    ImGui::TextColored(t.text_dim, "%s", row.unit.c_str());
                }
                if (!given && !row.required) {
                    ImGui::SameLine(0.0f, kGap);
                    ImGui::TextColored(t.text_dim, "(default)");
                }
            } else {
                // What was typed last and is no list of numbers, by the field it was typed in: said
                // under the field until it is typed in again, not dropped without a word
                static ImGuiID refused_field = 0;
                static std::string refused_text;
                static std::chrono::steady_clock::time_point refused_at;
                const ImGuiID field = ImGui::GetID("##numbers");
                std::string text = value.kind == TaskValue::Kind::Numbers ? NumbersText(value.numbers) : std::string();
                if (cyxwiz::ui::TextField("##numbers", &text, 0.0f, "Numbers with commas between them")) {
                    std::vector<double> numbers;
                    if (ReadNumbers(text, numbers)) {
                        value = numbers.empty() ? TaskValue{} : TaskValue::Numbers(numbers);
                        changed = true;
                        if (refused_field == field) refused_field = 0;
                    } else {
                        refused_field = field;
                        refused_text = text;
                        refused_at = std::chrono::steady_clock::now();
                    }
                }
                // For a while: the field's id is its place (node, term, key), which another term can take
                if (refused_field == field && std::chrono::steady_clock::now() - refused_at > std::chrono::seconds(12))
                    refused_field = 0;
                if (refused_field == field)
                    Wrapped(t.caution, "\"" + refused_text + "\" is not numbers with commas between them: the value is as it was.");
            }
            return changed;
        }
        case PluginTaskParameterKind::Choice: {
            const std::string current = value.kind == TaskValue::Kind::Text ? value.text : row.default_text;
            if (row.options.size() <= 4) {
                std::vector<const char*> labels;
                int selected = -1;
                for (size_t i = 0; i < row.options.size(); ++i) {
                    labels.push_back(row.options[i].label.c_str());
                    if (row.options[i].value == current) selected = static_cast<int>(i);
                }
                if (!labels.empty() &&
                    cyxwiz::ui::SegmentedControl("##choice", labels.data(), static_cast<int>(labels.size()), &selected) &&
                    selected >= 0) {
                    value = TaskValue::Text(row.options[static_cast<size_t>(selected)].value);
                    changed = true;
                }
            } else {
                std::string shown = current;
                for (const auto& option : row.options)
                    if (option.value == current) shown = option.label;
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::BeginCombo("##choice", shown.c_str())) {
                    for (const auto& option : row.options) {
                        if (ImGui::Selectable(option.label.c_str(), option.value == current) && option.value != current) {
                            value = TaskValue::Text(option.value);
                            changed = true;
                        }
                    }
                    ImGui::EndCombo();
                }
            }
            return changed;
        }
        case PluginTaskParameterKind::Flag: {
            bool on = value.kind == TaskValue::Kind::Flag ? value.flag : (row.default_text == "true" || row.default_text == "1");
            if (ImGui::Checkbox("##flag", &on)) {
                value = TaskValue::Flag(on);
                changed = true;
            }
            return changed;
        }
        case PluginTaskParameterKind::Part: {
            const bool given = value.kind == TaskValue::Kind::Text && !value.text.empty();
            const bool offered = given && std::find(row.parts.begin(), row.parts.end(), value.text) != row.parts.end();
            const std::string shown = given ? value.text : row.required ? std::string("Pick one") : row.default_text.empty() ? std::string("None") : row.default_text;
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (given && !offered && !row.parts.empty()) ImGui::PushStyleColor(ImGuiCol_Text, t.caution);
            const bool open = ImGui::BeginCombo("##part", shown.c_str());
            if (given && !offered && !row.parts.empty()) ImGui::PopStyleColor();
            if (open) {
                for (const auto& name : row.parts) {
                    if (ImGui::Selectable(name.c_str(), given && name == value.text) && !(given && name == value.text)) {
                        value = TaskValue::Text(name);
                        changed = true;
                    }
                }
                if (row.parts.empty()) ImGui::TextColored(t.text_dim, "Nothing to pick from");
                ImGui::EndCombo();
            }
            return changed;
        }
        case PluginTaskParameterKind::Parts: {
            // Chips that wrap at the cell's edge, in the model's order; a name the model lacks stays
            // listed (in the fault colour) until it is clicked away
            std::vector<std::string> chosen = value.kind == TaskValue::Kind::Texts ? value.texts : std::vector<std::string>{};
            std::vector<std::string> names = row.parts;
            for (const auto& name : chosen)
                if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            for (size_t i = 0; i < names.size(); ++i) {
                const std::string& name = names[i];
                if (i > 0) {
                    ImGui::SameLine();
                    if (ImGui::GetCursorScreenPos().x + cyxwiz::ui::FilterChipWidth(name.c_str(), "") > right) ImGui::NewLine();
                }
                const bool on = std::find(chosen.begin(), chosen.end(), name) != chosen.end();
                const bool known = std::find(row.parts.begin(), row.parts.end(), name) != row.parts.end();
                ImGui::PushID(static_cast<int>(i));
                const bool clicked = cyxwiz::ui::FilterChip("##chip", name.c_str(), "", on, known ? nullptr : &t.caution);
                ImGui::PopID();
                if (!clicked) continue;
                std::vector<std::string> next;
                for (const auto& other : names) {
                    const bool was = std::find(chosen.begin(), chosen.end(), other) != chosen.end();
                    if (other == name ? !was : was) next.push_back(other);
                }
                value = next.empty() ? TaskValue{} : TaskValue::Texts(next);
                changed = true;
                break;
            }
            if (names.empty()) ImGui::TextColored(t.text_dim, "Nothing to pick from");
            return changed;
        }
        case PluginTaskParameterKind::Text: {
            std::string text = value.kind == TaskValue::Kind::Text ? value.text : std::string();
            if (cyxwiz::ui::TextField("##text", &text)) {
                value = text.empty() ? TaskValue{} : TaskValue::Text(text);
                changed = true;
            }
            return changed;
        }
    }
    return changed;
}

// The quantity a Python term reads: the environment's own list, by group, with a search. A quantity
// with another number of values than the term needs is listed but cannot be picked.
bool QuantityEditor(const model::FieldRow& row, TaskValue& value,
                    const std::vector<cyxwiz::plugin::PluginEnvironmentQuantity>& quantities) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    static char search[128] = "";  // of the one list that is open
    const std::string current = value.kind == TaskValue::Kind::Text ? value.text : std::string();
    const std::string shown = !current.empty() ? current : row.default_text.empty() ? std::string("Pick one") : row.default_text;
    const bool lost = !current.empty() && !row.parts.empty() &&
                      std::find(row.parts.begin(), row.parts.end(), current) == row.parts.end();
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::SetNextWindowSizeConstraints(ImVec2(360.0f, 0.0f), ImVec2(560.0f, 420.0f));
    if (lost) ImGui::PushStyleColor(ImGuiCol_Text, t.caution);
    const bool open = ImGui::BeginCombo("##quantity", shown.c_str(), ImGuiComboFlags_HeightLargest);
    if (lost) ImGui::PopStyleColor();
    if (!open) {
        // The name is often longer than the panel is wide
        if (!current.empty()) cyxwiz::ui::Tooltip(current.c_str());
        return false;
    }
    bool changed = false;
    if (ImGui::IsWindowAppearing()) {
        search[0] = 0;
        ImGui::SetKeyboardFocusHere();
    }
    cyxwiz::ui::SearchField("##search", search, sizeof(search), "Search the quantities");
    const auto choices = model::QuantityChoices(quantities, row.count, search);
    if (ImGui::BeginChild("##quantities", ImVec2(0.0f, 300.0f))) {
        const std::string* group = nullptr;
        for (const auto& choice : choices) {
            if (!group || *group != choice.group) {
                if (group) ImGui::Spacing();
                ImGui::TextColored(t.text_dim, "%s", choice.group.c_str());
                group = &choice.group;
            }
            ImGui::PushID(choice.name.c_str());
            // The row's own rectangle reaches past what the list shows
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            if (ImGui::Selectable("##pick", choice.name == current, choice.fits ? 0 : ImGuiSelectableFlags_Disabled) &&
                choice.name != current) {
                value = TaskValue::Text(choice.name);
                changed = true;
                ImGui::CloseCurrentPopup();
            }
            if (!choice.hover.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%s", choice.hover.c_str());
            const ImVec2 from = ImGui::GetItemRectMin();
            const ImVec2 to = ImGui::GetItemRectMax();
            const float facts = ImGui::CalcTextSize(choice.facts.c_str()).x;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(from, ImVec2(right - facts - kGap, to.y), true);
            dl->AddText(ImVec2(from.x + 12.0f, from.y), cyxwiz::ui::ToU32(choice.fits ? t.text : t.text_faint),
                        choice.name.c_str());
            dl->PopClipRect();
            dl->AddText(ImVec2(right - facts, from.y), cyxwiz::ui::ToU32(t.text_dim), choice.facts.c_str());
            ImGui::PopID();
        }
        if (choices.empty())
            ImGui::TextColored(t.text_dim, "%s", quantities.empty() ? "Nothing to pick from yet" : "No quantity matches");
    }
    ImGui::EndChild();
    ImGui::EndCombo();
    return changed;
}

// The kinds a term can have, the plugin's first, then the Python bundles' with the bundle each is
// from, and a way to make one. The kind that was clicked, or null.
const cyxwiz::plugin::PluginTaskTermKind* KindList(
    const std::vector<const cyxwiz::plugin::PluginTaskTermKind*>& kinds, const std::string& current, int group,
    NodeEditor& editor) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const cyxwiz::plugin::PluginTaskTermKind* picked = nullptr;
    const auto own = [](const auto* kind) { return cyxwiz::rl::IsEngineTermKind(kind->kind); };
    const bool bundles = std::any_of(kinds.begin(), kinds.end(), own);
    for (const bool python : {false, true}) {
        if (python && !bundles) break;
        if (bundles) {
            if (python) ImGui::Spacing();
            ImGui::TextColored(t.text_dim, python ? "From Python bundles" : "From the environment's plugin");
        }
        for (const auto* kind : kinds) {
            if (own(kind) != python) continue;
            ImGui::PushID(kind->kind.c_str());  // two kinds may share a label
            if (ImGui::Selectable(kind->label.c_str(), kind->kind == current) && kind->kind != current) picked = kind;
            if (!kind->description.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
                ImGui::TextUnformatted(kind->description.c_str());
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            ImGui::PopID();
        }
    }
    if ((group == kObservationGroup || group == kRewardGroup || group == kEndGroup) && editor.CanMakePythonTerm()) {
        ImGui::Spacing();
        if (cyxwiz::ui::LinkButton("Make a Python term...")) {
            editor.MakePythonTerm(group);
            ImGui::CloseCurrentPopup();
        }
    }
    return picked;
}

// Whether a Python term's code may run here, and the buttons for it
void RenderTermCode(const model::TermCode& code) {
    if (!code.shown) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    std::string line = code.line;
    if (code.ok) {
        const auto state = cyxwiz::python_ui::StateOf(code.provider);
        if (!state.approved_on.empty()) line = "Its code is approved on this PC (" + state.approved_on + ").";
        StatusLine(true, line);
    } else {
        cyxwiz::ui::NoticeLine(line, t.caution);
    }
    if (code.can_approve) {
        if (cyxwiz::ui::PrimaryButton("Approve code...", true, nullptr, cyxwiz::ui::ButtonSize::Small))
            cyxwiz::python_ui::RequestApproval(code.provider);
        ImGui::SameLine(0.0f, kGap);
    }
    if (code.can_view && cyxwiz::ui::LinkButton("View code"))
        if (const auto* bundle = cyxwiz::python_ui::FindBundle(code.provider)) cyxwiz::python_ui::OpenCode(*bundle);
}

// Whether the row's value can go back to the term's default with the reset
// arrow (a Number has "Default" in its own list)
bool Resettable(const model::FieldRow& row) {
    return !row.required && row.kind != PluginTaskParameterKind::Number && row.value.kind != TaskValue::Kind::None;
}

// The picked term: its name, its kind and the kind's parameters. True when
// `terms` changed; `kind_changed`: its kind was (the old kind's values are gone).
bool RenderTerm(const cyxwiz::plugin::PluginTaskDescription& description, const cyxwiz::plugin::PluginTaskCheck* check,
                const cyxwiz::rl::TaskDocument& document, int group, int index, std::vector<TaskTerm>& terms,
                const std::string& engine_problem,
                const std::vector<cyxwiz::plugin::PluginEnvironmentQuantity>& quantities, NodeEditor& editor,
                bool& kind_changed) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const model::TermEditor shown = model::BuildTermEditor(description, check, document, group, index);
    if (!shown.found) return false;
    TaskTerm& term = terms[static_cast<size_t>(index)];
    bool edited = false;
    ImGui::Spacing();
    ImGui::TextColored(t.text_dim, "%s", shown.heading.c_str());
    ImGui::PushID(index);
    {
        rows::Rows table("##term");
        if (table.ok) {
            rows::Label("Name", true, "The term's own name: unique in its group, and what the dashboard calls it");
            std::string name = shown.name;
            if (cyxwiz::ui::TextField("##name", &name) && model::Rename(terms, index, name)) edited = true;

            rows::Label("Kind", true);
            const std::string kind_shown = shown.kind_known ? shown.kind_label : shown.kind_label + " (not offered)";
            if (!shown.kind_known) ImGui::PushStyleColor(ImGuiCol_Text, t.caution);
            const bool open = ImGui::BeginCombo("##kind", kind_shown.c_str());
            if (!shown.kind_known) ImGui::PopStyleColor();
            if (open) {
                if (const auto* kind = KindList(model::KindsOf(description, group), term.kind, group, editor)) {
                    model::SetKind(term, *kind, terms);
                    edited = kind_changed = true;
                }
                ImGui::EndCombo();
            }
            rows::Note(shown.kind_description.c_str());

            for (const model::FieldRow& row : shown.fields) {
                ImGui::PushID(row.key.c_str());
                TaskValue value = row.value;
                bool reset_drawn = false;
                bool reset = false;
                if (Resettable(row)) {
                    reset = rows::LabelWithReset(row.label.c_str(), row.required, row.description.c_str(),
                                                 "Use the term's default", &reset_drawn);
                } else {
                    rows::Label(row.label.c_str(), row.required, row.description.c_str());
                }
                bool changed = row.quantity ? QuantityEditor(row, value, quantities)
                                            : FieldEditor(row, value, document.settings);
                if (Resettable(row) && !reset_drawn) {
                    ImGui::SameLine(0.0f, kGap);
                    reset = cyxwiz::ui::LinkButton(ICON_FA_ROTATE_LEFT "##reset");
                    cyxwiz::ui::Tooltip("Use the term's default");
                }
                if (reset) {
                    value = TaskValue{};
                    changed = true;
                }
                if (changed && model::SetValue(term, row.key, value)) edited = true;
                if (row.at_fault && !shown.problem.empty()) ColouredNote(shown.problem, t.caution);
                rows::Note(model::FieldNote(row).c_str());
                ImGui::PopID();
            }
            for (const std::string& key : shown.leftover) {
                ImGui::PushID(key.c_str());
                rows::Label(key.c_str());
                if (cyxwiz::ui::LinkButton("Remove") && model::SetValue(term, key, TaskValue{})) edited = true;
                cyxwiz::ui::Tooltip("Takes this setting off the term");
                ColouredNote("The term's code has no setting of this name now.", t.caution);
                ImGui::PopID();
            }
        }
    }
    ImGui::PopID();
    // A fault that is the whole term's (or its name's or kind's), then what a step of it gives
    const bool on_a_field = std::any_of(shown.fields.begin(), shown.fields.end(), [](const model::FieldRow& r) { return r.at_fault; });
    if (!shown.problem.empty() && !on_a_field) cyxwiz::ui::NoticeLine(shown.problem, t.caution);
    // Code that may not run has its own notice, which says what to do about it
    const model::TermCode code = model::BuildTermCode(term.kind, cyxwiz::rl::EngineTermRegistry::Instance().Kinds());
    const bool code_notice = code.shown && !code.ok;
    if (!engine_problem.empty() && !code_notice) cyxwiz::ui::NoticeLine(engine_problem, t.caution);
    DetailLine(shown.detail);
    RenderTermCode(code);
    return edited;
}

// The plugin's models, asked again every 2 s (and when another plugin is
// asked), not every frame
const std::vector<cyxwiz::plugin::PluginTaskModel>& ListedModels(const std::string& plugin_id) {
    static std::string listed_for;
    static std::chrono::steady_clock::time_point listed_at;
    static std::vector<cyxwiz::plugin::PluginTaskModel> models;
    const auto now = std::chrono::steady_clock::now();
    if (listed_for != plugin_id || now - listed_at >= std::chrono::seconds(2)) {
        models = cyxwiz::plugin::PluginTaskRegistry::Instance().Models(plugin_id);
        listed_for = plugin_id;
        listed_at = now;
    }
    return models;
}

void WriteSettings(MLNode& environment, const std::vector<TaskSetting>& settings) {
    environment.parameters[cyxwiz::rl_graph::kTaskSettingsParam] = cyxwiz::rl::WriteTaskSettings(settings);
}

// The file's own name, for a message
std::string FileName(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// Where the task nodes go once a task file is on them. The nodes a file adds go in a column left of
// the Environment node, under the task nodes that feed it already. A node that is there keeps its
// place, unless a node above it in its column now has more rows and would cover it: it then moves
// down, clear of that node.
std::map<int, ImVec2> PlacesForTaskNodes(const NodeEditor& editor, const MLNode& environment, const TaskView& view,
                                         const cyxwiz::rl::TaskDocument& document,
                                         const cyxwiz::rl_graph::GraphTaskEdit& edit) {
    constexpr float kColumn = task_node_canvas::kWidth + 80.0f;
    constexpr float kBetween = 20.0f;
    const auto& placed = editor.GetCachedNodePositions();
    const auto at = placed.find(environment.id);
    const ImVec2 origin = at == placed.end() ? ImVec2(0.0f, 0.0f) : at->second;
    std::map<int, ImVec2> places;

    // The nodes wired in already, from the top down, each as tall as the file's terms make it
    struct Wired {
        int id;
        ImVec2 pos;
        float height;
    };
    std::vector<Wired> wired;
    for (int g = 0; g < cyxwiz::rl::kTaskGroupCount; ++g) {
        const int id = view.task.node_ids[static_cast<size_t>(g)];
        const auto where = id >= 0 ? placed.find(id) : placed.end();
        if (where == placed.end()) continue;
        wired.push_back({id, where->second, task_node_canvas::HeightOf(document.groups[static_cast<size_t>(g)].size())});
    }
    std::sort(wired.begin(), wired.end(), [](const Wired& a, const Wired& b) { return a.pos.y < b.pos.y; });
    float y = origin.y - 40.0f;
    for (size_t i = 0; i < wired.size(); ++i) {
        for (size_t above = 0; above < i; ++above) {
            const bool same_column = std::abs(wired[above].pos.x - wired[i].pos.x) < task_node_canvas::kWidth;
            // Only a node the one above now reaches into moves; two the user put close together stay
            const float bottom = wired[above].pos.y + wired[above].height;
            if (same_column && wired[i].pos.y < bottom) {
                wired[i].pos.y = bottom + kBetween;
                places[wired[i].id] = wired[i].pos;
            }
        }
        y = std::max(y, wired[i].pos.y + wired[i].height + kBetween);
    }
    for (int g = 0; g < cyxwiz::rl::kTaskGroupCount; ++g) {
        const int added = edit.added[static_cast<size_t>(g)];
        if (added < 0) continue;
        places[added] = ImVec2(origin.x - kColumn, y);
        y += task_node_canvas::HeightOf(document.groups[static_cast<size_t>(g)].size()) + kBetween;
    }
    return places;
}

// Whether `file` ends in `dotted` (".task.json"), whatever the case of its letters
bool EndsWith(const std::string& file, const std::string& dotted) {
    if (file.size() < dotted.size()) return false;
    return std::equal(dotted.begin(), dotted.end(), file.end() - static_cast<std::ptrdiff_t>(dotted.size()),
                      [](char a, char b) {
                          return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
                      });
}

// "Save as a task file..." and "Open a task file as nodes...": the task as one of the plugin's own
// files, both ways. What went wrong with the last of them stays under the buttons until the next
// try; what went right is said for a while.
void RenderTaskFileButtons(const MLNode& environment, NodeEditor& editor, const TaskView& view) {
    struct Said {
        int node_id = -1;
        uint64_t graph = 0;  // the editor's graph: another graph's node may have the same id
        bool ok = false;
        std::string text;
        std::chrono::steady_clock::time_point at{};
    };
    static Said said;
    const auto say = [&](bool ok, std::string text) {
        said = {environment.id, editor.GraphGeneration(), ok, std::move(text), std::chrono::steady_clock::now()};
    };
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto& tasks = cyxwiz::plugin::PluginTaskRegistry::Instance();
    // The plugin's extension with its dot, and without it for the file dialog
    const std::string& given = view.description.file_extension;
    const std::string dotted = given.rfind('.', 0) == 0 ? given : "." + given;
    const cyxwiz::FileDialogs::FilterList filters{
        {view.description.file_label.empty() ? std::string("Task file") : view.description.file_label, dotted.substr(1)}};
    // The two buttons across the whole row (the editor column alone cuts the longer one off in a
    // narrow panel), the second under the first when the row is too short for both
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(1);
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    ImGui::TableSetColumnIndex(0);
    const properties_rows::RowClip clip = properties_rows::WideRowClip();
    ImGui::PushClipRect(clip.min, clip.max, false);
    if (cyxwiz::ui::SecondaryButton("Save as a task file...", view.read, "The task cannot be read yet: see above")) {
        if (auto picked = cyxwiz::FileDialogs::SaveFile("Save the task as a file", filters)) {
            std::string file = *picked;
            if (!EndsWith(file, dotted)) file += dotted;
            std::string error;
            const bool ok = tasks.WriteFile(view.plugin_id, view.written, file, error);
            const std::string left_out = model::LeftOutOfTaskFile(view.split.engine_term_count);
            say(ok, ok ? "Saved as " + FileName(file) + "." + (left_out.empty() ? "" : " " + left_out) : error);
        }
    }
    cyxwiz::ui::Tooltip("Writes the task as one of the plugin's task files, for the plugin to read as a task of its own");
    ImGui::SameLine(0.0f, kGap);
    if (ImGui::GetCursorScreenPos().x + cyxwiz::ui::ButtonWidth("Open a task file as nodes...", cyxwiz::ui::ButtonSize::Small) > right)
        ImGui::NewLine();
    // The graph is replaced when the next frame starts: refused here, with the reason, when it could not be
    const std::string blocked = editor.GetGraphReplacementBlockReason();
    if (cyxwiz::ui::SecondaryButton("Open a task file as nodes...", blocked.empty(), blocked.c_str())) {
        if (const auto picked = cyxwiz::FileDialogs::OpenFile("Open a task file as nodes", filters)) {
            std::string text, error;
            cyxwiz::rl::TaskDocument document;
            std::vector<MLNode> nodes = editor.GetNodes();
            std::vector<NodeLink> links = editor.GetLinks();
            cyxwiz::rl_graph::GraphTaskEdit edit;
            if (!tasks.ReadFile(view.plugin_id, *picked, text, error)) {
                say(false, error);
            } else if (!cyxwiz::rl::ReadTaskDocument(text, document, error)) {
                say(false, "The task in " + FileName(*picked) + " could not be read: " + error);
            } else if (!cyxwiz::rl_graph::WriteGraphTask(nodes, links, environment.id, document, edit)) {
                say(false, "The task in " + FileName(*picked) + " could not be put onto this node.");
            } else {
                editor.ReplaceWithEditedGraphNextFrame(std::move(nodes), std::move(links),
                                                       PlacesForTaskNodes(editor, environment, view, document, edit),
                                                       "open the task file");
                say(true, "Opened " + FileName(*picked) + " as nodes. Undo brings back the task that was here.");
            }
        }
    }
    cyxwiz::ui::Tooltip("Puts a task file's terms onto the task nodes wired in here (adding the ones that are missing) "
                        "and its model and settings onto this node");
    ImGui::PopClipRect();
    const bool lapsed = said.ok && std::chrono::steady_clock::now() - said.at > std::chrono::seconds(12);
    if (said.node_id == environment.id && said.graph == editor.GraphGeneration() && !lapsed) WideLine(said.text, said.ok ? t.text_dim : t.caution);
}

}  // namespace

bool RenderTaskNode(MLNode& node, NodeEditor& editor) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const int group = TaskNodeGroup(node.type);
    if (group < 0) return false;
    const TaskView& view = TaskViewOf(editor.GetNodes(), editor.GetLinks(), node, true);
    // Taken whatever is drawn below, so a click on "+ Add a term" that cannot be answered now is not
    // answered later
    const bool add_wanted = editor.TakeTaskAddRequest(node.id);
    Wrapped(t.text_dim, model::GroupIntro(group));

    std::vector<TaskTerm> terms;
    std::string error;
    if (!ReadTaskNodeTerms(node, terms, error)) {
        cyxwiz::ui::NoticeLine("This node's terms cannot be read: " + error, t.caution);
        if (cyxwiz::ui::DangerButton("Start again with no terms")) {
            editor.RememberForUndo();  // Undo brings the unread text back
            node.parameters[cyxwiz::rl_graph::kTaskTermsParam] = "[]";
            return true;
        }
        return false;
    }

    const auto* description = view.Description();
    const bool in_task = view.read && view.task.node_ids[static_cast<size_t>(group)] == node.id;
    const std::string pin = cyxwiz::rl::TaskGroupLabel(group);
    if (view.environment_id >= 0 && !view.environment_known) {
        Wrapped(t.text_dim, "The environment picked on the Environment node is not on this PC (its plugin is not "
                            "loaded), so these terms cannot be checked.");
    } else if (!description) {
        Wrapped(t.text_dim, cyxwiz::plugin::PluginTaskRegistry::Instance().GetCount() == 0
                                ? "No loaded plugin offers task terms, so a term's kind cannot be picked: load one in "
                                  "Plugin Manager."
                                : "Wire Terms into the " + pin + " pin of an Environment node that takes its task from "
                                  "the graph: its plugin says which kinds of term there are.");
    } else if (view.environment_id < 0) {
        Wrapped(t.text_dim, "Wire Terms into the " + pin + " pin of an Environment node: the terms are checked against "
                            "the task's model there.");
    } else if (!view.takes_task) {
        Wrapped(t.text_dim, "The environment picked on the Environment node has a task of its own, so these terms are "
                            "not used. Pick an environment there that takes its task from the graph.");
    }

    // The task as this node sees it: its Environment's settings and model, and its own terms
    cyxwiz::rl::TaskDocument document = view.task.document;
    document.groups[static_cast<size_t>(group)] = terms;
    const int count = static_cast<int>(terms.size());
    const int index = count == 0 ? -1 : std::clamp(editor.SelectedTaskTerm(node.id), 0, count - 1);
    bool edited = false;
    // An edit that loses work (a term removed, its kind changed) or changes how many terms there
    // are: the graph before it becomes an undo step
    bool structural = false;
    if (count == 0) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "No terms yet.");
    } else if (description) {
        const bool engine_fault = in_task && view.engine_group == group && view.engine_term == index;
        edited |= RenderTerm(*description, in_task ? view.Check() : nullptr, document, group, index, terms,
                             engine_fault ? view.engine_problem : std::string(), view.quantities, editor, structural);
    } else {
        // No plugin says what the kinds are: the term by its own words
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "TERM %d OF %d", index + 1, count);
        rows::Rows table("##term_plain");
        if (table.ok) {
            rows::ReadOnly("Name", terms[static_cast<size_t>(index)].name, "");
            rows::ReadOnly("Kind", terms[static_cast<size_t>(index)].kind, "");
        }
    }

    // Add a term (also asked for by the node's "+ Add a term" row), and what to do with the picked one
    ImGui::Spacing();
    const std::vector<const cyxwiz::plugin::PluginTaskTermKind*> kinds =
        description ? model::KindsOf(*description, group) : std::vector<const cyxwiz::plugin::PluginTaskTermKind*>{};
    if (cyxwiz::ui::SecondaryButton("Add a term", !kinds.empty(),
                                    description ? "The plugin has no kind of term for this group"
                                                : "No plugin says which kinds of term there are") ||
        (add_wanted && !kinds.empty()))
        ImGui::OpenPopup("##add_term");
    if (ImGui::BeginPopup("##add_term")) {
        if (const auto* kind = KindList(kinds, std::string(), group, editor); kind && !structural) {
            terms.push_back(model::NewTerm(*kind, terms));
            editor.SelectTaskTerm(node.id, static_cast<int>(terms.size()) - 1);
            edited = structural = true;
        }
        ImGui::EndPopup();
    }
    ImGui::SameLine(0.0f, kGap);
    if (cyxwiz::ui::SecondaryButton("Term actions", index >= 0, "The node has no term yet")) ImGui::OpenPopup("##term_actions");
    if (ImGui::BeginPopup("##term_actions")) {
        if (ImGui::MenuItem("Move up", nullptr, false, index > 0) && model::Move(terms, index, -1)) {
            editor.SelectTaskTerm(node.id, index - 1);
            edited = structural = true;
        }
        if (ImGui::MenuItem("Move down", nullptr, false, index >= 0 && index + 1 < count) && model::Move(terms, index, 1)) {
            editor.SelectTaskTerm(node.id, index + 1);
            edited = structural = true;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Remove this term", nullptr, false, index >= 0) && model::Remove(terms, index)) {
            editor.SelectTaskTerm(node.id, std::max(index - 1, 0));
            edited = structural = true;
        }
        ImGui::EndPopup();
    }

    // The whole task, as its Environment node says it
    if (view.environment_id >= 0 && view.takes_task) {
        ImGui::Spacing();
        const model::TaskStatus status = model::BuildTaskStatus(view.engine_problem, view.engine_group, view.engine_term,
                                                                view.Check(), view.plugin_error);
        StatusLine(status.fits, status.message);
    }
    if (edited) {
        if (structural) editor.RememberForUndo();  // the node still has the terms it had
        node.parameters[cyxwiz::rl_graph::kTaskTermsParam] = cyxwiz::rl::WriteTaskTerms(terms);
    }
    return edited;
}

bool TakesTaskFromGraph(const MLNode& environment, NodeEditor& editor) {
    return TaskViewOf(editor.GetNodes(), editor.GetLinks(), environment, true).takes_task;
}

bool RenderTaskModelRow(MLNode& environment, NodeEditor& editor) {
    const TaskView& view = TaskViewOf(editor.GetNodes(), editor.GetLinks(), environment, true);
    if (!view.takes_task) return false;
    bool edited = false;
    const std::string current = Param(environment, cyxwiz::rl_graph::kTaskModelParam);
    const auto choices = model::ModelChoices(ListedModels(view.plugin_id), current);
    std::string shown = current.empty() ? std::string("Pick a model") : current;
    for (const auto& choice : choices)
        if (choice.reference == current) shown = choice.label;
    rows::Label("Model", true, "The robot or scene the task is about: the terms name its joints, bodies and sensors");
    const std::string panel = view.described ? view.description.models_panel_id : std::string();
    const float button = panel.empty() ? 0.0f : cyxwiz::ui::ButtonWidth("Library...", cyxwiz::ui::ButtonSize::Small);
    const float room = ImGui::GetContentRegionAvail().x;
    const bool beside = !panel.empty() && room - button - kGap >= 140.0f;
    ImGui::SetNextItemWidth(beside ? room - button - kGap : -FLT_MIN);
    if (ImGui::BeginCombo("##task_model", shown.c_str())) {
        for (const auto& choice : choices) {
            ImGui::PushID(choice.reference.c_str());  // two models may share a label
            if (ImGui::Selectable(choice.label.c_str(), choice.reference == current) && choice.reference != current) {
                environment.parameters[cyxwiz::rl_graph::kTaskModelParam] = choice.reference;
                edited = true;
            }
            ImGui::PopID();
        }
        if (choices.empty()) ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "The plugin lists no model yet");
        ImGui::EndCombo();
    }
    if (!panel.empty()) {
        if (beside) ImGui::SameLine(0.0f, kGap);
        if (cyxwiz::ui::SecondaryButton("Library..."))
            cyxwiz::plugin::PluginPanelRegistry::Instance().ShowPanel(view.plugin_id, panel);
        cyxwiz::ui::Tooltip("Opens the plugin's panel where models are added");
    }
    return edited;
}

bool RenderTaskSections(MLNode& environment, NodeEditor& editor) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const TaskView& view = TaskViewOf(editor.GetNodes(), editor.GetLinks(), environment, true);
    if (!view.takes_task) return false;
    bool edited = false;

    // ---- Does the task fit
    rows::Section("Task");
    const model::TaskStatus status =
        model::BuildTaskStatus(view.engine_problem, view.engine_group, view.engine_term, view.Check(), view.plugin_error);
    WideLine(status.message, status.fits ? t.text : t.caution, status.fits ? &t.success : &t.caution);
    WideLine(status.advice, t.text_dim);
    // The term at fault (or the node, when the fault is how the nodes are wired)
    int shown_node = -1;
    int shown_term = -1;
    if (status.group >= 0) {
        shown_node = cyxwiz::rl_graph::GraphTaskNode(view.task, environment, status.group);
        shown_term = status.term;
    } else if (!view.engine_problem.empty()) {
        shown_node = view.engine_node;
    }
    if (!status.fits && shown_node >= 0 && shown_node != environment.id) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(1);
        if (cyxwiz::ui::LinkButton(shown_term >= 0 ? "Show the term" : "Show the node")) {
            if (shown_term >= 0) editor.SelectTaskTerm(shown_node, shown_term);
            editor.FocusNode(shown_node);
        }
    }
    if (view.described && !view.description.file_extension.empty()) RenderTaskFileButtons(environment, editor, view);
    if (!view.read) return edited;  // the settings below are part of what could not be read

    // ---- The task's own numbers, then its settings
    rows::Section("Task settings");
    std::vector<TaskSetting> settings = view.task.document.settings;
    if (view.described) {
        cyxwiz::rl::TaskValues fields = view.task.document.fields;
        for (const model::NumberRow& row : model::FieldRows(view.description, view.task.document)) {
            ImGui::PushID(row.key.c_str());
            rows::Label(row.label.c_str(), false, row.description.c_str());
            TaskValue value = row.value;
            if (NumberOrSetting(value, false, row.default_text, row.unit, settings)) {
                fields.erase(std::remove_if(fields.begin(), fields.end(), [&](const auto& field) { return field.first == row.key; }),
                             fields.end());
                if (value.kind != TaskValue::Kind::None) fields.emplace_back(row.key, value);
                environment.parameters[cyxwiz::rl_graph::kTaskFieldsParam] = cyxwiz::rl::WriteTaskFields(fields);
                edited = true;
            }
            rows::Note(row.now.c_str());
            ImGui::PopID();
        }
    }
    for (size_t i = 0; i < settings.size(); ++i) {
        TaskSetting& setting = settings[i];
        ImGui::PushID(static_cast<int>(i));
        const std::string hover = (setting.description.empty() ? std::string() : setting.description + "\n") +
                                  "A term takes it as Setting: " + SettingLabel(setting);
        rows::Label(SettingLabel(setting).c_str(), false, hover.c_str());
        double value = setting.value;
        if (TypedNumber("##value", &value, 96.0f, &setting) && model::SetSettingValue(setting, value)) {
            WriteSettings(environment, settings);
            edited = true;
        }
        if (!setting.unit.empty()) {
            ImGui::SameLine(0.0f, kGap);
            ImGui::TextColored(t.text_dim, "%s", setting.unit.c_str());
        }
        ImGui::PopID();
    }

    // Add a setting, remove one no value takes
    struct NewSettingDraft {
        int node_id = -1;
        std::string label;
        std::string unit;
        double value = 0.0;
    };
    static NewSettingDraft draft;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(1);
    if (cyxwiz::ui::LinkButton("+ Add a setting")) {
        draft = NewSettingDraft{};
        draft.node_id = environment.id;
        ImGui::OpenPopup("##add_setting");
    }
    cyxwiz::ui::Tooltip("A number of the task that terms can take instead of a typed one, so it is changed in one place");
    if (ImGui::BeginPopup("##add_setting")) {
        ImGui::TextColored(t.text_dim, "A new task setting");
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Name");
        ImGui::SameLine(72.0f);
        cyxwiz::ui::TextField("##label", &draft.label, 180.0f, "What the setting is called, such as Top speed");
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Value");
        ImGui::SameLine(72.0f);
        TypedNumber("##value", &draft.value, 96.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Unit");
        ImGui::SameLine(72.0f);
        cyxwiz::ui::TextField("##unit", &draft.unit, 96.0f, "Optional, shown after the value (m/s)");
        ImGui::Spacing();
        const bool named = draft.label.find_first_not_of(" \t") != std::string::npos;
        if (cyxwiz::ui::PrimaryButton("Add", named, "Give the setting a name", cyxwiz::ui::ButtonSize::Small) &&
            draft.node_id == environment.id) {
            TaskSetting added = model::NewSetting(settings, draft.label);
            added.value = draft.value;
            added.unit = draft.unit;
            settings.push_back(std::move(added));
            editor.RememberForUndo();
            WriteSettings(environment, settings);
            edited = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine(0.0f, kGap);
        if (cyxwiz::ui::SecondaryButton("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    Beside(cyxwiz::ui::ButtonWidth("Remove a setting", cyxwiz::ui::ButtonSize::Small));
    if (cyxwiz::ui::SecondaryButton("Remove a setting", !settings.empty(), "The task has no settings"))
        ImGui::OpenPopup("##remove_setting");
    if (ImGui::BeginPopup("##remove_setting")) {
        for (size_t i = 0; i < settings.size(); ++i) {
            const int uses = model::SettingUses(view.task.document, settings[i].key);
            ImGui::PushID(static_cast<int>(i));  // two settings may share a label
            const bool picked = ImGui::MenuItem(SettingLabel(settings[i]).c_str(), nullptr, false, uses == 0);
            if (uses == 1 && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("1 value takes this setting: give it a number or another setting first");
            else if (uses > 1 && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%d values take this setting: give them a number or another setting first", uses);
            ImGui::PopID();
            if (!picked) continue;
            editor.RememberForUndo();
            settings.erase(settings.begin() + static_cast<std::ptrdiff_t>(i));
            WriteSettings(environment, settings);
            edited = true;
            break;
        }
        ImGui::EndPopup();
    }
    return edited;
}

}  // namespace gui::properties_task_nodes
