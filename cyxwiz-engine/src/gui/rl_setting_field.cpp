#include "rl_setting_field.h"

#include "ui_buttons.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace gui {

namespace ui = cyxwiz::ui;

bool EnvironmentSettingField(const cyxwiz::plugin::PluginEnvironmentSetting& s, std::string& value) {
    using cyxwiz::plugin::PluginSettingKind;
    bool edited = false;
    switch (s.kind) {
        case PluginSettingKind::Flag: {
            bool on = value == "1";
            if (ImGui::Checkbox("##v", &on)) {
                value = on ? "1" : "0";
                edited = true;
            }
            break;
        }
        case PluginSettingKind::Choice: {
            std::vector<const char*> labels;
            int selected = -1;
            for (size_t i = 0; i < s.options.size(); ++i) {
                labels.push_back(s.options[i].label.c_str());
                if (s.options[i].value == value) selected = static_cast<int>(i);
            }
            if (!labels.empty() &&
                ui::SegmentedControl("##v", labels.data(), static_cast<int>(labels.size()), &selected) &&
                selected >= 0) {
                value = s.options[static_cast<size_t>(selected)].value;
                edited = true;
            }
            break;
        }
        case PluginSettingKind::Choices: {
            // Chips that wrap at the cell's edge; the value is the chosen ones joined by ","
            std::set<std::string> chosen;
            for (size_t start = 0; start <= value.size();) {
                const size_t comma = value.find(',', start);
                const std::string part = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (!part.empty()) chosen.insert(part);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            for (size_t i = 0; i < s.options.size(); ++i) {
                const auto& option = s.options[i];
                if (i > 0) {
                    ImGui::SameLine();
                    if (ImGui::GetCursorScreenPos().x + ui::FilterChipWidth(option.label.c_str(), "") > right)
                        ImGui::NewLine();
                }
                ImGui::PushID(static_cast<int>(i));
                const bool on = chosen.count(option.value) > 0;
                if (ui::FilterChip("##chip", option.label.c_str(), "", on)) {
                    if (on) chosen.erase(option.value);
                    else chosen.insert(option.value);
                    std::string joined;
                    for (const auto& o : s.options)  // the plugin's order
                        if (chosen.count(o.value)) joined += (joined.empty() ? "" : ",") + o.value;
                    value = joined;
                    edited = true;
                }
                ImGui::PopID();
            }
            break;
        }
        case PluginSettingKind::Number: {
            char* end = nullptr;
            double v = std::strtod(value.c_str(), &end);
            if (value.empty() || !end || *end != '\0') {  // not a number: typed as text
                char buf[256] = {};
                std::strncpy(buf, value.c_str(), sizeof(buf) - 1);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::InputText("##v", buf, sizeof(buf))) {
                    value = buf;
                    edited = true;
                }
                break;
            }
            // A typed number (owner rule: no drag or slider inputs); the unit after it
            std::string unit;
            for (const char c : s.unit) unit += c == '%' ? std::string("%%") : std::string(1, c);
            const std::string format = unit.empty() ? "%.6g" : "%.6g " + unit;
            ui::NumberFieldOptions options;
            if (s.min < s.max) {
                options.min = s.min;
                options.max = s.max;
            }
            options.step = std::floor(v) == v ? 1.0 : 0.0;
            options.format = format.c_str();
            options.width = 96.0f;
            if (ui::NumberField("##v", &v, options)) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.6g", v);
                value = buf;
                edited = true;
            }
            break;
        }
    }
    return edited;
}

}  // namespace gui
