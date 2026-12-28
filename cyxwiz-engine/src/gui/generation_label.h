#pragma once

#include <imgui.h>

#include <string>
#include <string_view>

namespace gui {

// Fit a single line without cutting UTF-8 characters or repeatedly copying
// the entire prompt. Let the current font find the last character that fits.
inline std::string FitGenerationLabel(std::string_view text, float width, std::string prefix = {}) {
    if (width <= 0.0f) return {};
    if (!prefix.empty()) width -= ImGui::CalcTextSize(prefix.c_str()).x;
    text = text.substr(0, text.find('\n'));
    if (text.empty() || width <= 0.0f) return prefix;
    const auto* begin = text.data();
    const auto* end = begin + text.size();
    const auto fit = [&](float limit) {
        const char* remaining = nullptr;
        ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize(), limit, 0.0f, begin, end, &remaining);
        return remaining;
    };
    if (fit(width) == end) return prefix.append(text);
    const float room = width - ImGui::CalcTextSize("...").x;
    if (room <= 0.0f) return prefix;
    return prefix.append(begin, fit(room)).append("...");
}

}  // namespace gui
