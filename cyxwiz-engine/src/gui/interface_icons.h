#pragma once

#include "../core/appearance_options.h"
#include "appearance_settings.h"
#include "ui_tokens.h"

namespace cyxwiz::ui {

struct NavigationIcon {
    const char* glyph;
    ImVec4 color;
};

// Menu and palette rows share action IDs, including panel toggles.
NavigationIcon MenuIcon(const std::string& id, const std::string& argument);

// Read live theme tokens so switching presets or loading a custom theme
// recolors every navigation surface on the next frame.
inline ImVec4 InterfaceIconColor(appearance::IconTone tone) {
    using appearance::IconMode;
    using appearance::IconTone;
    const auto mode = static_cast<IconMode>(::gui::InterfaceIconMode());
    const Tokens& t = CurrentTokens();
    if (mode == IconMode::White) return t.text;
    if (mode == IconMode::Theme) return t.accent_text;
    switch (tone) {
        case IconTone::Green: return t.success;
        case IconTone::Gold: return t.warning;
        case IconTone::Blue: return t.info;
        case IconTone::Red: return t.error;
        case IconTone::Accent: return t.accent_text;
    }
    return t.accent_text;
}

}  // namespace cyxwiz::ui
