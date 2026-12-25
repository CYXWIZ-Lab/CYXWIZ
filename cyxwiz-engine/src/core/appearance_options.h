#pragma once

// Engine-wide appearance options (tofix121): the allowed interface and code
// text sizes, their labels, and normalization of saved values. Pure data so
// Preferences, startup and tests agree without ImGui.

#include <array>
#include <string>
#include <string_view>

namespace cyxwiz::appearance {

struct SizeOption {
    const char* label;  // "Default 15 px"
    int pixels;
};

// Interface text (menus, panels, dialogs).
inline constexpr std::array<SizeOption, 4> kUiTextSizes = {{
    {"Small 13 px", 13}, {"Default 15 px", 15}, {"Large 17 px", 17}, {"Extra large 20 px", 20}}};
inline constexpr int kDefaultUiTextPx = 15;

// Code text (Script Editor, Python REPL, Logs, Commands, terminals); the
// editor mono fonts are loaded at these scales.
struct CodeSizeOption {
    const char* label;  // "16 px"
    float scale;
    int pixels;
};
inline constexpr std::array<CodeSizeOption, 4> kCodeTextSizes = {{
    {"14 px", 1.0f, 14}, {"16 px", 1.3f, 16}, {"20 px", 1.6f, 20}, {"24 px", 2.0f, 24}}};
inline constexpr float kDefaultCodeScale = 1.3f;

// Nearest allowed value (bad or old saved values snap to an option).
int NormalizeUiTextPx(int pixels);
float NormalizeCodeScale(float scale);
int UiTextIndex(int pixels);
int CodeScaleIndex(float scale);

// Theme preset index kept in range (count = number of presets).
int NormalizeThemePreset(int preset, int count);

// The canvas's node icon packs (View > Node Icon Pack, Preferences >
// Appearance), in the order of gui::IconPack.
inline constexpr std::array<const char*, 6> kNodeIconPacks = {
    "Font Awesome (default)", "Tabler Icons", "Remix Icon", "Lucide Icons", "Iconoir", "Phosphor Icons"};
inline constexpr int kDefaultNodeIconPack = 0;
// A saved pack index out of range falls back to the default.
int NormalizeNodeIconPack(int pack);

// Stable saved indices for interface glyphs, independent of canvas icon packs.
enum class IconMode { White, Theme, Colorful };
inline constexpr std::array<const char*, 3> kIconModes = {"White", "Follow theme", "Colorful"};
inline constexpr int kDefaultIconMode = static_cast<int>(IconMode::Colorful);
constexpr int NormalizeIconMode(int mode) {
    return mode >= 0 && mode < static_cast<int>(kIconModes.size()) ? mode : kDefaultIconMode;
}

enum class IconTone { Accent, Green, Gold, Blue, Red };
constexpr IconTone PanelTone(std::string_view group) {
    if (group == "Training") return IconTone::Green;
    if (group == "Network") return IconTone::Gold;
    if (group == "Data") return IconTone::Blue;
    return IconTone::Accent;
}

constexpr IconTone ActionTone(std::string_view id) {
    if (id == "file.exit" || id == "file.close_project" || id == "edit.delete" ||
        id == "nodes.delete" || id == "train.stop" || id == "script.stop" ||
        id == "account.sign_out") return IconTone::Red;
    if (id.starts_with("file.new") || id == "script.new" || id == "script.run" ||
        id == "data.create_custom" || id == "nodes.add_layer" || id == "train.start" ||
        id.starts_with("train.resume") || id == "train.dashboard" ||
        id == "train.rl_dashboard" || id == "deploy.connect") return IconTone::Green;
    if (id == "file.open_project" || id == "script.open" || id == "file.import_model" ||
        id == "file.show_project_folder" || id == "data.import" || id == "train.pause" ||
        id == "help.known_issues" || id == "help.open_logs") return IconTone::Gold;
    if (id.starts_with("file.save") || id == "file.auto_save" || id == "file.export" ||
        id == "file.copy_project_path" || id == "view.save_layout" || id == "edit.copy" ||
        id == "train.stop_keep_checkpoint" || id.starts_with("data.") ||
        id.starts_with("deploy.") || id.starts_with("help.")) return IconTone::Blue;
    return IconTone::Accent;
}

// Relative luminance of an sRGB colour (0 black .. 1 white); a window
// background above 0.5 is a light theme.
float Luminance(float r, float g, float b);
bool IsLightBackground(float r, float g, float b);

}  // namespace cyxwiz::appearance
