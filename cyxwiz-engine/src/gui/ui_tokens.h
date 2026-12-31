#pragma once

// Design tokens for every CyxWiz screen (Engine and Installer): colours,
// spacing and rounding in one place, with light and dark values, derived
// from the active ImGui theme once per frame (TOFIX129 step 0.3).
//
// Rules:
//  - Screens read CurrentTokens(); they do not type colour literals.
//  - The light/dark decision is made here once (appearance::IsLightBackground).
//  - Status words, colours and icons are the shared vocabulary of the
//    cyxwiz-engine-frontend skill; StatusStyleFor() is the only source.
// No backend calls: the installer compiles this file too.

#include <imgui.h>

#include <cstddef>

namespace cyxwiz::ui {

struct Tokens {
    bool light = false;

    // Text
    ImVec4 text;          // body text
    ImVec4 text_dim;      // secondary text, labels, hints
    ImVec4 text_faint;    // placeholders, separators in text
    ImVec4 text_bright;   // emphasised text, headings

    // Surfaces
    ImVec4 bg_window;     // the window itself
    ImVec4 bg_panel;      // popups, cards on a window
    ImVec4 bg_bar;        // headers, toolbars, status bar
    ImVec4 bg_raised;     // buttons, chips, table header
    ImVec4 bg_input;      // text fields
    ImVec4 hover;         // translucent hover wash
    ImVec4 selection;     // translucent selection wash
    ImVec4 border;        // fields, buttons, cards
    ImVec4 border_soft;   // separators, inner lines

    // Brand
    ImVec4 accent;        // filled primary button, selected marker
    ImVec4 accent_hover;
    ImVec4 accent_active;
    ImVec4 accent_text;   // links, badges, accent text on this background
    ImVec4 on_accent;     // text on an accent fill (a primary button, the avatar)

    // Status
    ImVec4 success;
    ImVec4 warning;       // amber: needs attention, driver update
    ImVec4 caution;       // orange: failed, timed out, wrong result
    ImVec4 error;         // red: not supported, destructive
    ImVec4 critical;
    ImVec4 info;
    ImVec4 pending;       // not yet, unknown, idle
    ImVec4 running;       // in progress

    // Plots (TOFIX134 P1): series colours in order, the plot area and its
    // grid, and the stops of the sequential and diverging colour scales.
    static constexpr int kSeriesCount = 6;
    ImVec4 series[kSeriesCount];
    // Image channels: red, green, blue (Explore > Samples histograms).
    ImVec4 channel[3];
    ImVec4 plot_bg;
    ImVec4 plot_grid;
    ImVec4 scale_sequential[4];  // low to high
    ImVec4 scale_diverging[3];   // negative, middle, positive
    // Feature maps (Studio Debugger layer views): Heat (perceptual, black
    // through red to yellow) and Grayscale (brightness only). Picture data,
    // so the same on light and dark windows.
    ImVec4 scale_heat[6];
    ImVec4 scale_gray[2];

    // Node canvas: one fill per node family (NodeHue); text on a node uses
    // ReadableOn. The same set on light and dark windows - they are fills.
    static constexpr int kNodeHueCount = 24;
    ImVec4 node[kNodeHueCount];

    // Spacing (px at 1x density)
    float space_xs = 4.0f;
    float space_sm = 6.0f;
    float space_md = 8.0f;
    float space_lg = 12.0f;
    float space_xl = 16.0f;

    // Rounding
    float rounding_button = 6.0f;
    float rounding_field = 6.0f;
    float rounding_card = 8.0f;
    float rounding_chip = 10.0f;

    // Padding
    ImVec2 button_padding = ImVec2(16.0f, 8.0f);
    ImVec2 button_padding_small = ImVec2(10.0f, 4.0f);
    ImVec2 card_padding = ImVec2(14.0f, 10.0f);
};

// Rebuilt at most once per frame from the active ImGui style.
const Tokens& CurrentTokens();
// How much larger than 1x a screen draws its fonts (Windows at 150%: 1.5). The
// spacing, rounding and padding above grow with them. The Engine and the
// installer leave it at 1; the Server Node's window sets it.
void SetScreenScale(float scale);
// The same derivation for any style (tests, previews).
Tokens BuildTokens(const ImGuiStyle& style);

// The theme's colours that ImGui's style has no slot for (TOFIX129 A4): the
// accent, the node families, the data types (pins, links, plot series) and the
// status words. The Engine's theme registers its set (preset, then a custom
// theme or Theme Editor edits); without one (the installer) the defaults
// for the window's lightness apply.
struct EngineColours {
    ImVec4 accent;
    ImVec4 node[Tokens::kNodeHueCount];
    ImVec4 data[Tokens::kSeriesCount];
    ImVec4 success, warning, caution, error, critical, info, pending, running;
};
// The shipped set: the CyxWiz purple accent, the node families, and the data
// and status colours made for a light or a dark window.
EngineColours DefaultEngineColours(bool light);
void SetEngineColours(const EngineColours& colours);
void ClearEngineColours();
// The registered set, or the defaults for this lightness.
EngineColours EffectiveEngineColours(bool light);
// Button, hovered and pressed fills for a window colour: a step off the
// window toward black on a light window, white on a dark one (owner rule
// 2026-10-01, no outlines: a button is a fill). The Engine's theme and the
// installer's set ImGui's Button colours from it; styled buttons read those.
void ButtonFills(const ImVec4& window, ImVec4* fill, ImVec4* hover, ImVec4* active);
// Text field, hovered and focused fills for a window colour: the one field
// colour of the whole Engine (owner 2026-11-14: fields differed from screen to
// screen). A step off the window in the theme's own family (owner
// 2026-11-18: the near-black field "doesn't follow the theme"): toward the
// text on a dark window, quieter than a button; near white on a light one.
// The theme sets ImGui's FrameBg colours from it; screens read
// Tokens::bg_input (= FrameBg).
void FieldFills(const ImVec4& window, ImVec4* fill, ImVec4* hover, ImVec4* active);

// Colour helpers shared by every screen.
ImVec4 Mix(const ImVec4& a, const ImVec4& b, float t);
ImVec4 WithAlpha(ImVec4 colour, float alpha);
unsigned int ToU32(const ImVec4& colour);

// Data colours derived from the tokens (analysis panels, heatmaps).
// Category colour i: the six series colours, then the same six faded one
// and two steps toward the window, so 18 categories stay apart.
ImVec4 SeriesColour(const Tokens& tokens, size_t index);
// Node families on the node canvas, in Tokens::node order.
enum class NodeHue { DataSources, DataTransform, Analytics, Layers, Activation, Pooling, Normalization, Attention, Recurrent, ShapeOps, MergeOps, Upsampling, Training, Regularization, Preprocessing, DataPipeline, TextProcessing, TimeSeries, Audio, DNN, RL, Signal, Plugin, Neutral, Count };
ImVec4 NodeColour(const Tokens& tokens, NodeHue hue);
// The sequential scale at v in [0, 1] (low to high).
ImVec4 SequentialAt(const Tokens& tokens, float v);
// The diverging scale at v in [-1, 1] (negative, middle, positive).
ImVec4 DivergingAt(const Tokens& tokens, float v);
// The feature-map scales at v in [0, 1].
ImVec4 HeatAt(const Tokens& tokens, float v);
ImVec4 GrayAt(const Tokens& tokens, float v);
// Text that reads on a filled background such as a heatmap cell (the
// higher-contrast of bright text and the window colour).
ImVec4 ReadableOn(const Tokens& tokens, const ImVec4& background);

// Around a list row's Selectable: the chosen row in the selection wash, a
// hovered one in the hover wash, whatever the preset's Header colours are
// (Unreal Engine's hovered Header is a 50 % orange, its selected one a grey
// barely off the panel). Push around the Selectable only: menus opened from
// the row keep the preset's visible menu hover.
void PushListRowColours(const Tokens& tokens = CurrentTokens());
void PopListRowColours();

// Shared status vocabulary (words, colours and icons used by Engine and
// Installer alike).
enum class Status {
    Verified,          // done, passed, ready
    NotVerifiedYet,    // not run yet
    Failed,            // ran and failed, timed out, wrong result
    NotSupported,      // cannot work on this device, crashed
    NeedsDriverUpdate, // missing driver or provider
    Verifying,         // in progress
    Recommended        // badge
};

struct StatusStyle {
    ImVec4 colour;
    const char* icon;   // FontAwesome glyph from icons.h
    const char* label;  // the word users see
};

StatusStyle StatusStyleFor(Status status, const Tokens& tokens = CurrentTokens());

}  // namespace cyxwiz::ui
