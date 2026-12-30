// Design tokens (TOFIX129 step 0.3): the status vocabulary and the light and
// dark colour sets, checked for the words, icons and contrast the
// cyxwiz-engine-frontend skill requires.
#include "../src/gui/ui_tokens.h"
#include "../src/core/appearance_options.h"

#include <imgui.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace cyxwiz::ui;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

bool Near(const ImVec4& a, float r, float g, float b) {
    return std::fabs(a.x - r) < 0.005f && std::fabs(a.y - g) < 0.005f && std::fabs(a.z - b) < 0.005f;
}

float Contrast(const ImVec4& fg, const ImVec4& bg) {
    const float l1 = cyxwiz::appearance::Luminance(fg.x, fg.y, fg.z);
    const float l2 = cyxwiz::appearance::Luminance(bg.x, bg.y, bg.z);
    const float hi = std::max(l1, l2), lo = std::min(l1, l2);
    return (hi + 0.05f) / (lo + 0.05f);
}

ImGuiStyle StyleWithWindow(float r, float g, float b) {
    ImGuiStyle style;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(r, g, b, 1.0f);
    style.Colors[ImGuiCol_Text] = r > 0.5f ? ImVec4(0.12f, 0.13f, 0.16f, 1.0f) : ImVec4(0.839f, 0.859f, 0.902f, 1.0f);
    style.Colors[ImGuiCol_TextDisabled] = r > 0.5f ? ImVec4(0.40f, 0.42f, 0.48f, 1.0f) : ImVec4(0.545f, 0.580f, 0.655f, 1.0f);
    return style;
}

}  // namespace

int main() {
    // CyxWiz Dark window background.
    const Tokens dark = BuildTokens(StyleWithWindow(0.059f, 0.075f, 0.098f));
    Check(!dark.light, "navy window is dark");
    // The approved status vocabulary (skill table), exact values.
    Check(Near(dark.success, 0.24f, 0.84f, 0.55f), "dark success");
    Check(Near(dark.pending, 0.64f, 0.69f, 0.78f), "dark pending");
    Check(Near(dark.caution, 0.96f, 0.63f, 0.29f), "dark failed (caution)");
    Check(Near(dark.error, 1.00f, 0.48f, 0.45f), "dark not supported (error)");
    Check(Near(dark.warning, 0.90f, 0.75f, 0.29f), "dark needs driver update (warning)");
    Check(Near(dark.running, 0.70f, 0.65f, 1.00f), "dark verifying (running)");
    // No theme registered (the installer): the default accent, CyxWiz purple;
    // its badge tint is the accent toward white.
    Check(Near(dark.accent, 0.357f, 0.239f, 0.961f), "default accent: CyxWiz purple");
    const ImVec4 tint = Mix(dark.accent, ImVec4(1, 1, 1, 1), 0.45f);
    Check(Near(dark.accent_text, tint.x, tint.y, tint.z), "dark badge (accent text) is the accent toward white");

    // CyxWiz Light window background: every status colour must read.
    const Tokens light = BuildTokens(StyleWithWindow(0.96f, 0.96f, 0.97f));
    Check(light.light, "near-white window is light");
    Check(Near(light.accent, 0.357f, 0.239f, 0.961f), "default accent on a light window");
    const ImVec4 window(0.96f, 0.96f, 0.97f, 1.0f);
    const struct { const char* name; ImVec4 colour; } light_colours[] = {
        {"success", light.success}, {"warning", light.warning}, {"caution", light.caution},
        {"error", light.error}, {"critical", light.critical}, {"info", light.info},
        {"pending", light.pending}, {"running", light.running}, {"accent_text", light.accent_text}};
    for (const auto& c : light_colours) {
        const float ratio = Contrast(c.colour, window);
        Check(ratio >= 4.5f, std::string("light ") + c.name + " contrast >= 4.5 (got " + std::to_string(ratio) + ")");
    }
    // And the dark set against the CyxWiz Dark window.
    const ImVec4 navy(0.059f, 0.075f, 0.098f, 1.0f);
    const struct { const char* name; ImVec4 colour; } dark_colours[] = {
        {"success", dark.success}, {"warning", dark.warning}, {"caution", dark.caution},
        {"error", dark.error}, {"info", dark.info}, {"pending", dark.pending},
        {"running", dark.running}, {"accent_text", dark.accent_text}};
    for (const auto& c : dark_colours) {
        const float ratio = Contrast(c.colour, navy);
        Check(ratio >= 4.5f, std::string("dark ") + c.name + " contrast >= 4.5 (got " + std::to_string(ratio) + ")");
    }

    // Plot series (TOFIX134 P1): six colours that read on the window (3:1,
    // the graphics minimum) on dark, Unreal grey and light windows, and
    // that differ from each other.
    const Tokens grey = BuildTokens(StyleWithWindow(0.161f, 0.161f, 0.161f));
    const struct { const char* name; const Tokens* tokens; ImVec4 window; } sets[] = {
        {"dark", &dark, navy}, {"grey", &grey, ImVec4(0.161f, 0.161f, 0.161f, 1.0f)}, {"light", &light, window}};
    for (const auto& set : sets) {
        for (int i = 0; i < Tokens::kSeriesCount; ++i) {
            const float ratio = Contrast(set.tokens->series[i], set.window);
            Check(ratio >= 3.0f, std::string(set.name) + " series " + std::to_string(i) + " contrast >= 3 (got " +
                                     std::to_string(ratio) + ")");
            for (int j = i + 1; j < Tokens::kSeriesCount; ++j) {
                const ImVec4 a = set.tokens->series[i], b = set.tokens->series[j];
                const float d = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
                Check(d >= 0.25f, std::string(set.name) + " series " + std::to_string(i) + " and " + std::to_string(j) +
                                      " differ (distance " + std::to_string(d) + ")");
            }
        }
        // The plot area follows the window colour (one surface rule).
        const ImVec4 bg = set.tokens->plot_bg;
        Check(std::fabs(bg.x - set.window.x) < 0.06f && std::fabs(bg.z - set.window.z) < 0.06f,
              std::string(set.name) + " plot area is the window colour, a shade off");
    }

    // Data colours: 18 category colours stay apart, scales hit their stops,
    // heatmap text reads on every scale colour.
    for (const auto& set : sets) {
        const Tokens& t = *set.tokens;
        for (size_t i = 0; i < 18; ++i) {
            for (size_t j = i + 1; j < 18; ++j) {
                const ImVec4 a = SeriesColour(t, i), b = SeriesColour(t, j);
                const float d = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
                Check(d >= 0.05f, std::string(set.name) + " category " + std::to_string(i) + " and " + std::to_string(j) +
                                      " differ (distance " + std::to_string(d) + ")");
            }
        }
        Check(Near(SeriesColour(t, 6 * 3), t.series[0].x, t.series[0].y, t.series[0].z), "categories wrap after 18");
        Check(Near(SequentialAt(t, 0.0f), t.scale_sequential[0].x, t.scale_sequential[0].y, t.scale_sequential[0].z) &&
                  Near(SequentialAt(t, 1.0f), t.scale_sequential[3].x, t.scale_sequential[3].y, t.scale_sequential[3].z) &&
                  Near(SequentialAt(t, 2.0f), t.scale_sequential[3].x, t.scale_sequential[3].y, t.scale_sequential[3].z),
              std::string(set.name) + " sequential scale ends (clamped)");
        Check(Near(DivergingAt(t, -1.0f), t.scale_diverging[0].x, t.scale_diverging[0].y, t.scale_diverging[0].z) &&
                  Near(DivergingAt(t, 0.0f), t.scale_diverging[1].x, t.scale_diverging[1].y, t.scale_diverging[1].z) &&
                  Near(DivergingAt(t, 1.0f), t.scale_diverging[2].x, t.scale_diverging[2].y, t.scale_diverging[2].z),
              std::string(set.name) + " diverging scale stops");
        for (int k = 0; k <= 10; ++k) {
            const float v = static_cast<float>(k) / 10.0f;
            for (const ImVec4 fill : {SequentialAt(t, v), DivergingAt(t, v * 2.0f - 1.0f)}) {
                const float ratio = Contrast(ReadableOn(t, fill), fill);
                Check(ratio >= 3.0f, std::string(set.name) + " heatmap text contrast >= 3 at " + std::to_string(v) +
                                         " (got " + std::to_string(ratio) + ")");
            }
        }
    }

    // Status vocabulary: the words users see, with an icon each.
    const struct { Status status; const char* label; } words[] = {
        {Status::Verified, "Verified"}, {Status::NotVerifiedYet, "Not verified yet"}, {Status::Failed, "Failed"},
        {Status::NotSupported, "Not supported on this device"}, {Status::NeedsDriverUpdate, "Needs driver update"},
        {Status::Verifying, "Verifying..."}, {Status::Recommended, "Recommended"}};
    for (const auto& w : words) {
        const StatusStyle s = StatusStyleFor(w.status, dark);
        Check(std::string(s.label) == w.label, std::string("status word: ") + w.label);
        Check(s.icon && s.icon[0], std::string("status icon: ") + w.label);
    }
    Check(Near(StatusStyleFor(Status::Failed, dark).colour, 0.96f, 0.63f, 0.29f), "Failed uses caution orange");
    Check(Near(StatusStyleFor(Status::NotSupported, dark).colour, 1.0f, 0.48f, 0.45f), "Not supported uses error red");

    // TOFIX129 A4: the theme registers its colours; the tokens follow them.
    {
        EngineColours unreal = DefaultEngineColours(false);
        unreal.accent = ImVec4(1.00f, 0.60f, 0.00f, 1.0f);  // Unreal Engine orange
        unreal.node[static_cast<int>(NodeHue::Layers)] = ImVec4(0.10f, 0.20f, 0.30f, 1.0f);
        unreal.data[1] = ImVec4(0.30f, 0.80f, 0.90f, 1.0f);
        unreal.success = ImVec4(0.20f, 0.90f, 0.40f, 1.0f);
        SetEngineColours(unreal);
        const ImVec4 unreal_window(0.12f, 0.12f, 0.12f, 1.0f);
        const Tokens t = BuildTokens(StyleWithWindow(unreal_window.x, unreal_window.y, unreal_window.z));
        Check(Near(t.accent, 1.00f, 0.60f, 0.00f), "registered accent reaches the tokens");
        Check(Near(NodeColour(t, NodeHue::Layers), 0.10f, 0.20f, 0.30f), "registered node family reaches the tokens");
        Check(Near(t.series[1], 0.30f, 0.80f, 0.90f), "registered data type reaches the tokens");
        Check(Near(t.success, 0.20f, 0.90f, 0.40f), "registered status word reaches the tokens");
        Check(Contrast(t.on_accent, t.accent) >= 4.5f, "text on the orange accent reads (>= 4.5)");
        Check(Contrast(t.accent_text, unreal_window) >= 4.5f, "orange accent text reads on the Unreal grey window");
        ClearEngineColours();
        Check(Near(BuildTokens(StyleWithWindow(unreal_window.x, unreal_window.y, unreal_window.z)).accent, 0.357f, 0.239f, 0.961f),
              "cleared: the default accent again");
    }
    Check(Contrast(dark.on_accent, dark.accent) >= 4.5f, "text on the purple accent reads (>= 4.5)");
    // Button fills: a step off the window, stronger on hover and press.
    for (const ImVec4& w : {ImVec4(0.059f, 0.075f, 0.098f, 1.0f), ImVec4(0.96f, 0.96f, 0.97f, 1.0f)}) {
        ImVec4 fill, hover, active;
        ButtonFills(w, &fill, &hover, &active);
        const float c1 = Contrast(fill, w), c2 = Contrast(hover, w), c3 = Contrast(active, w);
        Check(c1 > 1.05f && c1 < c2 && c2 < c3, "button fills step away from the window");
        // Fields: a quieter step off the window in its own family (a dark
        // one toward the text, never darker: owner 2026-11-18), below a button.
        ImVec4 field, field_hover, field_active;
        FieldFills(w, &field, &field_hover, &field_active);
        const float f1 = Contrast(field, w);
        Check(f1 > 1.02f && f1 < c1, "a field is a smaller step off the window than a button");
        if (w.x < 0.5f) {
            Check(field.x > w.x && field.y > w.y && field.z > w.z, "a dark window's field is lighter, not a near-black well");
            Check(Contrast(field_hover, w) > f1, "hovered field a step further");
        }
    }

    // Spacing and rounding scale.
    Check(dark.space_xs < dark.space_sm && dark.space_sm < dark.space_md && dark.space_md < dark.space_lg &&
          dark.space_lg < dark.space_xl, "spacing scale ascends");
    Check(dark.rounding_button == 6.0f && dark.rounding_card == 8.0f, "button 6, card 8");
    Check(dark.button_padding.x == 16.0f && dark.button_padding.y == 8.0f, "regular button padding 16x8");
    Check(dark.button_padding_small.x == 10.0f && dark.button_padding_small.y == 4.0f, "small button padding 10x4");

    // A screen at 150%: the lengths grow with its fonts, the colours stay.
    ImGui::CreateContext();
    ImGui::GetStyle() = StyleWithWindow(0.059f, 0.075f, 0.098f);
    SetScreenScale(1.5f);
    const Tokens large = CurrentTokens();
    Check(large.space_md == dark.space_md * 1.5f && large.rounding_card == 12.0f, "spacing and rounding at 150%");
    Check(large.button_padding.x == 24.0f && large.button_padding_small.y == 6.0f, "button padding at 150%");
    Check(Near(large.accent, dark.accent.x, dark.accent.y, dark.accent.z), "the same accent at 150%");
    ImGui::DestroyContext();

    std::cout << "ui tokens: dark and light sets, 7 status words, contrast >= 4.5. OK\n";
    return 0;
}
