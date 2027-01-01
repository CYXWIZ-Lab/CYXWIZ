#include "gui/look.h"

#include "gui/texture.h"
#include "gui/theme.h"
#include "gui/ui_fonts.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"
#include "gui/window_icons.h"

#include <imgui_internal.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <utility>

namespace cyxwiz::servernode::gui {

namespace ui = cyxwiz::ui;

namespace {

struct FaceSource {
    const char* file;
    float size;   // of the letters, as a style sheet counts them
    float ratio;  // from there to the height ImGui wants: what the font rises and falls
    float line;
    bool icons;
    bool names;  // also shows what others wrote: devices, jobs, models, files, addresses
};
constexpr float kInter = 1.21f, kJetBrains = 1.32f;
constexpr const char* kRegular = "fonts/Inter-Regular.ttf";
constexpr const char* kMedium = "fonts/Inter-Medium.ttf";
constexpr const char* kMono = "fonts/JetBrainsMono-Regular.ttf";
constexpr std::array<FaceSource, static_cast<size_t>(Face::Count)> kFaces = {{
    {kRegular, 14.0f, kInter, 20.0f, true, true},     // Body
    {kMedium, 14.0f, kInter, 20.0f, true, true},      // Strong
    {kRegular, 13.0f, kInter, 18.0f, true, true},     // Small
    {kMedium, 15.0f, kInter, 20.0f, true, true},      // Title
    {kMedium, 16.0f, kInter, 22.0f, false, false},    // Brand
    {kMedium, 20.0f, kInter, 28.0f, false, false},    // Page
    {kMedium, 24.0f, kInter, 32.0f, false, false},    // Head
    {kMono, 12.5f, kJetBrains, 18.0f, false, true},   // Mono
    {kMono, 16.0f, kJetBrains, 22.0f, false, true},   // Address
    {kMono, 28.0f, kJetBrains, 40.0f, false, false},  // Code
}};

std::array<ImFont*, kFaces.size()> g_faces{};
float g_scale = 1.0f;
std::uint32_t g_heights = 0;  // one number for what all cards of this frame needed

const FaceSource& SourceOf(Face face) { return kFaces[static_cast<size_t>(face)]; }

// Names of devices and jobs come in more than English
constexpr ImWchar kLetters[] = {0x0020, 0x024F, 0x0370, 0x03FF, 0x0400, 0x04FF, 0x2010, 0x2027, 0x20AC, 0x20AC, 0};
// The window's own words do not
constexpr ImWchar kOwnLetters[] = {0x0020, 0x00FF, 0x2010, 0x2027, 0};

// ImGui reads it when it draws the font texture
const ImWchar* IconLetters() {
    static const ImVector<ImWchar> letters = [] {
        ImFontGlyphRangesBuilder icons;
        for (const char* icon : kWindowIcons) icons.AddText(icon);
        ImVector<ImWchar> ranges;
        icons.BuildRanges(&ranges);
        return ranges;
    }();
    return letters.Data;
}

// Draws `text` in its line and takes its place
void Draw(Face face, const ImVec4& colour, const char* from, const char* to, float width) {
    ImFont* font = FaceOf(face);
    const float line = LineOf(face);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddText(font, font->FontSize, {at.x, at.y + std::floor((line - font->FontSize) * 0.5f)},
                                        ImGui::GetColorU32(colour), from, to);
    ImGui::Dummy({width, line});
}

float Extent(Face face, const char* from, const char* to) {
    ImFont* font = FaceOf(face);
    return std::ceil(font->CalcTextSizeA(font->FontSize, FLT_MAX, 0.0f, from, to).x);
}

}  // namespace

void LoadFaces(float scale, float density) {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();
    g_scale = scale;
    const std::string icons = FindResourceFile("fonts/fa-solid-900.ttf");
    for (size_t i = 0; i < kFaces.size(); ++i) {
        const auto& source = kFaces[i];
        const float size = std::round(source.size * source.ratio * scale);
        ImFontConfig config;
        config.OversampleH = config.OversampleV = 2;
        config.PixelSnapH = true;
        config.RasterizerDensity = density;
        const std::string file = FindResourceFile(source.file);
        g_faces[i] = file.empty() ? nullptr : io.Fonts->AddFontFromFileTTF(file.c_str(), size, &config, source.names ? kLetters : kOwnLetters);
        if (!g_faces[i]) {
            spdlog::warn("Font {} not found beside the program or in ./resources", source.file);
            config.SizePixels = size;
            g_faces[i] = io.Fonts->AddFontDefault(&config);
        } else if (source.icons && !icons.empty()) {
            config.MergeMode = true;
            config.GlyphMinAdvanceX = size;
            io.Fonts->AddFontFromFileTTF(icons.c_str(), std::round(source.size * scale), &config, IconLetters());
        }
    }
    io.FontDefault = FaceOf(Face::Body);
    ui::RegisterFont(ui::Font::Regular, FaceOf(Face::Body));
    ui::RegisterFont(ui::Font::Medium, FaceOf(Face::Strong));
    ui::RegisterFont(ui::Font::Bold, FaceOf(Face::Strong));
    ui::RegisterFont(ui::Font::Heading, FaceOf(Face::Page));
}

void ApplyLook(bool light) {
    ::gui::GetTheme().ApplyPreset(light ? ::gui::ThemePreset::CyxWizLight : ::gui::ThemePreset::CyxWizDark);
    // The Engine's own colours, with one accent for both: its light preset has a blue one
    ::gui::GetTheme().SetEngineColours(ui::DefaultEngineColours(light));
    ImGuiStyle& style = ImGui::GetStyle();
    // Areas are told apart by their tone, never by a line around them
    style.WindowBorderSize = style.ChildBorderSize = style.PopupBorderSize = style.FrameBorderSize = 0.0f;
    style.WindowRounding = style.ChildRounding = style.PopupRounding = 8.0f;
    style.FrameRounding = style.GrabRounding = 6.0f;
    style.FramePadding = {12.0f, 8.0f};  // a field is as high as a button beside it
    style.ItemSpacing = {8.0f, 8.0f};
    style.ScrollbarSize = 12.0f;
    style.ScaleAllSizes(g_scale);
    ui::SetScreenScale(g_scale);
}

ImFont* FaceOf(Face face) { return g_faces[static_cast<size_t>(face)]; }

float Px(float length) { return std::round(length * g_scale); }

float LineOf(Face face) { return Px(SourceOf(face).line); }

float WidthOf(Face face, const std::string& text) { return Extent(face, text.data(), text.data() + text.size()); }

Surfaces CurrentSurfaces() {
    const auto& t = ui::CurrentTokens();
    Surfaces surfaces{t.bg_window, t.bg_panel, ui::Mix(t.bg_window, t.text, 0.06f)};
    ImVec4 hovered, pressed;
    if (t.light) ui::FieldFills(t.bg_input, &surfaces.card, &hovered, &pressed);  // paper on a grey page
    return surfaces;
}

ImVec4 ToneColour(core::WindowTone tone) {
    const auto& t = ui::CurrentTokens();
    switch (tone) {
        case core::WindowTone::Dim: return t.text_dim;
        case core::WindowTone::Good: return t.success;
        case core::WindowTone::Running: return t.running;
        case core::WindowTone::Waiting: return t.pending;
        case core::WindowTone::Caution: return t.caution;
        case core::WindowTone::Warning: return t.warning;
        case core::WindowTone::Bad: return t.error;
    }
    return t.text;
}

void Say(Face face, const ImVec4& colour, const std::string& text) {
    Draw(face, colour, text.data(), text.data() + text.size(), WidthOf(face, text));
}

void SayIn(float width, Face face, const ImVec4& colour, const std::string& text) {
    const char* const from = text.data();
    const char* const to = from + text.size();
    if (Extent(face, from, to) <= width) return Draw(face, colour, from, to, width);
    static constexpr const char* kMore = "\xE2\x80\xA6";
    ImFont* font = FaceOf(face);
    const char* cut = from;
    font->CalcTextSizeA(font->FontSize, std::max(0.0f, width - Extent(face, kMore, kMore + 3)), 0.0f, from, to, &cut);
    while (cut > from && cut[-1] == ' ') --cut;
    const std::string shown = std::string(from, cut) + kMore;
    Draw(face, colour, shown.data(), shown.data() + shown.size(), width);
    ui::Tooltip(text.c_str());
}

void SayRight(float width, Face face, const ImVec4& colour, const std::string& text) {
    const float left = width - WidthOf(face, text);
    if (left > 0.0f) {
        ImGui::Dummy({left, LineOf(face)});
        ImGui::SameLine(0.0f, 0.0f);
    }
    SayIn(std::min(width, WidthOf(face, text)), face, colour, text);
}

float Paragraph(Face face, const ImVec4& colour, const std::string& text, float width) {
    float last = 0.0f;
    const float room = ImGui::GetContentRegionAvail().x;
    width = std::max(Px(40.0f), width > 0.0f ? std::min(width, room) : room);
    ImFont* font = FaceOf(face);
    const char* at = text.data();
    const char* const end = at + text.size();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    ImGui::BeginGroup();
    while (at < end) {
        const char* line = std::find(at, end, '\n');
        const char* cut = font->CalcWordWrapPositionA(1.0f, at, line, width);
        if (cut == at) cut = std::min(at + 1, line);
        last = Extent(face, at, cut);
        Draw(face, colour, at, cut, last);
        at = cut;
        while (at < end && *at == ' ') ++at;
        if (at < end && *at == '\n') ++at;
    }
    ImGui::EndGroup();
    ImGui::PopStyleVar();
    return last;
}

bool Link(Face face, const std::string& text, bool enabled) {
    const auto& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos(), size{WidthOf(face, text), LineOf(face)};
    ImGui::BeginDisabled(!enabled);
    const bool pressed = ImGui::InvisibleButton(text.c_str(), size, ImGuiButtonFlags_EnableNav);
    const bool hovered = ImGui::IsItemHovered();
    ImGui::EndDisabled();
    ImFont* font = FaceOf(face);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImU32 ink = ImGui::GetColorU32(enabled ? t.accent_text : t.text_dim);
    const float top = at.y + std::floor((size.y - font->FontSize) * 0.5f);
    draw->AddText(font, font->FontSize, {at.x, top}, ink, text.c_str());
    if (hovered) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        const float under = top + font->FontSize - Px(1.0f);
        draw->AddRectFilled({at.x, under}, {at.x + size.x, under + Px(1.0f)}, ink);
    }
    return pressed;
}

void Mark(const ImVec4& colour, float size, Face face) {
    const float radius = size * g_scale * 0.5f, line = LineOf(face);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddCircleFilled({at.x + radius, at.y + line * 0.5f}, radius, ImGui::GetColorU32(colour));
    ImGui::Dummy({std::ceil(radius * 2.0f), line});
}

void Gap(float length) {
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    ImGui::Dummy({0.0f, Px(length)});
    ImGui::PopStyleVar();
}

void Middle(Face face, float height) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::SetCursorScreenPos({at.x, at.y + std::floor((height - LineOf(face)) * 0.5f)});
}

void At(float x, float left) {
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::SetCursorScreenPos({left + x, ImGui::GetCursorScreenPos().y});
}

void Bar(float fraction, const ImVec4& colour, float height, float width, float last, const ImVec4& last_colour) {
    const auto& t = ui::CurrentTokens();
    if (width <= 0.0f) width = ImGui::GetContentRegionAvail().x;
    const float high = Px(height), full = std::clamp(fraction, 0.0f, 1.0f) * width;
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    // The surface under it, a step towards the text
    const ImVec4 track = ui::Mix(CurrentSurfaces().card, t.text, 0.10f);
    draw->AddRectFilled(at, {at.x + width, at.y + high}, ImGui::GetColorU32(track), high * 0.5f);
    if (full > 0.0f) {
        const float end = std::max(high, full), first = std::clamp(fraction - last, 0.0f, 1.0f) * width;
        draw->AddRectFilled(at, {at.x + end, at.y + high}, ImGui::GetColorU32(last > 0.0f ? last_colour : colour), high * 0.5f);
        if (last > 0.0f && first >= 1.0f) {
            draw->PushClipRect(at, {at.x + first, at.y + high}, true);
            draw->AddRectFilled(at, {at.x + end, at.y + high}, ImGui::GetColorU32(colour), high * 0.5f);
            draw->PopClipRect();
        }
    }
    ImGui::Dummy({width, high});
}

void BeginCard(const char* id, float width, float height, ImVec2 padding) {
    const ImVec4 card = CurrentSurfaces().card, text = ui::CurrentTokens().text;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {Px(padding.x), Px(padding.y)});
    ImGui::PushStyleColor(ImGuiCol_ChildBg, card);
    // The theme's fields are made for the page; on a card they would have its tone
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ui::Mix(card, text, 0.06f));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ui::Mix(card, text, 0.09f));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ui::Mix(card, text, 0.08f));
    ImGui::BeginChild(id, {width, height},
                      ImGuiChildFlags_AlwaysUseWindowPadding | (height > 0.0f ? 0 : ImGuiChildFlags_AutoResizeY),
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
}

float EndCard() {
    const float needed = ImGui::GetCursorPosY() + ImGui::GetStyle().WindowPadding.y;
    g_heights = g_heights * 31 + static_cast<std::uint32_t>(needed);  // its height now is still that of the frame before
    ImGui::PopStyleVar();
    ImGui::EndChild();
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar();
    return needed;
}

void MakeFrame(const std::function<void()>& begin, const std::function<void()>& draw) {
    static std::uint32_t before = 0;
    for (int build = 0; build < 3; ++build) {
        g_heights = 0;
        begin();
        ImGui::NewFrame();
        draw();
        ImGui::Render();
        if (std::exchange(before, g_heights) == g_heights) break;
    }
}

std::uint32_t NumberOfPicture() {
    const ImDrawData& frame = *ImGui::GetDrawData();
    ImGuiID number = 0;
    const auto add = [&](const void* data, size_t size) { number = ImHashData(data, size, number); };
    add(&frame.DisplaySize, sizeof(frame.DisplaySize));
    add(&frame.FramebufferScale, sizeof(frame.FramebufferScale));
    for (const ImDrawList* list : frame.CmdLists) {
        add(list->VtxBuffer.Data, static_cast<size_t>(list->VtxBuffer.size_in_bytes()));
        add(list->IdxBuffer.Data, static_cast<size_t>(list->IdxBuffer.size_in_bytes()));
        for (const ImDrawCmd& command : list->CmdBuffer) {
            add(&command.ClipRect, sizeof(command.ClipRect));
            add(&command.TextureId, sizeof(command.TextureId));
        }
    }
    return number;
}

void SayOfList(const std::string& problem, bool known) {
    const auto words = core::ListWords(problem, known);
    if (words.empty()) return;
    const auto& t = ui::CurrentTokens();
    Gap(12.0f);
    if (problem.empty()) Say(Face::Body, t.text_dim, words);
    else ui::NoticeLine(words, t.caution);
}

void TitleBeside(const std::string& title, float width) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float room = ImGui::GetContentRegionAvail().x;
    ImGui::SetCursorScreenPos({at.x, at.y + std::floor((ImGui::GetFrameHeight() - LineOf(Face::Title)) * 0.5f)});
    SayIn(room - width - Px(12.0f), Face::Title, ui::CurrentTokens().text_bright, title);
    ImGui::SetCursorScreenPos({at.x + room - width, at.y});
}

void WordsBeside(const std::string& words, float width) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float room = ImGui::GetContentRegionAvail().x;
    ImGui::SetCursorScreenPos({at.x, at.y + std::floor((ImGui::GetFrameHeight() - LineOf(Face::Body)) * 0.5f)});
    Paragraph(Face::Body, ui::CurrentTokens().text, words, room - width - Px(16.0f));
    ImGui::SetCursorScreenPos({at.x + room - width, at.y});
}

bool Agreed(const char* title, const std::string& question, const char* action, bool danger) {
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {Px(8.0f), Px(8.0f)});
    const bool agreed = ui::ConfirmDialog(title, question.c_str(), action, danger) == ui::DialogResult::Primary;
    ImGui::PopStyleVar();
    return agreed;
}

bool EditLine(const char* id, std::string* text, float width, const char* hint) {
    char shown[512];
    const size_t length = std::min(text->size(), sizeof(shown) - 1);
    std::copy_n(text->data(), length, shown);
    shown[length] = '\0';
    ImGui::SetNextItemWidth(width > 0.0f ? width : ImGui::GetContentRegionAvail().x);
    const bool changed = ImGui::InputText(id, shown, sizeof(shown));
    if (changed) *text = shown;
    if (hint) ui::Tooltip(hint);
    return changed;
}

bool CheckBox(const char* label, bool* on) {
    const float inset = Px(3.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {inset, inset});
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, Px(4.0f));
    const bool changed = ImGui::Checkbox(label, on);
    ImGui::PopStyleVar(2);
    return changed;
}

float CheckBoxHeight() { return ImGui::GetFontSize() + 2.0f * Px(3.0f); }

float CheckBoxWidth(const char* label) {
    return CheckBoxHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(label).x;
}

namespace {
float g_setting_left = 0.0f, g_setting_bottom = 0.0f;
}

void BeginSetting(const char* name, const std::string& meaning, float width, float height) {
    const auto& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float room = ImGui::GetContentRegionAvail().x, words = room - width - Px(20.0f);
    ImGui::BeginGroup();
    SayIn(words, Face::Body, t.text, name);
    Paragraph(Face::Body, t.text_dim, meaning, words);
    ImGui::EndGroup();
    g_setting_left = at.x;
    g_setting_bottom = std::max(ImGui::GetCursorScreenPos().y, at.y + height);
    ImGui::SetCursorScreenPos({at.x + room - width, at.y + std::floor((g_setting_bottom - at.y - height) * 0.5f)});
}

void EndSetting() {
    ImGui::SetCursorScreenPos({g_setting_left, g_setting_bottom});
    ImGui::Dummy({0.0f, 0.0f});
}

ImVec2 SwitchSize() { return {Px(34.0f), Px(20.0f)}; }

bool Switch(const char* id, bool* on) {
    const auto& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos(), size = SwitchSize();
    const bool pressed = ImGui::InvisibleButton(id, size, ImGuiButtonFlags_EnableNav);
    if (pressed) *on = !*on;
    const bool hovered = ImGui::IsItemHovered();
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    const ImVec4 off = ui::Mix(CurrentSurfaces().card, t.text, hovered ? 0.30f : 0.24f);
    const ImVec4 ground = !*on ? off : hovered ? t.accent_hover : t.accent;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float radius = size.y * 0.5f;
    draw->AddRectFilled(at, {at.x + size.x, at.y + size.y}, ImGui::GetColorU32(ground), radius);
    draw->AddCircleFilled({*on ? at.x + size.x - radius : at.x + radius, at.y + radius}, radius - Px(3.0f), ImGui::GetColorU32(t.on_accent));
    return pressed;
}

}  // namespace cyxwiz::servernode::gui
