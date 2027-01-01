// look.h - the type, the lengths and the surfaces of the node's window. Colours,
// buttons and dialogs are the Engine's (gui/ui_*.h, gui/theme.h of the Engine);
// lengths are written as the design has them and drawn for this screen's scale.
#pragma once

#include "core/node_window_presentation.h"

#include <imgui.h>

#include <cstdint>
#include <functional>
#include <string>

namespace cyxwiz::servernode::gui {

// The first four are drawn with the icons of gui/window_icons.h too
enum class Face { Body, Strong, Small, Title, Brand, Page, Head, Mono, Address, Code, Count };

// `scale`: how large this screen draws (Windows at 150%: 1.5); `density`: how many
// of its points one unit of the window has (a Retina screen: 2). The faces are
// loaded again for each of them.
void LoadFaces(float scale, float density);
void ApplyLook(bool light);  // after LoadFaces

ImFont* FaceOf(Face face);
// A length of the design on this screen, in whole points
float Px(float length);

// Where the window's parts sit
struct Surfaces {
    ImVec4 page, navigation, card;
};
Surfaces CurrentSurfaces();

ImVec4 ToneColour(core::WindowTone tone);

// Text in the height of the design's line. Say: one line. SayIn: cut at the end of
// `width`, and whole when the mouse is on it. Paragraph: lines of at most `width`
// (0: up to the edge). It returns how long its last line is.
void Say(Face face, const ImVec4& colour, const std::string& text);
void SayIn(float width, Face face, const ImVec4& colour, const std::string& text);
void SayRight(float width, Face face, const ImVec4& colour, const std::string& text);
float Paragraph(Face face, const ImVec4& colour, const std::string& text, float width = 0.0f);
// A text that does something; its line shows while the mouse is on it
bool Link(Face face, const std::string& text, bool enabled = true);
float WidthOf(Face face, const std::string& text);
float LineOf(Face face);

// A round mark in the line of `face`
void Mark(const ImVec4& colour, float size, Face face);
void Gap(float length);  // downwards
// The next line of text goes into the middle of what is `height` points high and begins here
void Middle(Face face, float height);
// The next item on this line, `x` points from `left` on the screen
void At(float x, float left);
// A bar of the whole width, or of `width` points. `last`: the end of its filled part, in `last_colour`
void Bar(float fraction, const ImVec4& colour, float height, float width = 0.0f, float last = 0.0f, const ImVec4& last_colour = {});

// A card as wide as said, and as high as what it holds or as `height` points.
// EndCard returns the height that what it holds needs.
void BeginCard(const char* id, float width, float height = 0.0f, ImVec2 padding = {20.0f, 18.0f});
float EndCard();
// Has ImGui make a frame: `begin` comes before it, `draw` fills it. A card is as high as what
// it held in the frame before, so a frame that changes that is made again before anybody
// sees it: a card that grows is not cut, and a new page does not flash with empty ones.
void MakeFrame(const std::function<void()>& begin, const std::function<void()>& draw);
// One number for how that frame looks
std::uint32_t NumberOfPicture();
// What there is to say about a list that a page shows (core::ListWords), below its title
void SayOfList(const std::string& problem, bool known);
// A card's name, in the middle of the control of `width` points that comes next, at
// the right end of the line
void TitleBeside(const std::string& title, float width);
// The same with a sentence, which takes more lines where it has to
void WordsBeside(const std::string& words, float width);

// The Engine's question before something that cannot be undone, with the distances of
// a dialog also from a page that sets its own. True once, when it was agreed to.
// `danger`: somebody loses something by it.
bool Agreed(const char* title, const std::string& question, const char* action, bool danger = true);

// A line of text to edit, `width` 0: as wide as there is room. True with every change,
// so that "Save" shows from the first letter
bool EditLine(const char* id, std::string* text, float width, const char* hint = nullptr);

// A step lower than a field, whose ImGui twin fills the whole line
bool CheckBox(const char* label, bool* on);
float CheckBoxWidth(const char* label);
float CheckBoxHeight();

// One setting of a card: its name and what it means at the left, and the cursor where
// its control of `width` by `height` points goes, at the right. EndSetting goes below it.
void BeginSetting(const char* name, const std::string& meaning, float width, float height);
void EndSetting();
bool Switch(const char* id, bool* on);
ImVec2 SwitchSize();

}  // namespace cyxwiz::servernode::gui
