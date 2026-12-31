#pragma once

// CyxWiz button styles for Engine and Installer screens. Use these instead of
// ImGui::Button / ImGui::SmallButton so actions share one look: filled primary,
// bordered secondary, text link, and danger. Each returns true when clicked
// while enabled; a disabled button still shows `disabled_reason` on hover.

struct ImVec4;

namespace cyxwiz::ui {

enum class ButtonSize { Small, Regular };

bool PrimaryButton(const char* label, bool enabled = true,
                   const char* disabled_reason = nullptr,
                   ButtonSize size = ButtonSize::Regular, float width = 0.0f);
bool SecondaryButton(const char* label, bool enabled = true,
                     const char* disabled_reason = nullptr,
                     ButtonSize size = ButtonSize::Small, float width = 0.0f);
bool LinkButton(const char* label, bool enabled = true);
// A link at text height, for a figure inside a table row (LinkButton's
// padding makes the row taller than its neighbours).
bool InlineLink(const char* label);
// Toolbar action: no fill until hovered; `on` gives it the secondary fill
// (a panel that is shown, a toggle that is set). `text` (optional) colours
// the label, e.g. a green run arrow.
bool GhostButton(const char* label, bool enabled = true, const char* disabled_reason = nullptr,
                 bool on = false, ButtonSize size = ButtonSize::Small, const ImVec4* text = nullptr);
bool DangerButton(const char* label, bool enabled = true,
                  const char* disabled_reason = nullptr,
                  ButtonSize size = ButtonSize::Small);

// Pill toggle with a label in `accent_rgba` (0xAABBGGRR, as ImU32) and a
// muted count; dimmed when off. Returns true when clicked. `id` keeps the
// widget identity stable while the count text changes.
bool ToggleChip(const char* id, const char* label, const char* count, bool on,
                unsigned int accent_rgba, bool emphasise = false);
// Pill-shaped action (quick commands, recent items). `swatch` (an ImU32,
// 0 = none) draws a small colour square before the label.
bool ChipButton(const char* label, unsigned int swatch = 0);
float ChipButtonWidth(const char* label, bool swatch = false);
// What a row has, and opens to choose another: a dot in `dot`, the word (cut at
// its end when it does not fit), a chevron at the right edge.
bool PickerButton(const char* id, const char* word, unsigned int dot, bool open, float width);

// Segmented choice (one of several options side by side). Returns true when
// the selection changed; `selected` is updated. Options that do not fit the
// space left flow onto another row rather than being cut off.
// room: the width it flows within (0: the space left on the line)
bool SegmentedControl(const char* id, const char* const* labels, int count, int* selected, float room = 0.0f);
// Its width on one row
float SegmentedControlWidth(const char* const* labels, int count);

// A step of a run group (Compile, Local Debug; TOFIX178 UI-1): the label
// runs the step, the status chip after it (text tinted `tone` on a faint
// fill of it) opens the step's menu. An empty `label` draws the chip alone;
// an empty `status` draws a dot of `tone` instead of the text. Returns 1 when
// the label is clicked, 2 when the chip is, else 0. The tooltips show on
// hover of each part.
enum class StepPart { None, Label, Status };
StepPart StepButton(const char* id, const char* label, const char* status, const ImVec4& tone,
                    const char* label_tooltip, const char* status_tooltip);
float StepButtonWidth(const char* label, const char* status);

// Rounded status pill with a coloured dot (a kernel or service state).
// Returns true when clicked.
bool StatusPill(const char* id, const char* text, const ImVec4& dot);
float StatusPillWidth(const char* text);

// Width a ToggleChip will take.
float ToggleChipWidth(const char* label, const char* count);

// One of a row of filter chips where exactly one is chosen (Variable
// Explorer: All, Tables, ...): accent fill when chosen, faint fill
// otherwise, the count muted. Returns true when clicked. `label_colour`:
// the label in a colour of the caller's (a chosen name that is at fault).
bool FilterChip(const char* id, const char* label, const char* count, bool chosen, const ImVec4* label_colour = nullptr);
float FilterChipWidth(const char* label, const char* count);

// A tab of a row of jobs (Data Studio): the name, a dim caption under it, an
// accent line under the chosen one; no fill. Returns true when clicked.
bool JobTab(const char* id, const char* label, const char* caption, bool chosen);
float JobTabWidth(const char* label, const char* caption);

// A tab of a run switcher (the Training Dashboard's): a dot, the label and a
// faint second part on one line; the shown run raised, with the accent line
// under it. Returns true when clicked.
bool RunTab(const char* id, const char* label, const char* sub, const ImVec4& dot, bool active);

// Width a button will take, for sizing fixed table columns.
float ButtonWidth(const char* label, ButtonSize size);
// Height a button will take, for reserving room below a growing widget.
float ButtonHeight(ButtonSize size);
// Before the next button of a row: the same line when `label` fits, else the
// next line, so a narrow window never clips it. `link`: a LinkButton.
void NextInRow(const char* label, ButtonSize size = ButtonSize::Regular, bool link = false);

}  // namespace cyxwiz::ui
