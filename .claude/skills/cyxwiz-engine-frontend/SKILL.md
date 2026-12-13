---
name: cyxwiz-engine-frontend
description: Redesign, fix, or review CyxWiz Engine and Installer ImGui front-end screens (Preferences, panels, dialogs, installer tabs, verification/device views) so they look professional, never hide controls, and never lose information. Use whenever the user says a CyxWiz GUI screen is unprofessional, cluttered, has hidden/clipped buttons, needs a redesign, needs a mockup, or when adding a new Engine/Installer panel. Covers the inventory-first workflow, clickable mockup approval, a pure shared presentation model with unit tests, thin ImGui renderers, layout rules that avoid clipped buttons, the shared status vocabulary, and local visual verification in a test install.
---

# CyxWiz Engine Front-end

Make ImGui screens clear and complete. The owner's rules, learned on the
compute-device verification redesign (tofix119 C, 2026-09-25):

1. **Retain all information.** A redesign reorganises; it never drops a fact
   or an action. Essentials go on the surface, the rest under Details.
2. **Nothing hides.** No control may depend on widening the window.
3. **Approve before building.** Show a clickable mockup for anything bigger
   than a small fix, and build exactly what was approved.
4. **One model, many screens.** When two screens show the same facts (Engine
   and Installer), both render one tested presentation model.

## Workflow

1. **Inventory first.** Before changing a screen, list every piece of
   information and every action it shows today, with file:line and the
   struct or function each comes from. Delegate to an Explore agent for large
   files. Record the inventory in the ticket (it is the acceptance checklist)
   and note the root cause of any reported defect (for example a button that
   sets a flag with no row identity).
2. **Mockup.** Build a clickable Design artifact that uses the machine's real
   data (actual device names, results, timings). Include both states that
   matter (for example before and after a fix), a Details disclosure, and the
   in-progress state. Ask the owner to approve, or to request changes, before
   writing ImGui code.
3. **Presentation model** in `cyxwiz-engine/src/core/<screen>_presentation.{h,cpp}`:
   - Pure data in and data out: no ImGui, no globals, no backend DLL calls.
     The installer does not link `cyxwiz-backend`, so write local
     name/label helpers instead of calling backend functions.
   - Group, classify, word and recommend here, so every renderer agrees.
   - Put every inventory fact in a `details` list of key/value pairs, and
     skip empty values.
   - Add a standalone test `cyxwiz-engine/tests/test_<screen>_presentation.cpp`
     (Check/exit style, like `test_installer_verification_summary`), and
     register it in `cmake/CyxWizInstallerTargets.cmake` with links to
     `cyxwiz-backend`, `cyxwiz-runtime-bootstrap` and
     `nlohmann_json::nlohmann_json` when it pulls in snapshot code. Use the
     real machine's data as the main scenario.
4. **Thin renderers.** Build a new file per screen area (for example
   `gui/panels/toolbar_compute_devices.cpp`) instead of growing a
   2000-line dialog. Keep the existing state machinery (selection, commit
   flow, services, modals) and replace only the drawing. Register the file in
   `cyxwiz-engine/CMakeLists.txt`, and add the model `.cpp` to the engine
   list and to the installer list in `cmake/CyxWizInstallerTargets.cmake`.
5. **Wire actions to exact targets.** Every row action must carry its row
   identity through a member (`pending_route_verify_index_`,
   `backend_pack_verify_backend_`), consumed where the service starts. Scoped
   actions merge (for example `VerifyRoutes`); only an explicit "all" action
   replaces.
6. **Build and verify locally, before any CI** (see
   [release-local-e2e-before-ci] in memory):
   - Build in a clean worktree when the main tree holds another session's
     half-finished work.
   - Limit parallelism to `-m:6`; unbounded builds hit 100% CPU on the
     owner's PC.
   - Warnings count as failures.
   - Swap the binaries into the local test install (never into
     `%LOCALAPPDATA%\CyxWiz`, which is user data), launch through the
     bootstrapper, ask the owner to open the screen, and take a screenshot.
   - Check the screenshot against the inventory and the mockup, and fix what
     it shows before calling the work done.
7. **Record** the decisions, inventory and results in the ticket's progress
   log.

## Look and feel: Blender and Unreal Engine (owner 2026-11-28)

The owner's rule: the Engine's design takes the Blender and Unreal Engine
editors as its inspiration, with icons in a similar style. It applies to
every upcoming mockup and every screen built from one.

- **Surfaces.** Dark neutral surfaces in a few close tones, separated by
  tone, not by lines.
- **Density.** Compact layouts: small paddings, rows close together, and no
  oversized buttons or headings.
- **Panels.** Docked, each with a thin header strip.
- **Sections.**
  - Collapsible, as in Blender's panels.
  - Categorised details with label / value rows, as in Unreal's Details
    panel.
- **Accent.** Only for the selection, the active item and focus.
- **Icons.**
  - Small monochrome glyphs at text size, set beside their labels.
  - Toolbars are icon-first, with a tooltip on each icon.
  - One icon means one action everywhere.
  - Use the Engine's own set (`gui/icons.h` and the icon packs) in a similar
    style. Never copy Blender's or Unreal's icon files: their licences do not
    allow it.
- **Mockups.**
  - Start from a screenshot of today's screen.
  - Take every colour from the Engine theme.
  - Show this look.
  - Name which Blender or Unreal pattern a layout follows when it helps the
    owner judge it.

## Layout rules (ImGui 1.91)

Patterns with code are in
[references/imgui-layout-patterns.md](references/imgui-layout-patterns.md).

- Open dialogs at a size that fits their content (the compute-devices
  Preferences dialog uses 1000x760), and let them resize.
- Never put a strip of `SameLine` buttons in a fixed or narrow column.
  - Row actions: at most two visible buttons (the primary action plus
    Details or Hide).
  - Everything else goes in an "Actions" popup menu of `MenuItem`s.
  - Disabled items stay visible, with their reason as a hover tooltip.
- Show only the actions that apply. Hide an action that cannot apply to a
  row (for example Install on an installed pack) instead of drawing it
  disabled.
- Use tables with `SizingStretchProp` weights for text columns and one fixed
  column sized from `CalcTextSize` of the longest button labels. Wrap long
  text with `PushTextWrapPos(0.0f)`; never let a `SameLine` chain run past
  the right edge.
- Use one card per real-world object (a device, a pack):
  - Build it as a tinted child (a background one step from the window,
    no `ImGuiChildFlags_Borders`) with `ImGuiChildFlags_AutoResizeY |
    ImGuiChildFlags_AlwaysUseWindowPadding`. See "Surfaces, borders and
    scrollbars" below.
  - Put the header line first: title, a muted subtitle, then the
    recommendation and its reason.
  - Rows go below the header.
- Put Details in a full-width key/value table below the row (two pairs per
  line), or a `TreeNodeEx` in read-only screens. Track open rows in a
  `std::set<std::string>` keyed by a stable row key.
- Keep developer jargon out of the primary text: ids, runtime sets, error
  codes, probe stages and evidence ids belong under Details. Surface text
  says what happened and what to do next.
- Guard `SameLine` after conditionally drawn items (draw the SameLine only
  when the item before it was drawn).
- Always `PushID` per card and per row, keyed by stable identity, not by
  loop index.

## Surfaces, borders and scrollbars

The owner's rules (2026-10-01): "avoid too much border lines", no
"color difference in border or sliding bars", and "border lines in forms,
button should not be there, only the window border line".

- No outlines on form fields (inputs, combos, checkboxes) or buttons: the
  theme keeps `FrameBorderSize` 0 and `ChildBorderSize` 0; only windows
  keep their border. Never push `ImGuiStyleVar_FrameBorderSize` or
  `ChildBorderSize` above 0, and do not use `ImGuiChildFlags_Borders`.

- Separate areas with spacing and background tone (window, panel, raised,
  input: `ui::Tokens` bg_* steps), not outlines. No boxed rows, no border
  around every card, no separator between every group.
- Keep a line only where it means something: the active-tab indicator, the
  split between two docked areas, keyboard focus.
- Where a border must exist it uses the surface's own tone family
  (`border_soft`, a few percent off the background), never a contrasting
  colour.
- Scrollbars (and other sliding bars: splitters, sliders' tracks) blend
  with their surface: track = the surface colour, grab = a slightly lighter
  or darker tone of it, a little stronger on hover. No accent-coloured or
  high-contrast grabs.
- Mockups follow the same rules.

## Number fields: typed, never sliders

The owner's rule (2026-10-21): "the sliding input is not professional in the
engine, and it misses value". Every number a user sets is typed:

- Use `ui::NumberField` (`gui/ui_widgets.h`): an exact typed value, committed
  on Enter or when the field is left (not on every key), clamped to its range
  with the range in the hover text, and optional styled - / + steps.
- Never `ImGui::DragFloat`, `DragInt`, `SliderFloat`, `SliderInt`,
  `SliderScalar` or ImGui's own `InputFloat` step buttons in Engine GUI code.
  A redesigned screen replaces the ones it has.

## Buttons: never default ImGui style

The owner's rule: no default `ImGui::Button` or `ImGui::SmallButton` in
redesigned screens. Use the shared styles in `cyxwiz-engine/src/gui/ui_buttons.h`
(namespace `cyxwiz::ui`, also compiled into the installer):

| Style | Use for | Look |
| --- | --- | --- |
| `PrimaryButton(label)` | The one main action of a screen or dialog (Verify all, Exit and Apply, Install) | Filled brand purple (0.357, 0.239, 0.961), white text, 6 px rounding, 16x8 padding |
| `SecondaryButton(label)` | Row actions and supporting actions (Verify again, Actions, Refresh, Open Installer) | Fill one step off the window (no outline), light text, stronger fill on hover |
| `LinkButton(label)` | Disclosure and navigation (Details / Hide) | Text only in accent (0.702, 0.651, 1.0), underline plus hand cursor on hover |
| `DangerButton(label)` | Destructive or irreversible actions (Remove, Roll back) | Transparent with red text (1.0, 0.482, 0.447), dark red hover, no outline |

- Allow at most one `PrimaryButton` per screen area.
- Pass `enabled` and `disabled_reason` instead of wrapping in
  `BeginDisabled`: the button then shows the reason on hover by itself.
- Size fixed action columns with `ui::ButtonWidth(label, size)`, not
  `CalcTextSize` guesses.
- Menu items inside an Actions popup stay `ImGui::MenuItem`; the popup is
  opened by a `SecondaryButton("Actions")`.
- A style the table does not cover (for example a segmented toggle) gets a
  new function in `ui_buttons.{h,cpp}`, never inline `PushStyleColor` calls in
  a screen.

## Shared status vocabulary

Use these words, colours and icons in both Engine and Installer, and add a
legend line to screens that use them:

| Status | Colour (RGBA) | Icon |
| --- | --- | --- |
| Verified | 0.24, 0.84, 0.55 | `ICON_FA_CIRCLE_CHECK` |
| Not verified yet | 0.64, 0.69, 0.78 | `ICON_FA_CLOCK` |
| Failed | 0.96, 0.63, 0.29 | `ICON_FA_TRIANGLE_EXCLAMATION` |
| Not supported on this device | 1.00, 0.48, 0.45 | `ICON_FA_CIRCLE_XMARK` |
| Needs driver update | 0.90, 0.75, 0.29 | `ICON_FA_WRENCH` |
| Verifying... | 0.70, 0.65, 1.00 | `ICON_FA_SPINNER` |
| Recommended / badges | 0.81, 0.78, 1.00 | `ICON_FA_STAR` |

- Map a crash to "Not supported on this device".
- Map a missing driver or provider to "Needs driver update".
- Map timeouts and wrong results to "Failed".
- Check that an icon exists in `cyxwiz-engine/src/gui/icons.h` before using
  it (for example `ICON_FA_BAN` and `ICON_FA_ELLIPSIS` are not defined).

## Anti-patterns seen in this codebase

- A per-row button that sets a bare `bool` and so triggers the global action.
- Six `SmallButton`s in a 210 px table column, clipped until the window is
  widened.
- A 12-item `SameLine` status chain per row.
- The same facts rendered twice with different wording (a device list plus
  a separate "Selected Device Details" block plus a "Routes not recommended"
  list). Render them once, in the card.
- Screens reading state only at startup, with no refresh. When another
  process writes the data, poll a cheap file stamp every 2 s.
