#include "installer_view.h"

#include "core/addon_pack_presentation.h"
#include "core/compute_device_presentation.h"
#include "core/installer_pack_presentation.h"
#include "gui/icons.h"
#include "gui/pack_tone_colour.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

namespace cyxwiz::installer::gui {
namespace {

const ImVec4 kAccent = InstallerBrandAccent();
// Where a component card's status starts, measured from the card's right
// edge: one column for every card on the page.
constexpr float kStatusColumnFromRight = 175.0f;
constexpr ImVec4 kSuccess = ImVec4(0.25f, 0.82f, 0.56f, 1.0f);
constexpr ImVec4 kWarning = ImVec4(1.0f, 0.68f, 0.28f, 1.0f);
constexpr ImVec4 kDanger = ImVec4(1.0f, 0.38f, 0.43f, 1.0f);

const char *BackendName(std::string_view backend) {
  if (backend == "cpu")
    return "CPU Engine";
  if (backend == "cuda")
    return "NVIDIA CUDA";
  if (backend == "opencl")
    return "OpenCL";
  if (backend == "oneapi")
    return "Intel oneAPI";
  return "Unavailable package";
}

const char *BackendIcon(std::string_view backend) {
  if (backend == "cpu")
    return ICON_FA_MICROCHIP;
  if (backend == "cuda")
    return ICON_FA_BOLT;
  if (backend == "opencl")
    return ICON_FA_LAYER_GROUP;
  if (backend == "oneapi")
    return ICON_FA_CUBES;
  return ICON_FA_SERVER;
}

const char *BackendDescription(std::string_view backend) {
  if (backend == "cpu") {
    return "Required CyxWiz Engine and ArrayFire CPU runtime.";
  }
  if (backend == "cuda") {
    return "Accelerated execution for supported NVIDIA GPUs.";
  }
  if (backend == "opencl") {
    return "Portable acceleration through a compatible OpenCL provider.";
  }
  if (backend == "oneapi") {
    return "Qualified Intel GPU and accelerator execution.";
  }
  return "Optional signed compute package.";
}

std::string Join(const std::vector<std::string> &values) {
  if (values.empty())
    return "No external provider requirement";
  std::string result;
  for (const auto &value : values) {
    if (!result.empty())
      result += ", ";
    result += value;
  }
  return result;
}

std::vector<std::string>
SelectedPackIds(const std::set<std::string> &selected) {
  return {selected.begin(), selected.end()};
}

// The packs the user ticked. Ticks belong to the Custom profile; the others
// install what they name.
std::set<std::string> TickedPackIds(const InstallerViewState &state) {
  return state.choice == BackendPackInstallChoice::Custom
             ? state.custom_selection
             : std::set<std::string>{};
}

bool IsAddOn(const BackendPackManagerRecord &record) {
  return record.pack_kind == BackendPackRecordKind::Plugin;
}

// What a summary or list calls a record: an add-on's own name, else the
// compute backend's.
std::string RecordName(const BackendPackManagerRecord &record,
                       const std::vector<BackendPackManagerRecord> &records) {
  return IsAddOn(record) ? AddOnWordsFor(records, record.plugin_id).title
                         : std::string(BackendName(record.backend));
}

const char *RecordIcon(const BackendPackManagerRecord &record) {
  return IsAddOn(record) ? ICON_FA_CUBE : BackendIcon(record.backend);
}

// Scrolls the page to the card about to be drawn when it is the requested
// component. Cards size themselves on their first frames, so the scroll is
// applied over a few frames before the request ends.
void ScrollToFocusedCard(InstallerViewState &state, const std::string &pack_id,
                         const std::string &installed_pack_id,
                         const std::string &plugin_id = {}) {
  constexpr int kFocusFrames = 4;
  const auto &focus = state.focus_pack_id;
  if (focus.empty() || (focus != pack_id && focus != installed_pack_id &&
                        (plugin_id.empty() || focus != plugin_id))) {
    return;
  }
  ImGui::SetScrollHereY(0.1f);
  if (++state.focus_frames >= kFocusFrames) {
    state.focus_pack_id.clear();
    state.focus_frames = 0;
  }
}

// Ticking a component moves to the Custom profile. It starts from what the
// current profile installs, so a recommended pack is not dropped silently; one
// that cannot be installed has no box to take it back and stays out.
void EnterCustomSelection(InstallerViewState &state,
                          const InstallerCatalogState &catalog) {
  if (state.choice == BackendPackInstallChoice::Custom)
    return;
  const auto current =
      ResolveBackendPackInstallerSelection(state.choice, catalog.records);
  state.custom_selection.insert(current.pack_ids.begin(),
                                current.pack_ids.end());
  state.custom_selection =
      StandingTicks(catalog.records, state.custom_selection, catalog.mode);
  state.choice = BackendPackInstallChoice::Custom;
}

// A component card's checkbox, the same on compute and add-on cards. The
// theme's field fill is a step off the canvas, about the card's own tone, so
// the box takes the button fills of the card (theme tokens) and reads as a
// box. One that cannot change keeps its whole box and shows its mark in the
// muted text colour instead of fading out. One that another add-on holds
// (held) fades as a whole, its mark in its own colour: it is selected, and
// another box decides it.
bool CardCheckbox(bool *value, bool enabled, bool held = false) {
  const auto &t = cyxwiz::ui::CurrentTokens();
  ImVec4 fill, hover, active;
  cyxwiz::ui::ButtonFills(ImGui::GetStyleColorVec4(ImGuiCol_ChildBg), &fill,
                          &hover, &active);
  ImGui::PushStyleColor(ImGuiCol_FrameBg, fill);
  ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, enabled ? hover : fill);
  ImGui::PushStyleColor(ImGuiCol_FrameBgActive, enabled ? active : fill);
  const bool muted = !enabled && !held;
  if (muted)
    ImGui::PushStyleColor(ImGuiCol_CheckMark, t.text_dim);
  ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha,
                      held ? ImGui::GetStyle().DisabledAlpha : 1.0f);
  ImGui::BeginDisabled(!enabled);
  const bool changed = ImGui::Checkbox("##selected", value);
  ImGui::EndDisabled();
  ImGui::PopStyleVar();
  ImGui::PopStyleColor(muted ? 4 : 3);
  return changed;
}

void CenteredDisabledWrappedText(const char *text, float wrap_width,
                                 float area_width) {
  if (!text || *text == '\0')
    return;
  ImGui::PushStyleColor(ImGuiCol_Text,
                        ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
  const char *line_start = text;
  while (*line_start != '\0') {
    while (*line_start == ' ')
      ++line_start;
    if (*line_start == '\0')
      break;

    const char *line_end = line_start;
    const char *scan = line_start;
    while (*scan != '\0') {
      const char *word_end = scan;
      while (*word_end != '\0' && *word_end != ' ')
        ++word_end;
      const float candidate_width =
          ImGui::CalcTextSize(line_start, word_end).x;
      if (line_end != line_start && candidate_width > wrap_width)
        break;
      line_end = word_end;
      scan = word_end;
      while (*scan == ' ')
        ++scan;
    }

    const float line_width = ImGui::CalcTextSize(line_start, line_end).x;
    ImGui::SetCursorPosX(std::max(ImGui::GetStyle().WindowPadding.x,
                                  (area_width - line_width) * 0.5f));
    ImGui::TextUnformatted(line_start, line_end);
    line_start = line_end;
  }
  ImGui::PopStyleColor();
}

bool WorkloadCard(const char *id, const char *icon, const char *title,
                  const char *description, bool selected, bool enabled,
                  const ImVec2 &size) {
  ImGui::PushID(id);
  ImGui::PushStyleColor(ImGuiCol_ChildBg,
                        selected ? ImVec4(0.19f, 0.15f, 0.32f, 1.0f)
                                 : ImVec4(0.055f, 0.115f, 0.19f, 1.0f));
  ImGui::BeginChild("card", size, ImGuiChildFlags_None,
                    ImGuiWindowFlags_NoScrollbar |
                        ImGuiWindowFlags_NoScrollWithMouse);
  ImGui::BeginDisabled(!enabled);
  ImGui::Dummy(ImVec2(0.0f, 12.0f));
  const auto &style = ImGui::GetStyle();
  const float heading_width = ImGui::CalcTextSize(icon).x +
                              style.ItemInnerSpacing.x +
                              ImGui::CalcTextSize(title).x;
  ImGui::SetCursorPosX(std::max(style.WindowPadding.x,
                                (size.x - heading_width) * 0.5f));
  ImGui::TextColored(
      selected ? kAccent : ImGui::GetStyleColorVec4(ImGuiCol_Text), "%s", icon);
  ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
  ImGui::TextUnformatted(title);
  ImGui::Dummy(ImVec2(0.0f, 8.0f));
  const float description_width = std::max(1.0f, size.x - 38.0f);
  CenteredDisabledWrappedText(description, description_width, size.x);
  const bool clicked = enabled && ImGui::IsWindowHovered() &&
                       ImGui::IsMouseClicked(ImGuiMouseButton_Left);
  ImGui::EndDisabled();
  ImGui::EndChild();
  ImGui::PopStyleColor();
  ImGui::PopID();
  return clicked;
}

void RenderWorkloads(InstallerViewState &state,
                     const InstallerCatalogState &catalog,
                     bool operation_running) {
  ImGui::Text("Choose an installation profile");
  ImGui::TextDisabled("The CPU Engine is always included. Optional backends "
                      "are activated only after local verification.");
  ImGui::Dummy(ImVec2(0.0f, 12.0f));

  constexpr float kWorkloadGutter = 14.0f;
  constexpr float kCardGap = 14.0f;
  const float available_width = ImGui::GetContentRegionAvail().x;
  const float card_width = std::clamp(
      (available_width - kWorkloadGutter * 2.0f - kCardGap) / 2.0f, 220.0f,
      310.0f);
  const float row_width = card_width * 2.0f + kCardGap;
  const ImVec2 size(card_width, 128.0f);
  ImGui::SetCursorPosX(
      ImGui::GetCursorPosX() +
      std::max(kWorkloadGutter, (available_width - row_width) * 0.5f));
  if (WorkloadCard("recommended", ICON_FA_GAUGE_HIGH, "Recommended",
                   "Best comparable verified configuration, or CPU when no "
                   "optional route qualifies.",
                   state.choice == BackendPackInstallChoice::Recommended,
                   !operation_running, size)) {
    state.choice = BackendPackInstallChoice::Recommended;
  }
  ImGui::SameLine(0.0f, kCardGap);
  if (WorkloadCard(
          "cpu", ICON_FA_MICROCHIP, "CPU only",
          "Smallest reliable installation for every supported machine.",
          state.choice == BackendPackInstallChoice::CpuOnly, !operation_running,
          size)) {
    state.choice = BackendPackInstallChoice::CpuOnly;
  }
  ImGui::Dummy(ImVec2(0.0f, 14.0f));
  ImGui::Text("What will be installed");
  // The user's ticks with the add-ons those need, and the add-ons a CPU Engine
  // update reinstalls in any profile, as the plan has them.
  const auto selected = ResolveEffectiveSelection(
      catalog.records, TickedPackIds(state), catalog.mode);
  for (const auto &record : catalog.records) {
    const bool included =
        record.backend == "cpu" ||
        (state.choice == BackendPackInstallChoice::Recommended &&
         IsBackendPackRecommended(record)) ||
        selected.Find(record.pack_id) != nullptr;
    if (!included)
      continue;
    if (IsAddOn(record)) {
      ImGui::BulletText("%s %s  Add-on", RecordIcon(record),
                        RecordName(record, catalog.records).c_str());
      continue;
    }
    const auto presentation = BuildInstallerPackPresentation(record);
    ImGui::BulletText("%s %s  %s", BackendIcon(record.backend),
                      BackendName(record.backend),
                      presentation.status.c_str());
  }
}

// One add-on card (the approved Components design): checkbox, icon, name and
// status; then description, facts, what happens next, licences, and the
// uninstall action when installed. Height follows the content.
void RenderAddOnCard(InstallerViewState &state,
                     const InstallerCatalogState &catalog,
                     const AddOnCardView &card, bool operation_running) {
  const auto &t = cyxwiz::ui::CurrentTokens();
  const auto &style = ImGui::GetStyle();
  ScrollToFocusedCard(state, card.pack_id, card.installed_pack_id, card.key);
  ImGui::PushID(card.key.c_str());
  ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
  ImGui::BeginChild("addon", ImVec2(0.0f, 0.0f),
                    ImGuiChildFlags_AutoResizeY |
                        ImGuiChildFlags_AlwaysUseWindowPadding,
                    ImGuiWindowFlags_NoScrollbar);
  bool checked = card.checked;
  // Only the user's own ticks are stored: what they bring along follows them.
  if (CardCheckbox(&checked, card.can_select && !operation_running,
                   card.held)) {
    EnterCustomSelection(state, catalog);
    if (checked)
      state.custom_selection.insert(card.pack_id);
    else
      state.custom_selection.erase(card.pack_id);
  }
  const float indent = ImGui::GetItemRectSize().x + style.ItemSpacing.x;
  cyxwiz::ui::Tooltip(card.box_tooltip.c_str());
  ImGui::SameLine();
  ImGui::TextColored(t.accent_text, "%s", ICON_FA_CUBE);
  ImGui::SameLine();
  ImGui::TextUnformatted(card.title.c_str());
  // The status sits in the page's status column, never over the name; a
  // longer status ends at the card's right edge instead of running past it.
  ImGui::SameLine();
  const float status_width = ImGui::CalcTextSize(card.status_text.c_str()).x;
  ImGui::SetCursorPosX(std::max(
      ImGui::GetCursorPosX(),
      std::min(ImGui::GetWindowWidth() - kStatusColumnFromRight,
               ImGui::GetWindowWidth() - style.WindowPadding.x - status_width)));
  ImGui::TextColored(cyxwiz::ui::PackToneColour(card.tone), "%s",
                     card.status_text.c_str());

  ImGui::Indent(indent);
  ImGui::PushTextWrapPos(0.0f);
  if (card.status != AddOnCardStatus::NotPublished)
    ImGui::TextDisabled("%s", card.description.c_str());
  if (!card.facts.empty())
    ImGui::TextDisabled("%s", card.facts.c_str());
  for (const auto *note : {&card.held_note, &card.needs_note}) {
    if (!note->empty())
      ImGui::TextColored(t.accent_text, "%s", note->c_str());
  }
  if (!card.explanation.empty()) {
    const bool warn = card.status == AddOnCardStatus::NeedsEngineUpdate ||
                      card.status == AddOnCardStatus::NeedsReinstall ||
                      card.status == AddOnCardStatus::UpdateBlocked ||
                      card.status == AddOnCardStatus::Damaged;
    if (warn)
      ImGui::PushStyleColor(ImGuiCol_Text, t.warning);
    ImGui::TextUnformatted(card.explanation.c_str());
    if (warn)
      ImGui::PopStyleColor();
  }
  // Why the checkbox cannot change, on the card rather than in a tooltip.
  if (!card.can_select && !card.select_disabled_reason.empty())
    ImGui::TextDisabled("%s", card.select_disabled_reason.c_str());
  if (!card.licence.empty())
    ImGui::TextDisabled("%s", card.licence.c_str());
  if (!card.action_hint.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, t.warning);
    ImGui::TextUnformatted(card.action_hint.c_str());
    ImGui::PopStyleColor();
  }
  if (!card.error.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, t.error);
    ImGui::TextUnformatted(card.error.c_str());
    ImGui::PopStyleColor();
  }
  if (!card.files_note.empty())
    ImGui::TextDisabled("%s", card.files_note.c_str());
  ImGui::PopTextWrapPos();
  if (card.can_uninstall) {
    if (cyxwiz::ui::DangerButton("Uninstall add-on", !operation_running,
                                 "Wait for the current change to finish",
                                 cyxwiz::ui::ButtonSize::Regular)) {
      state.pending_pack_removal_id = card.installed_pack_id;
      state.pack_removal_confirmation_requested = true;
    }
    if (!operation_running)
      cyxwiz::ui::Tooltip(card.uninstall_note.c_str());
  }
  ImGui::Unindent(indent);
  ImGui::EndChild();
  ImGui::PopStyleColor();
  ImGui::PopID();
}

void RenderAddOns(InstallerViewState &state,
                  const InstallerCatalogState &catalog,
                  bool operation_running) {
  const auto cards =
      BuildAddOnCards(catalog.records, TickedPackIds(state),
                      AddOnCardContext::Installer, catalog.mode);
  if (cards.empty())
    return;
  ImGui::Dummy(ImVec2(0.0f, 4.0f));
  ImGui::TextUnformatted("Add-ons");
  ImGui::SameLine();
  ImGui::TextDisabled("Optional features. They need no device check.");
  for (const auto &card : cards) {
    RenderAddOnCard(state, catalog, card, operation_running);
  }
}

void RenderComponents(InstallerViewState &state,
                      const InstallerCatalogState &catalog,
                      bool operation_running) {
  ImGui::Text("Individual components");
  ImGui::TextDisabled("Availability comes from the verified catalog. Driver "
                      "presence is confirmed during qualification.");
  ImGui::Spacing();

  if (catalog.records.empty()) {
    ImGui::TextColored(kWarning, "%s No components are available",
                       ICON_FA_TRIANGLE_EXCLAMATION);
    ImGui::TextWrapped("%s", catalog.message.c_str());
    return;
  }

  for (const auto &record : catalog.records) {
    if (IsAddOn(record))
      continue;
    ScrollToFocusedCard(state, record.pack_id, record.installed_pack_id);
    ImGui::PushID(record.pack_id.c_str());
    ImGui::PushStyleColor(ImGuiCol_ChildBg,
                          ImVec4(0.055f, 0.115f, 0.19f, 1.0f));
    const float component_height = record.backend == "cuda"
                                       ? (record.installed ? 222.0f : 184.0f)
                                       : (record.installed ? 192.0f : 154.0f);
    ImGui::BeginChild("component", ImVec2(0.0f, component_height),
                      ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    const bool selectable = IsBackendPackSelectableForInstaller(record);
    const auto presentation = BuildInstallerPackPresentation(record);
    bool selected = record.backend == "cpu" ||
                    (record.installed && !record.update_available) ||
                    state.custom_selection.contains(record.pack_id);
    const bool can_select = selectable &&
                            (!record.installed || record.update_available);
    if (CardCheckbox(&selected, can_select && !operation_running)) {
      EnterCustomSelection(state, catalog);
      if (selected)
        state.custom_selection.insert(record.pack_id);
      else
        state.custom_selection.erase(record.pack_id);
    }
    ImGui::SameLine();
    ImGui::TextColored(kAccent, "%s", BackendIcon(record.backend));
    ImGui::SameLine();
    ImGui::TextUnformatted(BackendName(record.backend));
    if (record.backend == "cpu") {
      ImGui::SameLine();
      ImGui::TextDisabled("Required");
    }
    if (IsBackendPackRecommended(record)) {
      ImGui::SameLine();
      ImGui::TextColored(kSuccess, "Recommended");
    }
    ImGui::SameLine(ImGui::GetWindowWidth() - kStatusColumnFromRight);
    ImGui::TextColored(cyxwiz::ui::PackToneColour(presentation.tone), "%s",
                       presentation.status.c_str());
    ImGui::Indent(29.0f);
    ImGui::TextDisabled("%s", BackendDescription(record.backend));
    const auto size = FormatBackendPackByteSize(record.download_size_bytes);
    const auto providers = Join(record.provider_requirements);
    ImGui::TextDisabled("Version %s  |  %s  |  Requires: %s",
                        record.package_version.empty()
                            ? "unavailable"
                            : record.package_version.c_str(),
                        size.c_str(), providers.c_str());
    ImGui::TextWrapped("%s", presentation.explanation.c_str());
    if (record.backend == "cuda" &&
        !catalog.cuda_prerequisite.message.empty()) {
      ImGui::PushStyleColor(
          ImGuiCol_Text,
          catalog.cuda_prerequisite.device_available ? kSuccess : kWarning);
      ImGui::TextWrapped("%s", catalog.cuda_prerequisite.message.c_str());
      ImGui::PopStyleColor();
    }
    if (!presentation.action.empty()) {
      ImGui::PushStyleColor(ImGuiCol_Text, kWarning);
      ImGui::TextWrapped("%s", presentation.action.c_str());
      ImGui::PopStyleColor();
    }
    if (!record.delivery_metadata_error.empty()) {
      ImGui::TextColored(kDanger, "%s", record.delivery_metadata_error.c_str());
    }
    if (record.installed && record.backend != "cpu" &&
        !record.update_available) {
      if (cyxwiz::ui::DangerButton(ICON_FA_TRASH " Uninstall component",
                                   !operation_running,
                                   "Wait for the current change to finish",
                                   cyxwiz::ui::ButtonSize::Regular)) {
        state.pending_pack_removal_id = record.installed_pack_id;
        state.pack_removal_confirmation_requested = true;
      }
    } else if (record.update_available) {
      // The CPU Engine update the plan applies needs no selection.
      const bool included =
          FindBaseUpdate(catalog.records, catalog.mode) == &record;
      ImGui::TextColored(
          cyxwiz::ui::CurrentTokens().warning, "%s",
          included
              ? "This update is included; Review & update installs it."
              : "Select this component to review and install its signed update.");
    }
    ImGui::Unindent(29.0f);
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopID();
  }

  for (const std::string_view backend : {"cuda", "opencl", "oneapi"}) {
    const bool published = std::any_of(
        catalog.records.begin(), catalog.records.end(),
        [&](const BackendPackManagerRecord &record) {
          return record.backend == backend;
        });
    if (published)
      continue;
    ImGui::PushID(backend.data());
    ImGui::PushStyleColor(ImGuiCol_ChildBg,
                          ImVec4(0.055f, 0.115f, 0.19f, 1.0f));
    const float component_height =
        backend == "cuda" ? 166.0f : 126.0f;
    ImGui::BeginChild("component-unavailable",
                      ImVec2(0.0f, component_height),
                      ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    bool selected = false;
    CardCheckbox(&selected, false);
    ImGui::SameLine();
    ImGui::TextColored(kAccent, "%s", BackendIcon(backend));
    ImGui::SameLine();
    ImGui::TextUnformatted(BackendName(backend));
    ImGui::SameLine(ImGui::GetWindowWidth() - kStatusColumnFromRight);
    ImGui::TextColored(kWarning, "Not published");
    ImGui::Indent(29.0f);
    ImGui::TextDisabled("%s", BackendDescription(backend));
    ImGui::TextWrapped(
        "No signed %s package is published for this platform and release.",
        BackendName(backend));
    if (backend == "cuda" &&
        !catalog.cuda_prerequisite.message.empty()) {
      ImGui::PushStyleColor(
          ImGuiCol_Text,
          catalog.cuda_prerequisite.device_available ? kSuccess : kWarning);
      ImGui::TextWrapped("%s", catalog.cuda_prerequisite.message.c_str());
      ImGui::PopStyleColor();
    }
    ImGui::Unindent(29.0f);
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopID();
  }

  RenderAddOns(state, catalog, operation_running);
}

void RenderPackRemovalConfirmation(InstallerViewState &state,
                                   const InstallerCatalogState &catalog,
                                   bool operation_running,
                                   InstallerViewAction &action) {
  // One popup for compute components and add-ons; the title after ### is
  // its fixed identity, the words follow the pack.
  constexpr const char *kPopupId = "###pack-removal";
  if (state.pack_removal_confirmation_requested) {
    ImGui::OpenPopup(kPopupId);
    state.pack_removal_confirmation_requested = false;
  }
  // The words are worked out only while they are shown.
  if (!ImGui::IsPopupOpen(kPopupId))
    return;
  const auto wording =
      BuildPackRemovalWording(catalog.records, state.pending_pack_removal_id);
  const std::string title = wording.title + kPopupId;
  ImGui::SetNextWindowSize(ImVec2(520.0f, 0.0f), ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(title.c_str(), nullptr,
                              ImGuiWindowFlags_AlwaysAutoResize)) {
    return;
  }
  ImGui::TextWrapped("%s", wording.body.c_str());
  ImGui::Spacing();
  const bool together = wording.subjects.size() > 1;
  for (const auto &subject : wording.subjects) {
    if (!together) {
      ImGui::TextDisabled("%s", subject.name.c_str());
      continue;
    }
    ImGui::BulletText("%s", subject.name.c_str());
    if (!subject.needs.empty()) {
      ImGui::SameLine();
      ImGui::TextColored(cyxwiz::ui::CurrentTokens().accent_text, "%s",
                         subject.needs.c_str());
    }
  }
  ImGui::Spacing();
  if (!wording.reassurance.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, cyxwiz::ui::CurrentTokens().text_dim);
    ImGui::TextWrapped("%s", wording.reassurance.c_str());
    ImGui::PopStyleColor();
    ImGui::Spacing();
  }
  const auto confirm = [&] {
    const bool can_remove =
        !operation_running && !state.pending_pack_removal_id.empty();
    if (!cyxwiz::ui::DangerButton(wording.confirm.c_str(), can_remove,
                                  "Wait for the current change to finish",
                                  cyxwiz::ui::ButtonSize::Regular))
      return;
    action.kind = InstallerViewActionKind::ApplyPlan;
    action.plan =
        BuildPackRemovalPlan(catalog.records, state.pending_pack_removal_id);
    // What is uninstalled is not ticked any more, in any version.
    for (const auto &pack_id : action.plan.remove_pack_ids) {
      state.custom_selection.erase(pack_id);
      for (const auto &record : catalog.records) {
        if (record.installed_pack_id == pack_id)
          state.custom_selection.erase(record.pack_id);
      }
    }
    state.choice = BackendPackInstallChoice::Custom;
    state.pending_pack_removal_id.clear();
    ImGui::CloseCurrentPopup();
  };
  const auto keep = [&] {
    if (cyxwiz::ui::SecondaryButton(wording.keep.c_str(), true, nullptr,
                                    cyxwiz::ui::ButtonSize::Regular)) {
      state.pending_pack_removal_id.clear();
      ImGui::CloseCurrentPopup();
    }
  };
  if (together) {
    // Several go: the way back comes first, both at the right edge.
    constexpr auto kSize = cyxwiz::ui::ButtonSize::Regular;
    const float width =
        cyxwiz::ui::ButtonWidth(wording.keep.c_str(), kSize) +
        ImGui::GetStyle().ItemSpacing.x +
        cyxwiz::ui::ButtonWidth(wording.confirm.c_str(), kSize);
    ImGui::SetCursorPosX(
        ImGui::GetCursorPosX() +
        std::max(0.0f, ImGui::GetContentRegionAvail().x - width));
    keep();
    ImGui::SameLine();
    confirm();
  } else {
    confirm();
    ImGui::SameLine();
    keep();
  }
  ImGui::EndPopup();
}

void RenderLocation(InstallerViewState &state,
                    const InstallerCatalogState &catalog,
                    const CyxWizInstallLocation &install_location,
                    bool operation_running, InstallerViewAction &action) {
  ImGui::Text("Installation location");
  ImGui::TextDisabled("CyxWiz uses versioned runtimes and never modifies the "
                      "global loader path.");
  ImGui::Spacing();
  if (catalog.mode == CyxWizInstallerMode::FreshInstall) {
    const bool can_browse = InstallFolderPickerAvailable();
    ImGui::SetNextItemWidth(can_browse ? -120.0f : -1.0f);
    ImGui::BeginDisabled(operation_running);
    if (ImGui::InputText("##install-location", state.install_path_text.data(),
                         state.install_path_text.size())) {
      state.install_location_dirty = true;
    }
    // A typed or pasted path is used when the field is left (Enter, Tab or a
    // click elsewhere); Browse... uses the picked folder at once.
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      action.kind = InstallerViewActionKind::UseInstallLocation;
      action.install_root = ParseInstallLocationText(state.install_path_text.data());
      action.scope = state.install_scope;
    }
    if (can_browse) {
      ImGui::SameLine();
      if (ImGui::Button("Browse...")) {
        const auto start = ParseInstallLocationText(state.install_path_text.data());
        if (const auto picked = PickInstallFolder(start)) {
          // An empty folder (or one named CyxWiz) is used as it is; any other
          // gets its own CyxWiz folder, since removal deletes the whole root.
          std::error_code empty_error;
          const bool own = picked->filename() == "CyxWiz" ||
                           std::filesystem::is_empty(*picked, empty_error);
          const auto root = own ? *picked : *picked / "CyxWiz";
          const auto value = root.u8string();
          if (value.size() < state.install_path_text.size()) {
            state.install_path_text.fill('\0');
            std::memcpy(state.install_path_text.data(), value.data(), value.size());
          }
          action.kind = InstallerViewActionKind::UseInstallLocation;
          action.install_root = root;
          action.scope = state.install_scope;
        }
      }
    }
    ImGui::EndDisabled();

    int scope = static_cast<int>(state.install_scope);
    ImGui::BeginDisabled(operation_running);
    ImGui::RadioButton("Install for me", &scope, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Install for all users", &scope, 1);
    ImGui::EndDisabled();
    const auto next_scope = static_cast<CyxWizInstallScope>(scope);
    if (next_scope != state.install_scope) {
      state.install_scope = next_scope;
      const auto default_root = DefaultCyxWizInstallRoot(next_scope);
      const auto value = default_root.u8string();
      if (value.size() < state.install_path_text.size()) {
        state.install_path_text.fill('\0');
        std::memcpy(state.install_path_text.data(), value.data(), value.size());
      }
      state.install_location_dirty = true;
      state.install_location_message =
          next_scope == CyxWizInstallScope::AllUsers
              ? "System-wide installation requires platform authorization"
              : "Current-user installation is the recommended least-privilege "
                "choice";
      action.kind = InstallerViewActionKind::UseInstallLocation;
      action.install_root = default_root;
      action.scope = next_scope;
    }
  } else {
    const auto value = install_location.install_root.u8string();
    ImGui::TextUnformatted(reinterpret_cast<const char *>(value.c_str()));
    ImGui::TextDisabled(
        "The location remains fixed while modifying this installation.");
  }
  ImGui::Spacing();
  ImGui::TextColored(state.install_location_dirty ? kWarning : kSuccess,
                     "%s %s",
                     state.install_location_dirty ? ICON_FA_TRIANGLE_EXCLAMATION
                                                  : ICON_FA_CIRCLE_CHECK,
                     state.install_location_message.c_str());
}

ImVec4 RouteStatusColor(ComputeRouteStatus status) {
  switch (status) {
  case ComputeRouteStatus::Verified:
    return kSuccess;
  case ComputeRouteStatus::Failed:
    return kWarning;
  case ComputeRouteStatus::NotSupported:
    return kDanger;
  case ComputeRouteStatus::NeedsDriverUpdate:
    return ImVec4(0.90f, 0.75f, 0.29f, 1.0f);
  default:
    return ImVec4(0.64f, 0.69f, 0.78f, 1.0f);
  }
}

const char *RouteStatusIcon(ComputeRouteStatus status) {
  switch (status) {
  case ComputeRouteStatus::Verified:
    return ICON_FA_CIRCLE_CHECK;
  case ComputeRouteStatus::Failed:
    return ICON_FA_TRIANGLE_EXCLAMATION;
  case ComputeRouteStatus::NotSupported:
    return ICON_FA_CIRCLE_XMARK;
  case ComputeRouteStatus::NeedsDriverUpdate:
    return ICON_FA_WRENCH;
  default:
    return ICON_FA_CLOCK;
  }
}

// A GPU route's provider line, as in the Engine: "GPU provider", the name,
// the state, and what it runs or what failed with the fix.
void RenderProviderLine(const ComputeProviderView &provider) {
  const ImVec4 colour = RouteStatusColor(provider.status);
  ImGui::TextColored(colour, "%s", RouteStatusIcon(provider.status));
  ImGui::SameLine();
  ImGui::BeginGroup();
  ImGui::PushTextWrapPos(0.0f);
  ImGui::TextDisabled("GPU provider");
  ImGui::SameLine();
  ImGui::TextUnformatted(provider.name.c_str());
  const std::string state = "\xC2\xB7 " + provider.state_text;
  // The separator dot only joins the state to the name on one line
  ImGui::SameLine();
  const bool joined =
      ImGui::GetContentRegionAvail().x >= ImGui::CalcTextSize(state.c_str()).x;
  if (!joined)
    ImGui::NewLine();
  ImGui::TextColored(colour, "%s",
                     joined ? state.c_str() : provider.state_text.c_str());
  if (!provider.text.empty())
    ImGui::TextDisabled("%s", provider.text.c_str());
  ImGui::PopTextWrapPos();
  ImGui::EndGroup();
}

// Under Details: the provider's module, then one line per check.
void RenderProviderDetails(const ComputeProviderView &provider) {
  ImGui::Spacing();
  ImGui::Text("GPU provider");
  for (const auto &detail : provider.details) {
    ImGui::TextDisabled("%s:", detail.first.c_str());
    ImGui::SameLine();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(detail.second.c_str());
    ImGui::PopTextWrapPos();
  }
  if (!provider.checks.empty() &&
      ImGui::BeginTable("checks", 4, ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("what", ImGuiTableColumnFlags_WidthStretch, 1.6f);
    ImGui::TableSetupColumn("check", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("difference", ImGuiTableColumnFlags_WidthStretch,
                            1.2f);
    ImGui::TableSetupColumn("time", ImGuiTableColumnFlags_WidthStretch, 0.7f);
    ImGui::TableNextRow();
    for (const char *heading : {"What it runs", "Check",
                                "Largest difference from ArrayFire",
                                "Check time"}) {
      ImGui::TableNextColumn();
      ImGui::PushTextWrapPos(0.0f);
      ImGui::TextDisabled("%s", heading);
      ImGui::PopTextWrapPos();
    }
    for (const auto &check : provider.checks) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::PushTextWrapPos(0.0f);
      ImGui::TextUnformatted(check.what.c_str());
      ImGui::TableNextColumn();
      ImGui::TextColored(RouteStatusColor(check.status), "%s",
                         check.result.c_str());
      ImGui::PopTextWrapPos();
      if (!check.detail.empty() && ImGui::IsItemHovered())
        ImGui::SetTooltip("%s", check.detail.c_str());
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(check.largest_difference.c_str());
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(check.check_time.c_str());
    }
    ImGui::EndTable();
  }
  if (!provider.checks_note.empty()) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", provider.checks_note.c_str());
    ImGui::PopTextWrapPos();
  }
}

// Same device cards and wording as CyxWiz Engine > Preferences > Compute
// devices (shared presentation model); read-only because verification runs
// in the Engine.
void RenderVerificationSummary(const InstallerVerificationSummary &summary) {
  if (!summary.evidence_available)
    return;
  ImGui::Text("Verification results");
  ImGui::PushTextWrapPos(0.0f);
  ImGui::TextUnformatted(summary.headline.c_str());
  ImGui::TextDisabled("%s", summary.performance_message.c_str());
  ImGui::TextDisabled("Results come from CyxWiz Engine and update automatically "
                      "when it finishes verifying. A route trains only after it "
                      "is verified on this machine.");
  ImGui::PopTextWrapPos();
  if (!summary.evidence_matches_runtime || summary.records.empty())
    return;

  RouteQualificationSnapshot evidence;
  evidence.routes = summary.records;
  evidence.captured_at = summary.captured_at;
  auto inputs = ComputeRouteInputsFromEvidence(evidence);
  for (auto &input : inputs) {
    for (const auto &route : summary.routes) {
      if (route.type == input.type && route.device_id == input.device_id) {
        input.pack_active = route.active;
        break;
      }
    }
  }
  std::optional<ComputeFastestRoute> fastest;
  for (const auto &route : summary.routes) {
    if (route.best_measured) {
      fastest = ComputeFastestRoute{route.type, route.device_id,
                                    route.benchmark_median_iteration_ms};
    }
  }
  const auto cards = BuildComputeDeviceCards(inputs, fastest);
  ImGui::Spacing();
  for (const auto &card : cards) {
    ImGui::PushID(card.key.c_str());
    // The installer theme turns child borders off; device cards keep one so
    // each device reads as its own panel, as in Engine Preferences.
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.115f, 0.19f, 1.0f));
    ImGui::BeginChild("card", ImVec2(0.0f, 0.0f),
                      ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY |
                          ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::Text("%s", card.title.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("%s", card.subtitle.c_str());
    if (!card.recommended_route.empty()) {
      ImGui::TextColored(kAccent, "%s Recommended: %s", ICON_FA_STAR,
                         card.recommended_route.c_str());
    } else {
      ImGui::TextDisabled("No recommended route yet");
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", card.recommendation_reason.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Separator();
    for (const auto &route : card.routes) {
      ImGui::PushID(route.route_label.c_str());
      ImGui::PushID(route.device_id);
      if (ImGui::BeginTable("route", 3, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("route", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("status", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("summary", ImGuiTableColumnFlags_WidthStretch, 3.0f);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("%s", route.route_label.c_str());
        ImGui::TextDisabled("%s", route.pack_label.c_str());
        ImGui::TableNextColumn();
        ImGui::TextColored(RouteStatusColor(route.status), "%s %s",
                           RouteStatusIcon(route.status),
                           ComputeRouteStatusName(route.status));
        ImGui::TableNextColumn();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", route.summary.c_str());
        for (const auto &badge : route.badges) {
          ImGui::TextColored(kWarning, "%s", badge.c_str());
        }
        if (route.provider && !route.provider->badge.empty()) {
          ImGui::TextColored(kWarning, "%s", route.provider->badge.c_str());
        }
        ImGui::PopTextWrapPos();
        if (route.provider)
          RenderProviderLine(*route.provider);
        ImGui::EndTable();
      }
      if (ImGui::TreeNodeEx("Details", ImGuiTreeNodeFlags_SpanAvailWidth)) {
        for (const auto &detail : route.details) {
          ImGui::TextDisabled("%s:", detail.first.c_str());
          ImGui::SameLine();
          ImGui::PushTextWrapPos(0.0f);
          ImGui::TextUnformatted(detail.second.c_str());
          ImGui::PopTextWrapPos();
        }
        if (route.provider)
          RenderProviderDetails(*route.provider);
        ImGui::TreePop();
      }
      ImGui::PopID();
      ImGui::PopID();
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    ImGui::PopID();
    ImGui::Spacing();
  }
}

void RenderHeader(const InstallerCatalogState &catalog,
                  const std::string &platform_name, bool operation_running,
                  const InstallerVisualAssets &assets,
  InstallerViewAction &action) {
  if (assets.logo_texture != 0) {
    constexpr float avatar_diameter = 88.0f;
    const ImVec2 avatar_size(avatar_diameter, avatar_diameter);
    ImGui::Dummy(avatar_size);
    ImGui::GetWindowDrawList()->AddImageRounded(
        assets.logo_texture, ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
        ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f), IM_COL32_WHITE,
        avatar_diameter * 0.5f);
    ImGui::SameLine();
  }
  ImGui::BeginGroup();
  if (assets.heading_font)
    ImGui::PushFont(assets.heading_font);
  ImGui::TextUnformatted("CyxWiz Installer");
  if (assets.heading_font)
    ImGui::PopFont();
  ImGui::TextDisabled("%s  |  %s", platform_name.c_str(),
                      catalog.mode == CyxWizInstallerMode::FreshInstall
                          ? "Fresh installation"
                          : catalog.mode == CyxWizInstallerMode::RecoveryRequired
                          ? "Recovery required"
                          : "Modify installation");
  ImGui::EndGroup();

  const float button_width = 154.0f;
  ImGui::SameLine(ImGui::GetWindowWidth() - button_width - 26.0f);
  ImGui::BeginGroup();
  ImGui::TextColored(
      catalog.available ? kSuccess : kWarning, "%s %s",
      catalog.available ? ICON_FA_SHIELD : ICON_FA_TRIANGLE_EXCLAMATION,
      catalog.mode == CyxWizInstallerMode::RecoveryRequired ? "Recovery required"
          : catalog.available ? "Catalog verified" : "Catalog unavailable");
  ImGui::BeginDisabled(operation_running);
  const char *refresh_label =
      catalog.mode == CyxWizInstallerMode::Maintenance
          ? ICON_FA_ROTATE " Check for updates"
          : ICON_FA_ROTATE " Refresh catalog";
  if (ImGui::Button(refresh_label,
                    ImVec2(button_width, 0.0f))) {
    action.kind = InstallerViewActionKind::RefreshCatalog;
  }
  ImGui::EndDisabled();
  ImGui::EndGroup();
}

void RenderSummary(InstallerViewState &state,
                   const InstallerCatalogState &catalog,
                   const CyxWizInstallLocation &install_location,
                   const InstallerProductRemovalState &product_removal,
                   bool operation_running, bool operation_cancellable,
                   const std::string &operation_message,
                   const InstallerPlanExecutionProgress &operation_progress,
                   InstallerViewAction &action) {
  const auto selection = ResolveBackendPackInstallerSelection(
      state.choice, catalog.records, SelectedPackIds(state.custom_selection));
  const auto effective = ResolveEffectiveSelection(
      catalog.records, {selection.pack_ids.begin(), selection.pack_ids.end()},
      catalog.mode);
  const auto plan = BuildBackendPackInstallerPlan(
      selection, effective, catalog.records, catalog.mode);

  const bool downloads =
      !plan.pack_ids.empty() || !plan.plugin_pack_ids.empty();
  const bool has_changes = plan.install_base || plan.update_base ||
                           downloads || !plan.deactivate_backends.empty();
  const bool can_apply = plan.valid && has_changes &&
                         (!downloads || catalog.available) &&
                         !state.install_location_dirty &&
                         install_location.valid && !operation_running;
  // Why Review is disabled, shown under the button (never a silent no-op).
  std::string apply_block_reason;
  if (has_changes && !can_apply && !operation_running) {
    if (!plan.valid) {
      apply_block_reason = plan.message.empty()
          ? "The selected changes cannot be applied." : plan.message;
    } else if (downloads && !catalog.available) {
      apply_block_reason =
          "The signed package catalog is not available; use Refresh catalog.";
    } else if (state.install_location_dirty) {
      apply_block_reason =
          "Finish the installation location first: press Enter after "
          "typing it, or choose a folder with Browse...";
    } else if (!install_location.valid) {
      apply_block_reason = install_location.message.empty()
          ? "The installation location cannot be used."
          : install_location.message;
    }
  }
  const bool maintenance =
      catalog.mode == CyxWizInstallerMode::Maintenance;
  const bool recovery = catalog.mode == CyxWizInstallerMode::RecoveryRequired;
  const bool show_launch = !recovery && (maintenance || state.install_completed);
  // The footer's height as drawn last frame, so the details take the rest of
  // the column; the estimate serves the first frame only.
  const float footer_height =
      state.summary_footer_height > 0.0f
          ? state.summary_footer_height
          : (maintenance ? (has_changes ? 246.0f : 202.0f)
                         : (state.install_completed ? 160.0f : 116.0f)) +
                (apply_block_reason.empty() ? 0.0f : 44.0f);
  const auto &t = cyxwiz::ui::CurrentTokens();

  // Details scroll on their own; the footer below always stays visible. A
  // plan warning comes first, so it is never scrolled out of sight.
  ImGui::BeginChild("summary-details", ImVec2(0.0f, -footer_height),
                    ImGuiChildFlags_None);
  ImGui::TextColored(kAccent, "%s Installation summary", ICON_FA_CUBES);
  if (!plan.warning.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, t.warning);
    ImGui::TextWrapped("%s %s", ICON_FA_TRIANGLE_EXCLAMATION,
                       plan.warning.c_str());
    ImGui::PopStyleColor();
  }
  // Label and value on one row where the value is short, so the whole plan
  // fits the column at the default window size.
  ImGui::TextDisabled("Profile");
  ImGui::SameLine();
  ImGui::TextUnformatted(
      state.choice == BackendPackInstallChoice::Recommended ? "Recommended"
      : state.choice == BackendPackInstallChoice::CpuOnly   ? "CPU only"
                                                            : "Custom");
  ImGui::TextDisabled("Components");
  // A bulleted line that wraps under its own first word.
  const auto component = [](const std::string &line) {
    ImGui::Bullet();
    ImGui::BeginGroup();
    ImGui::TextWrapped("%s", line.c_str());
    ImGui::EndGroup();
  };
  component(plan.update_base ? "CPU Engine (update available)"
                             : "CPU Engine (required)");
  for (const auto &pack_id : selection.pack_ids) {
    const auto record =
        std::find_if(catalog.records.begin(), catalog.records.end(),
                     [&](const BackendPackManagerRecord &candidate) {
                       return candidate.pack_id == pack_id;
                     });
    // Add-ons are listed below: the plan's, with what happens to each.
    if (record != catalog.records.end() && !IsAddOn(*record)) {
      component(RecordName(*record, catalog.records));
    }
  }
  for (const auto &line :
       SummaryAddOnLines(plan, effective, catalog.records)) {
    component(line);
  }
  if (const auto optional = OptionalPacksForThisComputer(catalog.records, selection.pack_ids);
      !optional.empty()) {
    std::string names;
    for (const auto &backend : optional) {
      names += (names.empty() ? "" : ", ") + std::string(BackendName(backend));
    }
    ImGui::PushStyleColor(ImGuiCol_Text, kAccent);
    ImGui::TextWrapped("%s Optional for this computer: %s. Add them under Individual components.",
                       ICON_FA_CIRCLE_INFO, names.c_str());
    ImGui::PopStyleColor();
  }
  ImGui::TextDisabled("Required download");
  ImGui::SameLine();
  const auto size = FormatBackendPackByteSize(plan.download_size_bytes);
  ImGui::TextUnformatted(plan.download_size_bytes == 0 ? "No download required"
                                                       : size.c_str());
  ImGui::TextDisabled("Install location");
  const auto root = install_location.install_root.u8string();
  ImGui::TextWrapped("%s", reinterpret_cast<const char *>(root.c_str()));
  ImGui::TextWrapped("%s", plan.message.c_str());

  if (operation_running) {
    const float progress = std::clamp(
        operation_progress.overall_fraction, 0.0f, 1.0f);
    std::string progress_label = "Preparing";
    if (operation_progress.total_steps != 0) {
      progress_label = std::to_string(
                           static_cast<int>(progress * 100.0f)) +
                       "% overall";
    }
    if (operation_progress.total_steps == 0) {
      ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()),
                         ImVec2(-1.0f, 0.0f), "Working...");
    } else {
      ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f), progress_label.c_str());
    }
    if (operation_progress.package_count != 0) {
      std::string package_text =
          "Package " + std::to_string(operation_progress.package_index) +
          " of " + std::to_string(operation_progress.package_count);
      if (!operation_progress.package_id.empty()) {
        package_text += ": " + operation_progress.package_id;
      }
      ImGui::TextWrapped("%s", package_text.c_str());
    }
    if (operation_progress.phase_count != 0) {
      std::string phase_text =
          "Phase " + std::to_string(operation_progress.phase_index) +
          " of " + std::to_string(operation_progress.phase_count);
      if (!operation_progress.phase_label.empty()) {
        phase_text += ": " + operation_progress.phase_label;
      }
      ImGui::TextUnformatted(phase_text.c_str());
    }
    if (operation_progress.total_bytes != 0) {
      const auto completed =
          operation_progress.completed_bytes == 0
              ? std::string("0 B")
              : FormatBackendPackByteSize(
                    operation_progress.completed_bytes);
      const auto total =
          FormatBackendPackByteSize(operation_progress.total_bytes);
      ImGui::TextDisabled("%s / %s", completed.c_str(), total.c_str());
    }
    if (operation_progress.component_count != 0) {
      ImGui::TextDisabled(
          "Files: %zu of %zu", operation_progress.component_index,
          operation_progress.component_count);
    }
    if (!operation_progress.activity.empty()) {
      ImGui::TextWrapped("%s", operation_progress.activity.c_str());
    }
  }
  if (!operation_message.empty()) {
    ImGui::TextWrapped("%s", operation_message.c_str());
  }
  ImGui::EndChild();
  const float footer_top = ImGui::GetCursorPosY();

  if (state.install_completed && !recovery) {
    ImGui::TextColored(kSuccess, "%s Installation complete",
                       ICON_FA_CIRCLE_CHECK);
  }
  if (state.uninstall_completed) {
    ImGui::TextColored(kSuccess, "%s Uninstalled successfully", ICON_FA_CIRCLE_CHECK);
  }
  if (!state.uninstall_refused.empty() && !operation_running) {
    ImGui::PushStyleColor(ImGuiCol_Text, kWarning);
    ImGui::TextWrapped("%s Not uninstalled: CyxWiz is still installed. %s",
                       ICON_FA_TRIANGLE_EXCLAMATION, state.uninstall_refused.c_str());
    ImGui::PopStyleColor();
  }
  if (show_launch) {
    ImGui::BeginDisabled(operation_running);
    // The main actions use the accent (the theme's Button fill is a step off
    // the window now, the look of Cancel).
    if (cyxwiz::ui::PrimaryButton(
            state.engine_launched ? "Launch CyxWiz again" : "Launch CyxWiz",
            true, nullptr, cyxwiz::ui::ButtonSize::Regular, -1.0f)) {
      action.kind = InstallerViewActionKind::LaunchEngine;
    }
    ImGui::EndDisabled();
  }
  if (operation_running && operation_cancellable) {
    ImGui::BeginDisabled(state.cancellation_requested);
    constexpr float kCancellationButtonWidth = 210.0f;
    const float cancellation_offset = std::max(
        0.0f,
        (ImGui::GetContentRegionAvail().x - kCancellationButtonWidth) * 0.5f);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + cancellation_offset);
    if (ImGui::Button(
            state.cancellation_requested ? "Cancelling safely..."
                                         : "Cancel installation",
            ImVec2(kCancellationButtonWidth, 38.0f))) {
      action.kind = InstallerViewActionKind::CancelOperation;
    }
    ImGui::EndDisabled();
  } else if (has_changes) {
    ImGui::BeginDisabled(!can_apply);
    // Only repairs (damaged add-ons ticked): "Review & repair".
    const bool repairs_only =
        !plan.repair_plugin_pack_ids.empty() && !plan.install_base &&
        !plan.update_base && plan.pack_ids.empty() &&
        plan.deactivate_backends.empty() &&
        plan.repair_plugin_pack_ids.size() == plan.plugin_pack_ids.size();
    const char *review_label = state.uninstall_completed
                                   ? ICON_FA_DOWNLOAD " Install again"
                                   : plan.update_base
                                   ? ICON_FA_DOWNLOAD " Review & update"
                                   : repairs_only
                                   ? ICON_FA_DOWNLOAD " Review & repair"
                                   : ICON_FA_DOWNLOAD " Review & install";
    if (cyxwiz::ui::PrimaryButton(review_label, true, nullptr, cyxwiz::ui::ButtonSize::Regular, -1.0f)) {
      state.pending_plan = plan;
      state.review_requested = true;
    }
    ImGui::EndDisabled();
    if (!apply_block_reason.empty()) {
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", apply_block_reason.c_str());
      }
      ImGui::PushStyleColor(ImGuiCol_Text, kWarning);
      ImGui::TextWrapped("%s", apply_block_reason.c_str());
      ImGui::PopStyleColor();
    }
  }
  if (maintenance) {
    const auto removal_action = RenderInstallerRemovalControl(
        state.removal, product_removal, operation_running);
    if (removal_action == InstallerRemovalViewAction::RemoveProduct) {
      action.kind = InstallerViewActionKind::RemoveProduct;
    } else if (removal_action ==
               InstallerRemovalViewAction::OpenInstalledManager) {
      action.kind = InstallerViewActionKind::OpenInstalledManager;
    }
  }
  if (ImGui::Button("Close", ImVec2(-1.0f, 32.0f))) {
    action.kind = InstallerViewActionKind::Close;
  }
  state.summary_footer_height = ImGui::GetCursorPosY() - footer_top;
}

void RenderCloseConfirmation(InstallerViewState &state,
                             bool operation_cancellable,
                             InstallerViewAction &action) {
  if (state.close_confirmation_requested) {
    ImGui::OpenPopup("Installation in progress");
    state.close_confirmation_requested = false;
  }
  ImGui::SetNextWindowSize(ImVec2(520.0f, 0.0f), ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal("Installation in progress", nullptr,
                              ImGuiWindowFlags_AlwaysAutoResize)) {
    return;
  }
  ImGui::TextWrapped(operation_cancellable
      ? "CyxWiz is still applying changes. Closing must first cancel the operation and wait for safe cleanup."
      : "CyxWiz is finishing an operation that cannot be cancelled safely. Please wait for the result before closing.");
  ImGui::Spacing();
  if (operation_cancellable) {
    if (ImGui::Button("Cancel installation and close",
                      ImVec2(250.0f, 36.0f))) {
      action.kind = InstallerViewActionKind::CancelAndClose;
      ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
  }
  if (ImGui::Button("Keep window open", ImVec2(190.0f, 36.0f))) {
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
}

void RenderReviewPopup(InstallerViewState &state,
                       const InstallerCatalogState &catalog,
                       const CyxWizInstallLocation &install_location,
                       bool operation_running, InstallerViewAction &action) {
  ImGui::SetNextWindowSize(ImVec2(570.0f, 0.0f), ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal("Review installation", nullptr,
                              ImGuiWindowFlags_AlwaysAutoResize)) {
    return;
  }
  ImGui::TextColored(kAccent, "%s Ready to apply", ICON_FA_SHIELD_HALVED);
  ImGui::TextWrapped("CyxWiz will verify every signature and locally qualify "
                     "each compute route before activation.");
  ImGui::Spacing();
  if (state.pending_plan.install_base) {
    const auto root = install_location.install_root.u8string();
    ImGui::Text("Install required CPU Engine:");
    ImGui::BulletText("%s", state.pending_plan.base_pack_id.c_str());
    ImGui::TextWrapped("Location: %s",
                       reinterpret_cast<const char *>(root.c_str()));
  }
  if (state.pending_plan.update_base) {
    ImGui::Text("Update CyxWiz Engine/CPU base:");
    ImGui::BulletText("%s", state.pending_plan.base_pack_id.c_str());
    ImGui::TextDisabled(
        "The previous complete runtime remains available for rollback.");
  }
  if (!state.pending_plan.pack_ids.empty()) {
    ImGui::Text("Acquire and locally qualify:");
    bool installs_cuda = false;
    for (const auto &pack_id : state.pending_plan.pack_ids) {
      ImGui::BulletText("%s", pack_id.c_str());
      const auto record = std::find_if(
          catalog.records.begin(), catalog.records.end(),
          [&](const BackendPackManagerRecord &candidate) {
            return candidate.pack_id == pack_id;
          });
      installs_cuda = installs_cuda ||
                      (record != catalog.records.end() &&
                       record->backend == "cuda");
    }
    if (installs_cuda && catalog.cuda_prerequisite.device_available) {
      ImGui::TextWrapped(
          "NVIDIA driver prerequisite: already satisfied. CyxWiz will "
          "install only its signed app-local CUDA backend pack.");
    }
  }
  if (!state.pending_plan.plugin_pack_ids.empty()) {
    ImGui::Text(state.pending_plan.repair_plugin_pack_ids.size() ==
                        state.pending_plan.plugin_pack_ids.size()
                    ? "Repair add-ons from their signed packages (no device check):"
                    : "Install add-ons (no device check):");
    const auto lines =
        PlannedAddOnLines(state.pending_plan, catalog.records);
    for (std::size_t index = 0; index < lines.size(); ++index) {
      ImGui::BulletText("%s", lines[index].c_str());
      ImGui::SameLine();
      ImGui::TextDisabled("%s",
                          state.pending_plan.plugin_pack_ids[index].c_str());
    }
  }
  if (!state.pending_plan.deactivate_backends.empty()) {
    ImGui::Text("Deactivate optional routes while keeping their files:");
    for (const auto &backend : state.pending_plan.deactivate_backends) {
      ImGui::BulletText("%s", backend.c_str());
    }
  }
  if (!state.pending_plan.warning.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, cyxwiz::ui::CurrentTokens().warning);
    ImGui::TextWrapped("%s %s", ICON_FA_TRIANGLE_EXCLAMATION,
                       state.pending_plan.warning.c_str());
    ImGui::PopStyleColor();
  }
  const auto size =
      FormatBackendPackByteSize(state.pending_plan.download_size_bytes);
  ImGui::Text("Package data: %s",
              state.pending_plan.download_size_bytes == 0 ? "None"
                                                          : size.c_str());
  ImGui::TextDisabled(
      "A package that fails verification or qualification remains inactive.");
  ImGui::Checkbox("Launch CyxWiz when installation completes",
                  &state.launch_after_install);
  ImGui::BeginDisabled(operation_running);
  if (cyxwiz::ui::PrimaryButton("Apply changes", true, nullptr, cyxwiz::ui::ButtonSize::Regular, 170.0f)) {
    action.kind = InstallerViewActionKind::ApplyPlan;
    action.plan = state.pending_plan;
    action.launch_after_install = state.launch_after_install;
    ImGui::CloseCurrentPopup();
  }
  ImGui::SameLine();
  if (ImGui::Button("Cancel", ImVec2(110.0f, 36.0f))) {
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
}

} // namespace

InstallerViewAction RenderInstallerView(
    InstallerViewState &state, const InstallerCatalogState &catalog,
    const CyxWizInstallLocation &install_location,
    const InstallerProductRemovalState &product_removal,
    const std::string &platform_name, bool operation_running,
    bool operation_cancellable,
    const std::string &operation_message,
    const InstallerPlanExecutionProgress &operation_progress,
    const InstallerVisualAssets &assets) {
  InstallerViewAction action;
  const ImGuiViewport *viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->WorkPos);
  ImGui::SetNextWindowSize(viewport->WorkSize);
  ImGui::Begin("CyxWiz Installer", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoSavedSettings);

  RenderHeader(catalog, platform_name, operation_running, assets, action);
  if (!catalog.message.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text,
        catalog.mode == CyxWizInstallerMode::RecoveryRequired ? kWarning
            : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%s", catalog.message.c_str());
    ImGui::PopStyleColor();
  }
  ImGui::Dummy(ImVec2(0.0f, 6.0f));

  constexpr float kSummaryWidth = 310.0f;
  constexpr float kColumnGap = 24.0f;
  const float content_width =
      std::max(320.0f, ImGui::GetContentRegionAvail().x - kSummaryWidth -
                           kColumnGap);
  ImGui::BeginChild("main-content", ImVec2(content_width, 0.0f));
  if (ImGui::BeginTabBar("installer-pages")) {
    if (ImGui::BeginTabItem("Workloads")) {
      state.page = 0;
      RenderWorkloads(state, catalog, operation_running);
      ImGui::EndTabItem();
    }
    const bool open_components = state.requested_page == 1;
    state.requested_page = -1;
    if (ImGui::BeginTabItem("Individual components", nullptr,
                            open_components ? ImGuiTabItemFlags_SetSelected
                                            : ImGuiTabItemFlags_None)) {
      state.page = 1;
      RenderComponents(state, catalog, operation_running);
      ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Installation location")) {
      state.page = 2;
      RenderLocation(state, catalog, install_location, operation_running,
                     action);
      ImGui::EndTabItem();
    }
    if (catalog.verification.evidence_available &&
        ImGui::BeginTabItem("Verification")) {
      state.page = 3;
      RenderVerificationSummary(catalog.verification);
      ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
  }
  ImGui::EndChild();
  ImGui::SameLine(0.0f, kColumnGap);
  ImGui::BeginChild("summary", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
  RenderSummary(state, catalog, install_location, product_removal,
                operation_running, operation_cancellable,
                operation_message, operation_progress, action);
  ImGui::EndChild();

  if (state.review_requested) {
    ImGui::OpenPopup("Review installation");
    state.review_requested = false;
  }
  RenderReviewPopup(state, catalog, install_location, operation_running,
                    action);
  RenderPackRemovalConfirmation(state, catalog, operation_running, action);
  RenderCloseConfirmation(state, operation_cancellable, action);
  ImGui::End();
  return action;
}

} // namespace cyxwiz::installer::gui
