// Console "Logs" session: toolbar, status line, runtime-log table and details
// drawer (tofix121). Wording and formatting live in
// core/runtime_log_presentation; the query worker, saved views and export
// dialog stay in console.cpp.

#include "console_palette.h"
#include "console.h"
#include "../core/console_commands_presentation.h"
#include "../core/runtime_log_export.h"
#include "../core/runtime_log_presentation.h"
#include "../core/runtime_log_store.h"
#include "editor_fonts.h"
#include "icons.h"
#include "ui_buttons.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <imgui.h>
#include <unordered_map>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ui = cyxwiz::ui;

namespace {

// Palette shared with the REPL redesign (tofix121 mockups).
ImVec4 kMuted;
ImVec4 kFaint;
ImVec4 kText;
ImVec4 kBright;
ImVec4 kLive;
ImVec4 kAmber;
ImVec4 kRed;
ImVec4 kAccent;
ImVec4 kPrompt;
ImVec4 kPanelBg;
ImVec4 kInputBg;
ImVec4 kBorder;

std::array<ImVec4, 6> kLevelColors{};

// Colours follow the active theme (gui/console_palette), refreshed
// at the start of each render.
void RefreshPalette() {
  const auto &p = ::gui::CurrentConsolePalette();
  kMuted = p.muted;
  kFaint = p.faint;
  kText = p.text;
  kBright = p.bright;
  kLive = p.success;
  kAmber = p.warning;
  kRed = p.error;
  kAccent = p.accent_text;
  kPrompt = p.accent;
  kPanelBg = p.panel;
  kInputBg = p.input;
  kBorder = p.border;
  kLevelColors = {p.muted, p.info, p.text, p.warning, p.error, p.critical};
}

constexpr std::array<const char *, 6> kLevelIcons = {
    ICON_FA_CIRCLE, ICON_FA_CIRCLE, ICON_FA_CIRCLE_INFO,
    ICON_FA_TRIANGLE_EXCLAMATION, ICON_FA_CIRCLE_XMARK, ICON_FA_CIRCLE_XMARK};
constexpr std::array<const char *, 6> kLevelHelp = {
    "Most detailed severity. Supported by the engine, but normally filtered "
    "because Release starts at Info and Debug starts at Debug.",
    "Developer diagnostic severity. Enabled by the default Debug build.",
    "Normal runtime progress and lifecycle information.",
    "A recoverable problem or condition requiring attention.",
    "An operation failed but the process may continue.",
    "Highest severity for fatal or process-ending failures."};

void Tooltip(const char *text, ImGuiHoveredFlags flags = ImGuiHoveredFlags_DelayNormal) {
  if (ImGui::IsItemHovered(flags | ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip("%s", text);
}

template <size_t Size> void CopyToBuffer(char (&buffer)[Size], const std::string &value) {
  static_assert(Size > 0);
  std::strncpy(buffer, value.c_str(), Size - 1);
  buffer[Size - 1] = '\0';
}

bool IsValidSavedViewName(const std::string &name) {
  return !name.empty() && name.size() <= 63 &&
         std::all_of(name.begin(), name.end(), [](unsigned char value) {
           return std::isalnum(value) != 0 || value == '_' || value == '-';
         });
}

std::string BuildSavedViewExpression(const cyxwiz::RuntimeLogInspectorCriteria &criteria) {
  auto controls_only = criteria;
  controls_only.structured_filter.clear();
  if (cyxwiz::BuildRuntimeLogInspectorFilter(controls_only).empty())
    return criteria.structured_filter;
  return cyxwiz::BuildRuntimeLogInspectorFilter(criteria);
}

// Places the next item on the current line when it fits before `right`,
// otherwise on a new line; `first` marks the first item of a row.
void Flow(float width, float right, bool first) {
  if (first)
    return;
  const float spacing = ImGui::GetStyle().ItemSpacing.x;
  const float x = ImGui::GetItemRectMax().x + spacing;
  if (x + width <= right)
    ImGui::SameLine();
}


} // namespace

namespace gui {

std::string WrapForWidth(const std::string &text, float width) {
  if (width <= 0.0f)
    return text;
  ImFont *font = ImGui::GetFont();
  const float size = ImGui::GetFontSize();
  std::string out;
  const char *line = text.c_str();
  const char *end = line + text.size();
  while (line < end) {
    const char *eol = static_cast<const char *>(std::memchr(line, '\n', end - line));
    const char *line_end = eol ? eol : end;
    const char *cursor = line;
    while (cursor < line_end) {
      const char *wrap = font->CalcWordWrapPositionA(size / font->FontSize, cursor,
                                                     line_end, width);
      if (wrap == cursor)
        wrap = cursor + 1;
      out.append(cursor, wrap);
      cursor = wrap;
      while (cursor < line_end && *cursor == ' ')
        ++cursor;
      if (cursor < line_end)
        out += '\n';
    }
    if (eol) {
      out += '\n';
      line = eol + 1;
    } else {
      line = end;
    }
  }
  return out;
}


bool OpenPathWithSystem(const std::filesystem::path &path, bool reveal) {
  if (path.empty())
    return false;
  const std::string target = path.string();
#ifdef _WIN32
  HINSTANCE result;
  if (reveal) {
    const std::string params = "/select,\"" + target + "\"";
    result = ShellExecuteA(nullptr, "open", "explorer.exe", params.c_str(), nullptr,
                           SW_SHOWNORMAL);
  } else {
    result = ShellExecuteA(nullptr, "open", target.c_str(), nullptr, nullptr,
                           SW_SHOWNORMAL);
  }
  return reinterpret_cast<INT_PTR>(result) > 32;
#else
  const pid_t pid = fork();
  if (pid == 0) {
#ifdef __APPLE__
    if (reveal)
      execlp("open", "open", "-R", target.c_str(), static_cast<char *>(nullptr));
    else
      execlp("open", "open", target.c_str(), static_cast<char *>(nullptr));
#else
    const std::string open_target =
        reveal ? path.parent_path().string() : target;
    execlp("xdg-open", "xdg-open", open_target.c_str(), static_cast<char *>(nullptr));
#endif
    _exit(127);
  }
  int status = 0;
  return pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
         WEXITSTATUS(status) == 0;
#endif
}

void Console::SetLogsNotice(std::string message) {
  logs_notice_ = std::move(message);
  logs_notice_until_ = ImGui::GetTime() + 2.5;
}

void Console::UpdateLogsProblemBadge() {
  const double now = ImGui::GetTime();
  if (now < logs_badge_next_check_)
    return;
  logs_badge_next_check_ = now + 0.5;

  std::optional<std::uint64_t> logs_id;
  for (const auto &session : workbench_.Sessions()) {
    if (session.kind == ConsoleSessionKind::Logs) {
      logs_id = session.id;
      break;
    }
  }
  if (!logs_id)
    return;
  auto &store = cyxwiz::RuntimeLogStore::Instance();
  const uint64_t newest = store.GetStats().newest_sequence;
  const bool logs_visible = show_window_ && workbench_.ActiveSessionId() == logs_id;
  if (logs_visible || logs_badge_checked_sequence_ == 0) {
    logs_badge_checked_sequence_ = newest;
    logs_problem_badge_ = 0;
    workbench_.SetProblemBadge(*logs_id, 0);
    return;
  }
  if (newest <= logs_badge_checked_sequence_)
    return;
  cyxwiz::RuntimeLogSnapshotRequest request;
  request.after_sequence = logs_badge_checked_sequence_;
  request.limit = store.GetStats().capacity;
  const auto snapshot = store.Snapshot(request);
  for (const auto &event : snapshot.events) {
    if (cyxwiz::logs::IsProblemLevel(event.level))
      ++logs_problem_badge_;
  }
  logs_badge_checked_sequence_ = newest;
  workbench_.SetProblemBadge(*logs_id, logs_problem_badge_);
}

void Console::RenderLogsSession(bool request_focus) {
  RefreshPalette();
  const double now = ImGui::GetTime();
  if (now >= inspector_next_refresh_time_) {
    RequestInspectorQuery(false);
    inspector_next_refresh_time_ = now + 0.1;
  }
  RenderInspectorTab(request_focus);

  const ImGuiIO &io = ImGui::GetIO();
  if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
      !io.WantTextInput) {
    if (inspector_selected_sequence_ != 0 && io.KeyCtrl &&
        ImGui::IsKeyPressed(ImGuiKey_C, false)) {
      CopySelectedRuntimeLog();
    }
    if (inspector_selected_sequence_ != 0 && ImGui::IsKeyPressed(ImGuiKey_Escape, false))
      inspector_selected_sequence_ = 0;
  }
}

void Console::RenderInspectorTab(bool request_focus) {
  if (pending_scroll_selection_ != 0) {
    inspector_scroll_to_selected_ = pending_scroll_selection_;
    pending_scroll_selection_ = 0;
  }
  const auto result = SnapshotInspectorResult();
  RenderInspectorFilters(result.get(), request_focus);
  RenderLogsStatus(result.get());
  RenderRuntimeLogExportDialog();

  if (!result) {
    ImGui::TextDisabled("Loading runtime events...");
    return;
  }

  const auto &events = result->query.events;
  const bool has_selection =
      std::any_of(events.begin(), events.end(), [this](const auto &event) {
        return event.sequence == inspector_selected_sequence_;
      });
  // Details sit beside the list when there is room, so the list keeps its
  // height (TOFIX159 B3); under it otherwise.
  const float avail = ImGui::GetContentRegionAvail().y;
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const bool beside = has_selection && avail_w >= 1000.0f;
  if (beside) {
    const float details_w = std::clamp(avail_w * 0.34f, 360.0f, 520.0f);
    ImGui::BeginChild("RuntimeLogInspectorBody",
                      ImVec2(avail_w - details_w - ImGui::GetStyle().ItemSpacing.x, 0), false);
    RenderInspectorTable(result.get());
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginGroup();
    RenderInspectorDetails(result.get());
    ImGui::EndGroup();
    return;
  }
  const float drawer_h =
      has_selection ? std::clamp(avail * 0.40f, 150.0f, 380.0f) : 0.0f;
  const float table_h =
      has_selection ? std::max(80.0f, avail - drawer_h - ImGui::GetStyle().ItemSpacing.y)
                    : 0.0f;

  ImGui::BeginChild("RuntimeLogInspectorBody", ImVec2(0, table_h), false);
  RenderInspectorTable(result.get());
  ImGui::EndChild();
  if (has_selection)
    RenderInspectorDetails(result.get());
}

void Console::RenderInspectorFilters(const cyxwiz::RuntimeLogInspectorResult *result,
                                     bool request_focus) {
  if (request_focus)
    log_search_focus_pending_ = true;
  bool changed = false;
  const ImGuiStyle &style = ImGui::GetStyle();

  // ---- Row 1: search, severity chips, Pause, Filters, Actions ----
  const std::string pause_label = inspector_paused_
                                      ? std::string(ICON_FA_PLAY) + " Resume"
                                      : std::string(ICON_FA_PAUSE) + " Pause";
  const size_t field_filter_count = cyxwiz::logs::CountFieldFilters(
      !inspector_criteria_.category.empty(), !inspector_criteria_.source.empty(),
      !inspector_criteria_.code.empty(), !inspector_criteria_.run_id.empty(),
      !inspector_criteria_.backend.empty(), inspector_criteria_.task_id.has_value(),
      inspector_criteria_.device_id.has_value());
  const std::string filters_label =
      std::string(ICON_FA_FILTER) + (field_filter_count == 0
                                         ? " Filters"
                                         : " Filters (" +
                                               std::to_string(field_filter_count) + ")");
  const std::string actions_label = std::string("Actions ") + ICON_FA_CHEVRON_DOWN;

  std::array<std::string, 6> counts;
  float chips_w = 0.0f;
  for (size_t i = 0; i < counts.size(); ++i) {
    counts[i] = result ? cyxwiz::logs::FormatCount(result->query.facets.level_counts[i])
                       : std::string("-");
    chips_w += ui::ToggleChipWidth(cyxwiz::logs::kLevelLabels[i], counts[i].c_str()) +
               6.0f;
  }
  const float buttons_w = ui::ButtonWidth(pause_label.c_str(), ui::ButtonSize::Small) +
                          ui::ButtonWidth(filters_label.c_str(), ui::ButtonSize::Small) +
                          ui::ButtonWidth(actions_label.c_str(), ui::ButtonSize::Small) +
                          style.ItemSpacing.x * 3.0f;
  const float row_left = ImGui::GetCursorScreenPos().x;
  const float right = row_left + ImGui::GetContentRegionAvail().x;
  float search_w = right - row_left - chips_w - buttons_w - style.ItemSpacing.x;
  if (search_w < 220.0f)
    search_w = right - row_left;  // chips and buttons move to the next line

  ImGui::PushStyleColor(ImGuiCol_FrameBg, kInputBg);
  ImGui::SetNextItemWidth(search_w);
  if (log_search_focus_pending_)
    ImGui::SetKeyboardFocusHere();
  const std::string search_hint = std::string(ICON_FA_MAGNIFYING_GLASS) + "  Search messages";
  if (ImGui::InputTextWithHint("##runtime_text", search_hint.c_str(), inspector_text_,
                               IM_ARRAYSIZE(inspector_text_))) {
    inspector_criteria_.text = inspector_text_;
    changed = true;
  }
  ImGui::PopStyleColor();
  if (log_search_focus_pending_ && ImGui::IsItemActive())
    log_search_focus_pending_ = false;
  Tooltip("Case-insensitive search in messages.");

  for (size_t i = 0; i < counts.size(); ++i) {
    const char *label = cyxwiz::logs::kLevelLabels[i];
    const float w = ui::ToggleChipWidth(label, counts[i].c_str());
    if (ImGui::GetItemRectMax().x + 6.0f + w <= right)
      ImGui::SameLine(0.0f, 6.0f);
    const std::string id = std::string("##chip_") + label;
    const bool emphasise = i >= 4 && result && result->query.facets.level_counts[i] > 0;
    if (ui::ToggleChip(id.c_str(), label, counts[i].c_str(), inspector_criteria_.levels[i],
                       ImGui::GetColorU32(kLevelColors[i]), emphasise)) {
      inspector_criteria_.levels[i] = !inspector_criteria_.levels[i];
      changed = true;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
      ImGui::SetTooltip("%s\n%s events retained in this view. Click to %s.", kLevelHelp[i],
                        counts[i].c_str(), inspector_criteria_.levels[i] ? "hide" : "show");
    }
  }

  Flow(ui::ButtonWidth(pause_label.c_str(), ui::ButtonSize::Small), right, false);
  if (ui::SecondaryButton(pause_label.c_str())) {
    inspector_paused_ = !inspector_paused_;
    if (inspector_paused_) {
      inspector_frozen_sequence_ =
          cyxwiz::RuntimeLogStore::Instance().GetStats().newest_sequence;
    }
    changed = true;
  }
  Tooltip(inspector_paused_
              ? "Resume the live log tail from the current runtime high-water mark."
              : "Freeze this view at its current high-water mark while ingestion "
                "continues.");
  Flow(ui::ButtonWidth(filters_label.c_str(), ui::ButtonSize::Small), right, false);
  if (ui::SecondaryButton(filters_label.c_str()))
    ImGui::OpenPopup("RuntimeLogAdvancedFilters");
  Tooltip("Category, source, code, run, backend, task and device filters, and "
          "saved-view management.");
  Flow(ui::ButtonWidth(actions_label.c_str(), ui::ButtonSize::Small), right, false);
  if (ui::SecondaryButton(actions_label.c_str()))
    ImGui::OpenPopup("RuntimeLogActions");

  // ---- Row 2: structured filter, help, saved view, auto-scroll ----
  const bool has_saved_selection =
      inspector_selected_saved_filter_ >= 0 &&
      inspector_selected_saved_filter_ < static_cast<int>(inspector_saved_filters_.size());
  std::string saved_preview = "Custom";
  if (has_saved_selection) {
    const auto &saved = inspector_saved_filters_[inspector_selected_saved_filter_];
    saved_preview = saved.name;
    if (BuildSavedViewExpression(inspector_criteria_) != saved.expression)
      saved_preview += " (modified)";
  }
  const float view_w = 200.0f;
  const float auto_w = ImGui::GetFrameHeight() + style.ItemInnerSpacing.x +
                       ImGui::CalcTextSize("Auto-scroll").x;
  const float trailing = ui::ButtonWidth("?", ui::ButtonSize::Small) +
                         ImGui::CalcTextSize("View").x + view_w + auto_w +
                         style.ItemSpacing.x * 5.0f;
  float filter_w = right - row_left - trailing;
  if (filter_w < 260.0f)
    filter_w = right - row_left;
  ImGui::PushStyleColor(ImGuiCol_FrameBg, kInputBg);
  ImGui::PushStyleColor(ImGuiCol_Text, inspector_criteria_.structured_filter.empty()
                                           ? kText
                                           : kAccent);
  ImGui::SetNextItemWidth(filter_w);
  if (ImGui::InputTextWithHint("##runtime_filter",
                               "Structured filter, e.g. level >= warn and category = \"device\"",
                               inspector_filter_, IM_ARRAYSIZE(inspector_filter_))) {
    inspector_criteria_.structured_filter = inspector_filter_;
    changed = true;
  }
  ImGui::PopStyleColor(2);
  Flow(ui::ButtonWidth("?", ui::ButtonSize::Small), right, false);
  if (ui::SecondaryButton("?##StructuredFilterHelp"))
    ImGui::OpenPopup("StructuredFilterHelp");
  Tooltip("Structured filter syntax and examples.");
  Flow(ImGui::CalcTextSize("View").x + view_w + style.ItemSpacing.x, right, false);
  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(kMuted, "View");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(view_w);
  if (ImGui::BeginCombo("##SavedRuntimeLogView", saved_preview.c_str())) {
    if (ImGui::Selectable("Custom", !has_saved_selection)) {
      inspector_selected_saved_filter_ = -1;
      inspector_filter_name_[0] = '\0';
      inspector_filter_status_.clear();
    }
    for (size_t index = 0; index < inspector_saved_filters_.size(); ++index) {
      const auto &saved = inspector_saved_filters_[index];
      const std::string label =
          saved.validation_error.empty() ? saved.name : saved.name + " (invalid)";
      if (ImGui::Selectable(label.c_str(),
                            inspector_selected_saved_filter_ == static_cast<int>(index))) {
        inspector_selected_saved_filter_ = static_cast<int>(index);
        inspector_criteria_ = {};
        inspector_text_[0] = '\0';
        inspector_criteria_.structured_filter = saved.expression;
        CopyToBuffer(inspector_filter_, saved.expression);
        inspector_filter_name_[0] = '\0';
        inspector_filter_status_ = "Applied saved view '" + saved.name + "'";
        inspector_filter_status_error_ = false;
        changed = true;
      }
    }
    if (inspector_saved_filters_.empty())
      ImGui::TextDisabled("No saved views yet. Save one from Filters.");
    ImGui::EndCombo();
  }
  Tooltip("Saved views apply a complete filter (search, severity, fields and "
          "structured filter). Manage them under Filters.");
  Flow(auto_w, right, false);
  ImGui::Checkbox("Auto-scroll", &logs_auto_scroll_);
  Tooltip("Follow newly received runtime events.");

  // ---- Popups ----
  ImGui::SetNextWindowSize(ImVec2(680.0f, 560.0f), ImGuiCond_Appearing);
  if (ImGui::BeginPopup("StructuredFilterHelp")) {
    ImGui::TextUnformatted("Structured filter help");
    ImGui::Separator();
    ImGui::BeginChild("StructuredFilterHelpContent", ImVec2(0, 0), false);
    const auto help = cyxwiz::RuntimeLogFilterHelpText();
    ImGui::TextUnformatted(help.data(), help.data() + help.size());
    ImGui::EndChild();
    ImGui::EndPopup();
  }

  if (ImGui::BeginPopup("RuntimeLogActions")) {
    const bool has_row = inspector_selected_sequence_ != 0;
    if (ImGui::MenuItem("Copy selected row", "Ctrl+C", false, has_row))
      CopySelectedRuntimeLog();
    Tooltip(has_row ? "Copy the selected row with all its fields."
                    : "Select a row first.");
    if (ImGui::MenuItem("Copy filtered rows", nullptr, false,
                        result && !result->query.events.empty())) {
      CopyFilteredRuntimeLogs();
    }
    Tooltip("Copy the displayed filtered rows (up to the 1,000-row display limit).");
    const bool export_running = IsRuntimeLogExportRunning();
    if (ImGui::MenuItem("Export...", nullptr, false, !export_running))
      OpenRuntimeLogExportDialog();
    Tooltip(export_running ? "An export is already running."
                           : "Export the frozen filtered rows or the selected row as "
                             "JSON Lines or readable text, with a redaction preview.");
    ImGui::Separator();
    if (ImGui::MenuItem("Clear view"))
      ClearLogView();
    Tooltip("Hide retained events through the current high-water mark. Runtime "
            "evidence is not deleted; Show retained brings it back.");
    if (ImGui::MenuItem("Show retained", nullptr, false, inspector_after_sequence_ != 0)) {
      inspector_after_sequence_ = 0;
      changed = true;
    }
    Tooltip(inspector_after_sequence_ != 0
                ? "Show retained events hidden by Clear view. Store eviction still applies."
                : "Nothing is hidden.");
    if (ImGui::MenuItem("Reset filters")) {
      inspector_criteria_ = {};
      inspector_text_[0] = '\0';
      inspector_filter_[0] = '\0';
      inspector_filter_name_[0] = '\0';
      inspector_selected_saved_filter_ = -1;
      inspector_selected_sequence_ = 0;
      inspector_filter_status_.clear();
      changed = true;
    }
    Tooltip("Reset search, severity, field and structured filters and the selection.");
    ImGui::Separator();
    ImGui::MenuItem("Show Run and Device columns", nullptr, &logs_show_run_columns_);
    Tooltip("A run's lines sit under a header with its run, device and start time, and the "
            "details show them; tick this to see Run and Device as columns as well.");
    ImGui::Separator();
    const bool log_exists = !log_file_path_.empty() && std::filesystem::exists(log_file_path_);
    if (ImGui::MenuItem("Open log file", nullptr, false, log_exists)) {
      if (!OpenPathWithSystem(log_file_path_, false))
        SetLogsNotice("Could not open " + log_file_path_.string());
    }
    // This Engine's own log (engine_log.txt, or engine_log-2.txt for a second one)
    const std::string missing_log =
        (log_file_path_.empty() ? std::string("The log file") : log_file_path_.filename().string()) +
        " was not found in the logs folder.";
    Tooltip(log_exists ? log_file_path_.string().c_str() : missing_log.c_str());
    if (ImGui::MenuItem("Show log file in folder", nullptr, false, log_exists)) {
      if (!OpenPathWithSystem(log_file_path_, true))
        SetLogsNotice("Could not open the log folder");
    }
    ImGui::EndPopup();
  }

  ImGui::SetNextWindowSize(ImVec2(540.0f, 0.0f), ImGuiCond_Appearing);
  if (ImGui::BeginPopup("RuntimeLogAdvancedFilters")) {
    ImGui::TextUnformatted("Field filters");
    ImGui::TextDisabled("Each selection is combined with AND.");
    if (result &&
        ImGui::BeginTable("RuntimeLogFieldFilters", 2, ImGuiTableFlags_SizingStretchSame)) {
      const auto string_combo = [&changed](const char *label, const char *id,
                                           std::string &selected,
                                           const std::vector<std::string> &values) {
        ImGui::TableNextColumn();
        ImGui::TextDisabled("%s", label);
        ImGui::SetNextItemWidth(-1.0f);
        if (!ImGui::BeginCombo(id, selected.empty() ? "Any" : selected.c_str()))
          return;
        if (ImGui::Selectable("Any", selected.empty())) {
          selected.clear();
          changed = true;
        }
        for (const auto &value : values) {
          if (ImGui::Selectable(value.c_str(), selected == value)) {
            selected = value;
            changed = true;
          }
        }
        ImGui::EndCombo();
      };
      const auto &facets = result->query.facets;
      string_combo("Category", "##FilterCategory", inspector_criteria_.category,
                   facets.categories);
      string_combo("Source", "##FilterSource", inspector_criteria_.source, facets.sources);
      string_combo("Code", "##FilterCode", inspector_criteria_.code, facets.codes);
      string_combo("Run", "##FilterRun", inspector_criteria_.run_id, facets.run_ids);
      string_combo("Backend", "##FilterBackend", inspector_criteria_.backend,
                   facets.backends);

      ImGui::TableNextColumn();
      ImGui::TextDisabled("Task");
      ImGui::SetNextItemWidth(-1.0f);
      const std::string task_preview =
          inspector_criteria_.task_id ? std::to_string(*inspector_criteria_.task_id) : "Any";
      if (ImGui::BeginCombo("##FilterTask", task_preview.c_str())) {
        if (ImGui::Selectable("Any", !inspector_criteria_.task_id)) {
          inspector_criteria_.task_id.reset();
          changed = true;
        }
        for (const auto value : facets.task_ids) {
          const auto label = std::to_string(value);
          if (ImGui::Selectable(label.c_str(), inspector_criteria_.task_id == value)) {
            inspector_criteria_.task_id = value;
            changed = true;
          }
        }
        ImGui::EndCombo();
      }

      ImGui::TableNextColumn();
      ImGui::TextDisabled("Device");
      ImGui::SetNextItemWidth(-1.0f);
      const std::string device_preview = inspector_criteria_.device_id
                                             ? std::to_string(*inspector_criteria_.device_id)
                                             : "Any";
      if (ImGui::BeginCombo("##FilterDevice", device_preview.c_str())) {
        if (ImGui::Selectable("Any", !inspector_criteria_.device_id)) {
          inspector_criteria_.device_id.reset();
          changed = true;
        }
        for (const auto value : facets.device_ids) {
          const auto label = std::to_string(value);
          if (ImGui::Selectable(label.c_str(), inspector_criteria_.device_id == value)) {
            inspector_criteria_.device_id = value;
            changed = true;
          }
        }
        ImGui::EndCombo();
      }
      ImGui::EndTable();
    } else if (!result) {
      ImGui::TextDisabled("Log fields are still loading.");
    }
    if (field_filter_count > 0 && ui::LinkButton("Clear field filters")) {
      inspector_criteria_.category.clear();
      inspector_criteria_.source.clear();
      inspector_criteria_.code.clear();
      inspector_criteria_.run_id.clear();
      inspector_criteria_.backend.clear();
      inspector_criteria_.task_id.reset();
      inspector_criteria_.device_id.reset();
      changed = true;
    }

    ImGui::Spacing();
    ImGui::SeparatorText("Saved views");
    ImGui::TextDisabled("A saved view captures search, severity, fields and structured "
                        "filter. Pick one from View.");
    ImGui::Text("Selected: %s", saved_preview.c_str());
    ImGui::TextDisabled("New view name");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::InputTextWithHint("##SavedRuntimeLogViewName",
                             "View name (letters, digits, _ or -)", inspector_filter_name_,
                             IM_ARRAYSIZE(inspector_filter_name_));

    const auto set_status = [this](std::string message, bool error) {
      inspector_filter_status_ = std::move(message);
      inspector_filter_status_error_ = error;
    };
    const auto validate_current = [this, &set_status](std::string &expression) {
      expression = BuildSavedViewExpression(inspector_criteria_);
      if (expression.empty()) {
        set_status("Set at least one filter before saving a view.", true);
        return false;
      }
      const auto parsed = cyxwiz::ParseRuntimeLogFilter(expression);
      if (!parsed.Ok()) {
        set_status("Fix the active filter before saving this view.", true);
        return false;
      }
      return true;
    };

    if (ui::SecondaryButton("Save As")) {
      const std::string name = inspector_filter_name_;
      std::string expression;
      const auto existing =
          std::find_if(inspector_saved_filters_.begin(), inspector_saved_filters_.end(),
                       [&name](const auto &saved) { return saved.name == name; });
      if (!IsValidSavedViewName(name)) {
        set_status("View name must use letters, digits, '_' or '-' (max 63).", true);
      } else if (existing != inspector_saved_filters_.end()) {
        set_status("That view already exists. Select it and use Update.", true);
      } else if (inspector_saved_filters_.size() >= 32) {
        set_status("At most 32 saved views are allowed.", true);
      } else if (validate_current(expression)) {
        inspector_saved_filters_.push_back({name, expression, {}});
        inspector_selected_saved_filter_ =
            static_cast<int>(inspector_saved_filters_.size() - 1);
        if (PersistSavedInspectorFilters())
          set_status("Saved view '" + name + "'", false);
      }
    }
    Tooltip("Create a new view from every currently active filter.");
    ImGui::SameLine();
    if (ui::SecondaryButton("Update", has_saved_selection, "Select a saved view first.") &&
        has_saved_selection) {
      std::string expression;
      if (validate_current(expression)) {
        auto &saved = inspector_saved_filters_[inspector_selected_saved_filter_];
        saved.expression = std::move(expression);
        saved.validation_error.clear();
        if (PersistSavedInspectorFilters())
          set_status("Updated view '" + saved.name + "'", false);
      }
    }
    if (has_saved_selection)
      Tooltip("Replace the selected view with every currently active filter.");
    ImGui::SameLine();
    if (ui::DangerButton("Delete", has_saved_selection, "Select a saved view first.") &&
        has_saved_selection) {
      const std::string name = inspector_saved_filters_[inspector_selected_saved_filter_].name;
      inspector_saved_filters_.erase(inspector_saved_filters_.begin() +
                                     inspector_selected_saved_filter_);
      inspector_selected_saved_filter_ = -1;
      inspector_filter_name_[0] = '\0';
      if (PersistSavedInspectorFilters())
        set_status("Deleted view '" + name + "'", false);
    }
    if (has_saved_selection)
      Tooltip("Delete the selected saved view. The active filter remains applied.");

    if (!inspector_filter_status_.empty()) {
      ImGui::PushStyleColor(ImGuiCol_Text, inspector_filter_status_error_ ? kRed : kLive);
      ImGui::TextWrapped("%s", inspector_filter_status_.c_str());
      ImGui::PopStyleColor();
    }
    const bool still_selected =
        inspector_selected_saved_filter_ >= 0 &&
        inspector_selected_saved_filter_ < static_cast<int>(inspector_saved_filters_.size());
    if (still_selected &&
        !inspector_saved_filters_[inspector_selected_saved_filter_].validation_error.empty()) {
      ImGui::TextWrapped(
          "Saved view error: %s",
          inspector_saved_filters_[inspector_selected_saved_filter_].validation_error.c_str());
    }
    ImGui::EndPopup();
  }

  if (changed)
    RequestInspectorQuery(true);
}

void Console::RenderLogsStatus(const cyxwiz::RuntimeLogInspectorResult *result) {
  ImGui::Separator();
  if (result && result->filter_error) {
    ImGui::PushStyleColor(ImGuiCol_Text, kRed);
    ImGui::TextWrapped("%s Filter error at position %zu: %s", ICON_FA_TRIANGLE_EXCLAMATION,
                       result->filter_error->position,
                       result->filter_error->message.c_str());
    ImGui::PopStyleColor();
  }
  if (result && !result->effective_filter.empty()) {
    constexpr size_t kMaxVisible = 140;
    const std::string visible =
        result->effective_filter.size() <= kMaxVisible
            ? result->effective_filter
            : result->effective_filter.substr(0, kMaxVisible - 3) + "...";
    ImGui::TextColored(kFaint, "Active filter: %s", visible.c_str());
    Tooltip(result->effective_filter.c_str());
  }

  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(14.0f, 4.0f));
  if (result) {
    const auto &query = result->query;
    cyxwiz::logs::StatusInput in;
    in.stats = query.store_stats;
    in.shown = query.events.size();
    in.matched = query.matched_count;
    in.high_water = query.high_water_sequence;
    in.truncated = query.truncated;
    in.paused = inspector_paused_;
    in.hidden_through = inspector_after_sequence_;
    const auto view = cyxwiz::logs::BuildStatusView(in);

    bool first = true;
    auto span = [&](const std::string &text, const ImVec4 &color) {
      Flow(ImGui::CalcTextSize(text.c_str()).x, right, first);
      first = false;
      ImGui::TextColored(color, "%s", text.c_str());
    };
    span(std::string(view.live ? ICON_FA_CIRCLE : ICON_FA_PAUSE) + " " + view.state,
         view.live ? kLive : kAmber);
    span("\xC2\xB7 " + view.sentence, kMuted);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
      ImGui::SetTooltip(
          "%s\nOldest retained #%s, newest #%s.\nScanned %zu retained events; query worker: "
          "requested %llu, executed %llu, coalesced %llu, stale discarded %llu.",
          view.tooltip.c_str(),
          cyxwiz::logs::FormatCount(query.store_stats.oldest_sequence).c_str(),
          cyxwiz::logs::FormatCount(query.store_stats.newest_sequence).c_str(),
          query.scanned_count,
          static_cast<unsigned long long>(
              inspector_query_requests_.load(std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              inspector_query_executions_.load(std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              inspector_query_coalesced_.load(std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              inspector_query_stale_.load(std::memory_order_relaxed)));
    }
    if (view.has_losses) {
      span(view.losses, kAmber);
      Tooltip("Dropped: lost while the log was busy. Rejected: malformed events. "
              "Suppressed: repeats collapsed by rate limiting.");
    }
    if (!view.hidden.empty()) {
      span(view.hidden, kAmber);
      Flow(ui::ButtonWidth("Show retained", ui::ButtonSize::Small), right, false);
      if (ui::LinkButton("Show retained")) {
        inspector_after_sequence_ = 0;
        RequestInspectorQuery(true);
      }
    }
    if (!view.truncation.empty())
      span(view.truncation, kAmber);
  } else {
    ImGui::TextColored(kMuted, "Loading runtime events...");
  }
  if (!logs_notice_.empty()) {
    if (ImGui::GetTime() < logs_notice_until_) {
      Flow(ImGui::CalcTextSize(logs_notice_.c_str()).x, right, false);
      ImGui::TextColored(kAccent, "%s", logs_notice_.c_str());
    } else {
      logs_notice_.clear();
    }
  }
  ImGui::PopStyleVar();
  RenderRuntimeLogExportStatus();
  ImGui::Separator();
}

void Console::RenderInspectorTable(const cyxwiz::RuntimeLogInspectorResult *result) {
  const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY |
                                ImGuiTableFlags_SizingFixedFit |
                                ImGuiTableFlags_NoSavedSettings;
  if (result->query.events.empty()) {
    ImGui::Spacing();
    const char *empty =
        result->query.scanned_count == 0 && inspector_after_sequence_ != 0
            ? "No new events since the view was cleared. Show retained brings back "
              "earlier events."
        : result->query.store_stats.size > 0 ? "No events match the current filters."
                                             : "No runtime events yet.";
    ImGui::TextColored(kMuted, "%s", empty);
    return;
  }
  ImFont *mono = cyxwiz::gui::GetCodeFont();
  const float char_w = ImGui::CalcTextSize("0").x;
  const auto &events = result->query.events;
  // Source and Code appear when a shown row has them (Source: a logger other
  // than the Engine's own). Run and Device are in the run header and the
  // details; they are columns only on request (Actions).
  bool any_source = false, any_code = false;
  for (const auto &event : events) {
    any_source = any_source || !cyxwiz::logs::ShownSource(event).empty();
    any_code = any_code || !event.primary_error_code.empty();
  }

  enum Column { kTime, kLevel, kCategory, kSource, kCode, kRun, kDevice, kMessage };
  std::vector<Column> columns = {kTime, kLevel, kCategory};
  if (any_source) columns.push_back(kSource);
  if (any_code) columns.push_back(kCode);
  if (logs_show_run_columns_) {
    columns.push_back(kRun);
    columns.push_back(kDevice);
  }
  columns.push_back(kMessage);
  ImGui::PushFont(mono);
  const float time_w = ImGui::CalcTextSize("00:00:00.000").x + 6.0f;
  ImGui::PopFont();
  const auto column_width = [&](Column column) {
    switch (column) {
    case kTime: return time_w;
    case kLevel: return char_w * 9.0f;
    case kCategory: return char_w * 12.0f;
    case kSource: return char_w * 12.0f;
    case kCode: return char_w * 11.0f;
    case kRun: return char_w * 20.0f;
    case kDevice: return char_w * 14.0f;
    default: return 0.0f;
    }
  };
  const ImGuiStyle &style = ImGui::GetStyle();

  // One table ID per column set: ImGui keeps column widths by index, so when
  // Source or Code appear the old stretched Message width would land on the
  // new column and push Message off the right edge.
  std::string table_id = "RuntimeLogTable";
  for (Column column : columns) table_id += static_cast<char>('a' + column);
  if (!ImGui::BeginTable(table_id.c_str(), static_cast<int>(columns.size()), flags))
    return;
  ImGui::TableSetupScrollFreeze(0, 1);
  for (Column column : columns) {
    static const char *kNames[] = {"Time", "Level", "Category", "Source", "Code", "Run", "Device", "Message"};
    if (column == kMessage)
      ImGui::TableSetupColumn(kNames[column], ImGuiTableColumnFlags_WidthStretch);
    else
      ImGui::TableSetupColumn(kNames[column], ImGuiTableColumnFlags_WidthFixed, column_width(column));
  }
  ImGui::TableHeadersRow();

  // One line per row: an event, a folded run of identical events, or a run
  // header. Rows outside the view are one spacer row above and one below.
  const auto rows = cyxwiz::logs::BuildDisplayRows(events);
  const float line_h = ImGui::GetTextLineHeight();
  const float row_pad = style.CellPadding.y * 2.0f;
  const float row_h = line_h + row_pad;
  const auto row_of_sequence = [&](uint64_t sequence) -> size_t {
    for (size_t i = 0; i < rows.size(); ++i)
      if (rows[i].kind == cyxwiz::logs::DisplayRow::Kind::Event)
        for (size_t e = rows[i].first; e <= rows[i].last; ++e)
          if (events[e].sequence == sequence) return i;
    return rows.size();
  };
  if (inspector_scroll_to_selected_ != 0) {
    const size_t at = row_of_sequence(inspector_scroll_to_selected_);
    if (at < rows.size())
      ImGui::SetScrollY(std::max(0.0f, static_cast<float>(at) * row_h - ImGui::GetWindowHeight() * 0.4f));
    inspector_scroll_to_selected_ = 0;
  }
  const float view_top = ImGui::GetScrollY() - line_h * 2.0f;
  const float view_bottom = ImGui::GetScrollY() + ImGui::GetWindowHeight() + line_h * 2.0f;
  const size_t first = static_cast<size_t>(std::max(0.0f, view_top) / row_h);
  size_t last = std::min(rows.size(), static_cast<size_t>(std::max(0.0f, view_bottom) / row_h) + 1);
  if (first > 0)
    ImGui::TableNextRow(ImGuiTableRowFlags_None, static_cast<float>(first) * row_h);

  const ImU32 header_bg = ImGui::GetColorU32(ImVec4(kPrompt.x, kPrompt.y, kPrompt.z, 0.16f));
  const ImU32 chip_bg = ImGui::GetColorU32(ImVec4(kBorder.x, kBorder.y, kBorder.z, 0.55f));
  const auto level_dot = [&](const ImVec4 &colour) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float r = 3.5f;
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(at.x + r + 1.0f, at.y + line_h * 0.5f), r,
                                                ImGui::GetColorU32(colour));
    ImGui::Dummy(ImVec2(r * 2.0f + 6.0f, line_h));
    ImGui::SameLine(0.0f, 0.0f);
  };
  const auto chip = [&](const std::string &text) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const ImVec2 size = ImGui::CalcTextSize(text.c_str());
    const float pad = 5.0f;
    ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x, at.y + 1.0f),
                                              ImVec2(at.x + size.x + pad * 2.0f, at.y + line_h - 1.0f),
                                              chip_bg, 4.0f);
    ImGui::SetCursorScreenPos(ImVec2(at.x + pad, at.y));
    ImGui::TextColored(kMuted, "%s", text.c_str());
  };
  // Key=value pairs in a message: muted key, monospace value, the rest as text.
  const auto message_line = [&](const std::string &line, const ImVec4 &colour, float width) {
    const ImVec2 start = ImGui::GetCursorScreenPos();
    const float right_edge = start.x + width;
    ImGui::PushClipRect(start, ImVec2(right_edge, start.y + line_h), true);
    bool first_part = true;
    for (const auto &part : cyxwiz::logs::SplitMessageValues(line)) {
      if (!first_part) ImGui::SameLine(0.0f, 0.0f);
      first_part = false;
      switch (part.kind) {
      case cyxwiz::logs::MessageSegment::Kind::Key:
        ImGui::TextColored(kMuted, "%s=", part.text.c_str());
        break;
      case cyxwiz::logs::MessageSegment::Kind::Value:
        ImGui::PushFont(mono);
        ImGui::TextColored(kBright, "%s", part.text.c_str());
        ImGui::PopFont();
        break;
      default:
        ImGui::TextColored(colour, "%s", part.text.c_str());
        break;
      }
    }
    const bool overflow = ImGui::GetItemRectMax().x > right_edge;
    ImGui::PopClipRect();
    if (overflow)
      ImGui::GetWindowDrawList()->AddText(ImVec2(right_edge - char_w * 2.0f, start.y),
                                          ImGui::GetColorU32(kMuted), "\xE2\x80\xA6");
    return overflow;
  };

  for (size_t row = first; row < last; ++row) {
    const auto &display = rows[row];
    const auto &event = events[display.first];
    const auto &last_event = events[display.last];
    ImGui::TableNextRow(ImGuiTableRowFlags_None, row_h);
    ImGui::TableSetColumnIndex(0);
    ImGui::PushID(static_cast<int>(event.sequence));

    if (display.kind == cyxwiz::logs::DisplayRow::Kind::RunHeader) {
      ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, header_bg);
      ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, header_bg);
      const bool selected = inspector_selected_sequence_ == event.sequence;
      if (ImGui::Selectable("##run", selected, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap,
                            ImVec2(0.0f, line_h))) {
        inspector_selected_sequence_ = selected ? 0 : event.sequence;
        if (!selected) pending_scroll_selection_ = event.sequence;
      }
      Tooltip("The lines this run logged follow. Select the header for the run's device record.");
      // The text runs across every column: drawn over the row rectangle
      // (the selectable spans all columns), outside the first cell's clip.
      const ImVec2 row_min = ImGui::GetItemRectMin();
      const ImVec2 row_max = ImGui::GetItemRectMax();
      const std::string header = cyxwiz::logs::RunHeaderText(event);
      const size_t id_end = header.find(" \xC2\xB7 ");
      const std::string id_part = header.substr(0, id_end);
      const std::string rest = id_end == std::string::npos ? std::string() : header.substr(id_end);
      ImDrawList *draw = ImGui::GetWindowDrawList();
      draw->PushClipRect(row_min, ImVec2(row_max.x, row_max.y + 1.0f), false);
      float x = row_min.x + style.CellPadding.x;
      const float y = row_min.y + (row_max.y - row_min.y - line_h) * 0.5f;
      draw->AddText(ImVec2(x, y), ImGui::GetColorU32(kPrompt), ICON_FA_CARET_DOWN);
      x += ImGui::CalcTextSize(ICON_FA_CARET_DOWN).x + style.ItemSpacing.x;
      draw->AddText(ImVec2(x, y), ImGui::GetColorU32(kBright), id_part.c_str());
      x += ImGui::CalcTextSize(id_part.c_str()).x;
      if (!rest.empty()) draw->AddText(ImVec2(x, y), ImGui::GetColorU32(kMuted), rest.c_str());
      draw->PopClipRect();
      ImGui::PopID();
      continue;
    }

    const size_t level = cyxwiz::logs::LevelIndex(event.level);
    const bool problem = cyxwiz::logs::IsProblemLevel(event.level);
    const bool selected =
        std::any_of(events.begin() + static_cast<std::ptrdiff_t>(display.first),
                    events.begin() + static_cast<std::ptrdiff_t>(display.last) + 1,
                    [this](const auto &e) { return e.sequence == inspector_selected_sequence_; });
    if (ImGui::Selectable("##row", selected,
                          ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick |
                              ImGuiSelectableFlags_AllowOverlap,
                          ImVec2(0.0f, line_h))) {
      if (ImGui::IsMouseDoubleClicked(0)) {
        inspector_selected_sequence_ = last_event.sequence;
        ImGui::SetClipboardText(cyxwiz::logs::FormatRow(last_event).c_str());
        SetLogsNotice("Copied row #" + cyxwiz::logs::FormatCount(last_event.sequence));
      } else {
        inspector_selected_sequence_ = selected ? 0 : last_event.sequence;
        if (!selected)
          pending_scroll_selection_ = last_event.sequence;
      }
    }
    if (selected) {
      const ImVec2 min = ImGui::GetItemRectMin();
      const ImVec2 max = ImGui::GetItemRectMax();
      ImGui::GetWindowDrawList()->AddRectFilled(min, ImVec2(min.x + 2.0f, max.y),
                                                ImGui::GetColorU32(kPrompt));
    }
    if (ImGui::BeginPopupContextItem("RuntimeLogContext")) {
      inspector_selected_sequence_ = last_event.sequence;
      if (ImGui::MenuItem("Copy message")) {
        ImGui::SetClipboardText(last_event.message.c_str());
        SetLogsNotice("Copied message");
      }
      if (ImGui::MenuItem("Copy row")) {
        ImGui::SetClipboardText(cyxwiz::logs::FormatRow(last_event).c_str());
        SetLogsNotice("Copied row #" + cyxwiz::logs::FormatCount(last_event.sequence));
      }
      ImGui::EndPopup();
    }
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::PushFont(mono);
    const auto time = cyxwiz::logs::FormatLocalTime(event.timestamp_utc);
    ImGui::TextColored(selected ? kText : kMuted, "%s", time.c_str());
    ImGui::PopFont();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
      ImGui::SetTooltip("%s local\n%s UTC",
                        cyxwiz::logs::FormatLocalTimestamp(event.timestamp_utc).c_str(),
                        cyxwiz::logs::FormatUtcTimestamp(event.timestamp_utc).c_str());
    }
    ImGui::PopID();

    for (size_t c = 1; c < columns.size(); ++c) {
      ImGui::TableSetColumnIndex(static_cast<int>(c));
      switch (columns[c]) {
      case kLevel:
        level_dot(kLevelColors[level]);
        ImGui::TextColored(problem ? kLevelColors[level] : kText, "%s", cyxwiz::logs::kLevelLabels[level]);
        Tooltip(kLevelHelp[level]);
        break;
      case kCategory:
        chip(event.category);
        break;
      case kSource:
        // The Engine's own logger says nothing; a plugin's or an executor's name does.
        if (const std::string source = cyxwiz::logs::ShownSource(event); !source.empty())
          ImGui::TextColored(kMuted, "%s", source.c_str());
        break;
      case kCode:
        if (!event.primary_error_code.empty())
          ImGui::TextColored(problem ? kRed : kText, "%s", event.primary_error_code.c_str());
        break;
      case kRun:
        if (!event.run_id.empty()) {
          ImGui::TextColored(kMuted, "%s", event.run_id.c_str());
          Tooltip(event.run_id.c_str());
        }
        break;
      case kDevice: {
        const auto device = cyxwiz::logs::DeviceLabel(event);
        if (!device.empty()) {
          ImGui::TextColored(kMuted, "%s", device.c_str());
          if (!event.device_name.empty()) Tooltip(event.device_name.c_str());
        }
        break;
      }
      case kMessage: {
        const auto line = cyxwiz::logs::FirstLine(cyxwiz::gui::DrawableText(ImGui::GetFont(), event.message));
        const ImVec4 colour = problem ? kLevelColors[level] : (selected ? kBright : kText);
        float count_w = 0.0f;
        std::string count;
        if (display.count > 1) {
          count = cyxwiz::logs::FormatCount(display.count) + " \xC3\x97";
          count_w = ImGui::CalcTextSize(count.c_str()).x + 14.0f;
        }
        const float cell_w = ImGui::GetContentRegionAvail().x;
        const float text_w = std::max(40.0f, cell_w - count_w);
        const ImVec2 cell_start = ImGui::GetCursorScreenPos();
        const bool overflow = message_line(line.text, colour, text_w);
        if (overflow || line.more_lines)
          Tooltip("The message goes on. Select the row to read all of it.");
        if (display.count > 1) {
          ImGui::SameLine(0.0f, 0.0f);
          ImGui::SetCursorScreenPos(ImVec2(cell_start.x + cell_w - count_w + 4.0f, cell_start.y));
          chip(count);
          Tooltip(cyxwiz::logs::RepeatText(display.count, event.timestamp_utc, last_event.timestamp_utc).c_str());
        }
        break;
      }
      default:
        break;
      }
    }
  }
  if (last < rows.size())
    ImGui::TableNextRow(ImGuiTableRowFlags_None, static_cast<float>(rows.size() - last) * row_h);
  if (logs_auto_scroll_ && !inspector_paused_ &&
      inspector_last_rendered_high_water_ != result->query.high_water_sequence) {
    ImGui::SetScrollY(ImGui::GetScrollMaxY() + static_cast<float>(rows.size()) * row_h);
  }
  inspector_last_rendered_high_water_ = result->query.high_water_sequence;
  ImGui::EndTable();
}

void Console::RenderInspectorDetails(const cyxwiz::RuntimeLogInspectorResult *result) {
  const auto selected =
      std::find_if(result->query.events.begin(), result->query.events.end(),
                   [this](const auto &event) {
                     return event.sequence == inspector_selected_sequence_;
                   });
  if (selected == result->query.events.end())
    return;
  const auto &event = *selected;
  const size_t level = cyxwiz::logs::LevelIndex(event.level);

  ImGui::PushStyleColor(ImGuiCol_ChildBg, kPanelBg);
  ImGui::PushStyleColor(ImGuiCol_Border, kBorder);
  ImGui::BeginChild("RuntimeLogDetails", ImVec2(0, 0), ImGuiChildFlags_AlwaysUseWindowPadding);

  // Header: level, title and code on one line; the actions on the next, so
  // nothing is pushed out when the details sit in a narrow pane (TOFIX159 B3).
  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(kLevelColors[level], "%s %s", kLevelIcons[level],
                     cyxwiz::logs::kLevelLabels[level]);
  ImGui::SameLine();
  const std::string title = cyxwiz::logs::DetailsTitle(event);
  const ImVec2 title_at = ImGui::GetCursorScreenPos();
  ImGui::PushClipRect(title_at,
                      ImVec2(title_at.x + ImGui::GetContentRegionAvail().x, title_at.y + 40.0f), true);
  ImGui::TextColored(kBright, "%s", title.c_str());
  if (!event.primary_error_code.empty()) {
    ImGui::SameLine();
    ImGui::TextColored(kRed, "%s", event.primary_error_code.c_str());
  }
  ImGui::PopClipRect();
  if (ui::SecondaryButton("Copy message")) {
    ImGui::SetClipboardText(event.message.c_str());
    SetLogsNotice("Copied message");
  }
  ImGui::SameLine();
  if (ui::SecondaryButton("Copy row")) {
    ImGui::SetClipboardText(cyxwiz::logs::FormatRow(event).c_str());
    SetLogsNotice("Copied row #" + cyxwiz::logs::FormatCount(event.sequence));
  }
  Tooltip("The row with every field, as one line.");
  ImGui::SameLine();
  if (ImGui::GetContentRegionAvail().x < ui::ButtonWidth("Copy as JSON", ui::ButtonSize::Small))
    ImGui::NewLine();
  if (ui::SecondaryButton("Copy as JSON")) {
    cyxwiz::RuntimeLogRedactionOptions keep_all;
    keep_all.secrets = keep_all.paths = keep_all.dataset_names = keep_all.query_text = keep_all.python_output = false;
    ImGui::SetClipboardText(cyxwiz::RuntimeLogExportService::EventToJson(event, keep_all).dump(2).c_str());
    SetLogsNotice("Copied row #" + cyxwiz::logs::FormatCount(event.sequence) + " as JSON");
  }
  Tooltip("The event with every field, as JSON.");
  ImGui::SameLine();
  const float close_w = ImGui::CalcTextSize("Close").x + 4.0f;
  if (ImGui::GetContentRegionAvail().x > close_w)
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - close_w);
  if (ui::LinkButton("Close"))
    inspector_selected_sequence_ = 0;
  Tooltip("Close details (Esc).");

  // Full message: wrapped, selectable. A JSON ending (a generation sample) is
  // shown formatted under it unless Show raw is on (TOFIX159 B3).
  const auto json = cyxwiz::commands::FindJsonPayload(event.message);
  const float field_w = ImGui::GetContentRegionAvail().x;
  const std::string &shown_message = json && !inspector_raw_json_ ? json->before : event.message;
  std::string wrapped = WrapForWidth(cyxwiz::gui::DrawableText(ImGui::GetFont(), shown_message), field_w - 20.0f);
  const int lines = 1 + static_cast<int>(std::count(wrapped.begin(), wrapped.end(), '\n'));
  const float msg_h = std::min(8, std::max(1, lines)) * ImGui::GetTextLineHeight() +
                      ImGui::GetStyle().FramePadding.y * 2.0f + 2.0f;
  ImGui::PushStyleColor(ImGuiCol_FrameBg, kInputBg);
  ImGui::InputTextMultiline("##RuntimeLogMessage", wrapped.data(), wrapped.size() + 1,
                            ImVec2(-1.0f, msg_h), ImGuiInputTextFlags_ReadOnly);
  ImGui::PopStyleColor();
  Tooltip("Select text to copy part of the message, or use Copy message.");
  if (json) {
    ImGui::TextColored(kMuted, "JSON \xC2\xB7 %zu %s", json->entries, json->entries == 1 ? "entry" : "entries");
    ImGui::SameLine();
    ImGui::Checkbox("Show raw", &inspector_raw_json_);
    if (!inspector_raw_json_) {
      std::string pretty = json->pretty;
      const int json_lines = 1 + static_cast<int>(std::count(pretty.begin(), pretty.end(), '\n'));
      ImGui::PushStyleColor(ImGuiCol_FrameBg, kInputBg);
      ImGui::InputTextMultiline("##RuntimeLogJson", pretty.data(), pretty.size() + 1,
                                ImVec2(-1.0f, std::min(14, std::max(3, json_lines)) * ImGui::GetTextLineHeight() +
                                                  ImGui::GetStyle().FramePadding.y * 2.0f + 2.0f),
                                ImGuiInputTextFlags_ReadOnly);
      ImGui::PopStyleColor();
    }
  }

  // Fields in groups (When, Where, What, Source), two pairs per line; click
  // a value to copy it.
  const auto groups = cyxwiz::logs::DetailGroups(event);
  const float key_w = ImGui::CalcTextSize("Issue codes__").x;
  int group_index = 0;
  for (const auto &group : groups) {
    ImGui::Spacing();
    ImGui::TextColored(kFaint, "%s", group.title.c_str());
    ImGui::PushID(group_index++);
    if (ImGui::BeginTable("RuntimeLogFields", 4, ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("k1", ImGuiTableColumnFlags_WidthFixed, key_w);
      ImGui::TableSetupColumn("v1", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("k2", ImGuiTableColumnFlags_WidthFixed, key_w);
      ImGui::TableSetupColumn("v2", ImGuiTableColumnFlags_WidthStretch);
      const auto &fields = group.fields;
      for (size_t i = 0; i < fields.size(); ++i) {
        if (i % 2 == 0)
          ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(kMuted, "%s", fields[i].first.c_str());
        ImGui::TableNextColumn();
        ImGui::PushID(static_cast<int>(i));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(fields[i].second.c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::IsItemHovered()) {
          ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
          ImGui::SetTooltip("Click to copy");
        }
        if (ImGui::IsItemClicked()) {
          ImGui::SetClipboardText(fields[i].second.c_str());
          SetLogsNotice("Copied " + fields[i].first);
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
    ImGui::PopID();
  }
  ImGui::EndChild();
  ImGui::PopStyleColor(2);
}

void Console::CopyFilteredRuntimeLogs() {
  const auto result = SnapshotInspectorResult();
  if (!result || result->query.events.empty()) {
    SetLogsNotice("Nothing to copy");
    return;
  }
  std::string output;
  for (const auto &event : result->query.events) {
    output += cyxwiz::logs::FormatRow(event);
    output += '\n';
  }
  ImGui::SetClipboardText(output.c_str());
  SetLogsNotice("Copied " + cyxwiz::logs::FormatCount(result->query.events.size()) +
                " rows");
}

void Console::CopySelectedRuntimeLog() {
  const auto result = SnapshotInspectorResult();
  if (!result)
    return;
  const auto selected =
      std::find_if(result->query.events.begin(), result->query.events.end(),
                   [this](const auto &event) {
                     return event.sequence == inspector_selected_sequence_;
                   });
  if (selected == result->query.events.end()) {
    inspector_selected_sequence_ = 0;
    SetLogsNotice("Select a row first");
    return;
  }
  ImGui::SetClipboardText(cyxwiz::logs::FormatRow(*selected).c_str());
  SetLogsNotice("Copied row #" + cyxwiz::logs::FormatCount(selected->sequence));
}

} // namespace gui
