// Console "Commands" session: header, quick commands, command blocks and
// the prompt with suggestions (tofix121). Suggestions and output parsing
// live in core/console_commands_presentation; command execution stays in
// RuntimeConsoleCommandService and console.cpp (pip).

#include "console_palette.h"
#include "console.h"
#include "../core/async_task_manager.h"
#include "../core/console_commands_presentation.h"
#include "../core/runtime_console_commands.h"
#include "../core/runtime_log_presentation.h"
#include "editor_fonts.h"
#include "icons.h"
#include "ui_buttons.h"
#include "separate_windows.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <imgui.h>
#include <imgui_stdlib.h>
#include <imgui_internal.h>
#include <sstream>
#include <unordered_set>

namespace ui = cyxwiz::ui;
namespace cmd = cyxwiz::commands;

namespace {

ImVec4 kMuted;
ImVec4 kFaint;
ImVec4 kText;
ImVec4 kBright;
ImVec4 kGreen;
ImVec4 kAmber;
ImVec4 kRed;
ImVec4 kBlue;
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
  kGreen = p.success;
  kAmber = p.warning;
  kRed = p.error;
  kBlue = p.info;
  kAccent = p.accent_text;
  kPrompt = p.accent;
  kPanelBg = p.panel;
  kInputBg = p.input;
  kBorder = p.border;
  kLevelColors = {p.muted, p.info, p.text, p.warning, p.error, p.critical};
}

constexpr std::array<const char *, 6> kLevelNames = {"Trace", "Debug", "Info",
                                                     "Warn",  "Error", "Critical"};

constexpr const char *kQuickCommands[] = {
    "help",           "show logs errors",      "show errors last 20", "show device active",
    "show training current", "show backend packs", "pip list"};

ImFont *CommandsMonoFont() { return cyxwiz::gui::GetCodeFont(); }

// `text`'s first line cut with "..." to fit `width` pixels.
std::string FitOneLine(const std::string &text, float width) {
  std::string line = text.substr(0, text.find('\n'));
  if (ImGui::CalcTextSize(line.c_str()).x <= width)
    return line;
  while (!line.empty() && ImGui::CalcTextSize((line + "...").c_str()).x > width) {
    line.pop_back();
    while (!line.empty() && (static_cast<unsigned char>(line.back()) & 0xC0) == 0x80)
      line.pop_back();
  }
  return line + "...";
}

std::string Kilobytes(size_t bytes) {
  char buffer[32];
  if (bytes < 1024)
    std::snprintf(buffer, sizeof(buffer), "%zu B", bytes);
  else
    std::snprintf(buffer, sizeof(buffer), "%.1f KB", static_cast<double>(bytes) / 1024.0);
  return buffer;
}

void Tooltip(const char *text) {
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal |
                           ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip("%s", text);
}

void Flow(float width, float right, bool first) {
  if (first)
    return;
  const float x = ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x;
  if (x + width <= right)
    ImGui::SameLine();
}

std::string LocalClock(std::chrono::system_clock::time_point timestamp) {
  auto text = cyxwiz::logs::FormatLocalTime(timestamp);  // HH:MM:SS.mmm
  return text.substr(0, 8);
}

} // namespace

namespace gui {

void Console::SetCommandsNotice(std::string message) {
  command_notice_ = std::move(message);
  command_notice_until_ = ImGui::GetTime() + 2.5;
}

void Console::EnsureCommandForms() {
  if (!command_forms_.empty())
    return;
  std::vector<cmd::CommandSource> sources;
  for (const auto &descriptor : cyxwiz::RuntimeConsoleCommandService::Descriptors()) {
    sources.push_back({descriptor.name, descriptor.usage, descriptor.description,
                       descriptor.detailed_help});
    command_usages_.emplace_back(std::string(descriptor.name),
                                 std::string(descriptor.usage));
  }
  command_forms_ = cmd::BuildCommandForms(sources);
}

void Console::AddBlockLine(uint64_t block, const std::string &message, LogLevel level) {
  const uint64_t previous = current_command_block_;
  current_command_block_ = block;
  AddLog(message, level);
  current_command_block_ = previous;
}

void Console::FinishPipBlock(uint64_t block, bool success) {
  const auto found = command_blocks_.find(block);
  if (found == command_blocks_.end())
    return;
  found->second.running = false;
  found->second.success = success && !found->second.cancelled;
  found->second.task_id = 0;
  found->second.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - found->second.started).count();
}

void Console::PutInPrompt(const std::string &text) {
  std::strncpy(input_buf_, text.c_str(), sizeof(input_buf_) - 1);
  input_buf_[sizeof(input_buf_) - 1] = '\0';
  command_input_focus_pending_ = true;
  command_cursor_to_end_ = 2;
}

void Console::ExecCommand(const char *command) {
  EnsureCommandForms();
  const uint64_t block = ++next_command_block_;
  {
    std::lock_guard<std::mutex> lock(log_mutex_);
    LogEntry entry;
    entry.message = command;
    entry.level = LogLevel::Info;
    entry.timestamp = std::chrono::system_clock::now();
    entry.sequence = ++next_command_sequence_;
    entry.is_command = true;
    entry.block = block;
    items_.push_back(std::move(entry));
    if (items_.size() > 1000)
      items_.pop_front();
  }
  scroll_to_bottom_.store(true, std::memory_order_relaxed);
  auto &state = command_blocks_[block];
  state.command = command;
  state.started = std::chrono::steady_clock::now();

  current_command_block_ = block;
  const auto result = command_service_->Execute(command);
  command_blocks_[block].success = result.success;
  if (result.action != cyxwiz::RuntimeConsoleAction::ExecutePip)
    command_blocks_[block].seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - state.started).count();
  switch (result.action) {
  case cyxwiz::RuntimeConsoleAction::Clear:
    current_command_block_ = 0;
    ClearCommandTranscript();
    return;
  case cyxwiz::RuntimeConsoleAction::ExecutePip:
    ExecutePipCommand(result.action_arguments);
    break;
  case cyxwiz::RuntimeConsoleAction::None:
    break;
  }
  AppendCommandResult(result);
  current_command_block_ = 0;

  // Blocks whose command entry scrolled out of the transcript are dropped.
  if (command_blocks_.size() > 400) {
    std::unordered_set<uint64_t> live;
    for (const auto &entry : SnapshotEntries())
      if (entry.is_command)
        live.insert(entry.block);
    for (auto it = command_blocks_.begin(); it != command_blocks_.end();) {
      if (!it->second.running && !live.count(it->first))
        it = command_blocks_.erase(it);
      else
        ++it;
    }
  }
}

void Console::RenderCommandsSession(bool request_focus) {
  RefreshPalette();
  EnsureCommandForms();
  if (!command_run_pending_.empty()) {
    const std::string run = std::move(command_run_pending_);
    command_run_pending_.clear();
    ExecCommand(run.c_str());
  }
  RenderCommandsHeader();
  RenderCommandQuickRow();

  const ImGuiStyle &style = ImGui::GetStyle();
  const float footer = ImGui::GetFrameHeight() + 20.0f + ImGui::GetTextLineHeight() +
                       style.ItemSpacing.y * 3.0f + 8.0f;
  ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
  ImGui::BeginChild("CommandsTranscript", ImVec2(0, -footer), ImGuiChildFlags_None);
  RenderCommandTranscript();
  ImGui::EndChild();
  ImGui::PopStyleColor();

  RenderCommandInput(request_focus);

  const ImGuiIO &io = ImGui::GetIO();
  if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && io.KeyCtrl) {
    if (ImGui::IsKeyPressed(ImGuiKey_L, false))
      ClearCommandTranscript();
    if (ImGui::IsKeyPressed(ImGuiKey_C, false) && !io.WantTextInput &&
        (selected_command_block_ != 0 || selected_command_sequence_ != 0))
      CopySelectedCommand();
  }
}

void Console::RenderCommandsHeader() {
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));
  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(kBright, "Runtime commands");
  const char *about = "query diagnostics, manage the session filter, run project pip";
  Flow(ImGui::CalcTextSize(about).x, right, false);
  ImGui::TextColored(kMuted, "%s", about);

  const std::string &filter = command_service_->ActiveFilterExpression();
  Flow(ImGui::CalcTextSize("Session filter").x, right, false);
  ImGui::TextColored(kMuted, "%s", filter.empty() ? "No session filter" : "Session filter");
  if (filter.empty()) {
    Tooltip("Set one with: filter set <expression>. It narrows later show logs queries.");
  } else {
    Flow(ImGui::CalcTextSize(filter.c_str()).x + 16.0f, right, false);
    ImGui::TextColored(kAccent, "%s", filter.c_str());
    Tooltip("Combined with every show logs query in this session.");
    Flow(ui::ButtonWidth("Clear filter", ui::ButtonSize::Small), right, false);
    if (ui::SecondaryButton("Clear filter"))
      ExecCommand("filter clear");
  }

  // Running pip command.
  for (const auto &[block, state] : command_blocks_) {
    if (!state.running || state.task_id == 0)
      continue;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - state.started).count();
    const std::string running = std::string(ICON_FA_SPINNER) + " " + state.command +
                                " \xC2\xB7 " + cmd::FormatElapsed(seconds);
    Flow(ImGui::CalcTextSize(running.c_str()).x, right, false);
    ImGui::TextColored(kAccent, "%s", running.c_str());
    Flow(ui::ButtonWidth("Cancel pip", ui::ButtonSize::Small), right, false);
    ImGui::PushID(static_cast<int>(block));
    if (ui::DangerButton("Cancel pip")) {
      command_blocks_[block].cancelled = true;
      cyxwiz::AsyncTaskManager::Instance().Cancel(state.task_id);
      SetCommandsNotice("Cancelling pip...");
    }
    ImGui::PopID();
    break;
  }

  const std::string copy_label = std::string(ICON_FA_COPY) + " Copy all";
  const std::string clear_label = std::string(ICON_FA_TRASH_CAN) + " Clear";
  const char *wraps[] = {"Wrap", "One line"};
  const float wrap_w = ImGui::CalcTextSize("Wrap").x + ImGui::CalcTextSize("One line").x + 48.0f;
  const float buttons = wrap_w + ui::ButtonWidth(copy_label.c_str(), ui::ButtonSize::Small) +
                        ui::ButtonWidth(clear_label.c_str(), ui::ButtonSize::Small) +
                        ImGui::GetStyle().ItemSpacing.x * 2.0f;
  Flow(buttons, right, false);
  if (ImGui::GetItemRectMax().y > ImGui::GetCursorScreenPos().y - 1.0f) {
    const float x = right - buttons;
    if (x > ImGui::GetCursorScreenPos().x)
      ImGui::SetCursorScreenPos(ImVec2(x, ImGui::GetCursorScreenPos().y));
  }
  int wrap_index = commands_wrap_ ? 0 : 1;
  if (ui::SegmentedControl("##commands_wrap", wraps, 2, &wrap_index))
    commands_wrap_ = wrap_index == 0;
  Tooltip("Long log messages: wrap in their own column, or one line each (cut with ...).");
  ImGui::SameLine();
  if (ui::SecondaryButton(copy_label.c_str()))
    CopyCommandTranscript();
  Tooltip("Copy every command and its output.");
  ImGui::SameLine();
  if (ui::SecondaryButton(clear_label.c_str()))
    ClearCommandTranscript();
  Tooltip("Clear this transcript (Ctrl+L). Runtime logs are unchanged.");
  ImGui::PopStyleVar();
  ImGui::Separator();
}

void Console::RenderCommandQuickRow() {
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(kFaint, "Quick");
  ImFont *mono = CommandsMonoFont();
  if (mono)
    ImGui::PushFont(mono);
  for (const char *quick : kQuickCommands) {
    Flow(ui::ChipButtonWidth(quick), right, false);
    if (ui::ChipButton(quick)) {
      ExecCommand(quick);
      command_input_focus_pending_ = true;
    }
  }
  if (mono)
    ImGui::PopFont();
  ImGui::Separator();
}

void Console::RenderCommandTranscript() {
  const auto entries = SnapshotEntries();
  std::unordered_map<uint64_t, std::vector<const LogEntry *>> block_lines;
  std::unordered_set<uint64_t> headers;
  for (const auto &entry : entries) {
    if (entry.is_command)
      headers.insert(entry.block);
    else if (entry.block != 0)
      block_lines[entry.block].push_back(&entry);
  }

  ImFont *mono = CommandsMonoFont();
  if (mono)
    ImGui::PushFont(mono);
  ImGui::Dummy(ImVec2(0.0f, 2.0f));
  ImGui::Indent(6.0f);
  if (entries.empty()) {
    ImGui::PushFont(nullptr);
    ImGui::TextColored(kMuted, "Type a command below or pick a quick command. "
                               "help lists every command.");
    ImGui::PopFont();
  }
  for (const auto &entry : entries) {
    if (entry.is_command) {
      static const std::vector<const LogEntry *> kNone;
      const auto lines = block_lines.find(entry.block);
      RenderCommandBlock(entry, lines == block_lines.end() ? kNone : lines->second);
    } else if (entry.block == 0 || !headers.count(entry.block)) {
      RenderCommandLine(entry, false);
    }
  }
  ImGui::Unindent(6.0f);
  if (mono)
    ImGui::PopFont();

  const bool grew = entries.size() != command_last_entry_count_;
  command_last_entry_count_ = entries.size();
  if (auto_scroll_ && (grew || scroll_to_bottom_.load(std::memory_order_relaxed)))
    ImGui::SetScrollHereY(1.0f);
}

void Console::RenderCommandLine(const LogEntry &entry, bool in_block) {
  const float indent = in_block ? ImGui::CalcTextSize("> ").x + 8.0f : 0.0f;
  if (indent > 0.0f)
    ImGui::Indent(indent);
  ImGui::PushID(static_cast<int>(entry.sequence));

  if (entry.event) {
    RenderEventMessageCell(entry);  // an event row outside a block (rare)
  } else if (const auto summary = cmd::PrettySummary(entry.message)) {
    ImGui::PushFont(nullptr);
    ImGui::TextColored(kMuted, "%s", summary->c_str());
    ImGui::PopFont();
  } else {
    ImVec4 color = kText;
    switch (entry.level) {
    case LogLevel::Warning:
      color = kAmber;
      break;
    case LogLevel::Error:
      color = kRed;
      break;
    case LogLevel::Success:
      color = kGreen;
      break;
    case LogLevel::Debug:
      color = kBlue;
      break;
    case LogLevel::Info:
      break;
    }
    const bool selected = !in_block && selected_command_sequence_ == entry.sequence;
    if (!in_block) {
      ImGui::TextColored(kFaint, "%s", LocalClock(entry.timestamp).c_str());
      ImGui::SameLine();
    }
    // Help structure: "=== Title ===" headings and "Section:" lines stand out.
    const std::string &text = entry.message;
    const bool heading = text.rfind("=== ", 0) == 0;
    const bool section = !text.empty() && text.back() == ':' && text.front() != ' ' &&
                         text.find(' ') == std::string::npos;
    if (entry.level == LogLevel::Info && heading)
      color = kBright;
    else if (entry.level == LogLevel::Info && section)
      color = kAccent;
    ImGui::PushStyleColor(ImGuiCol_Text, selected ? kBright : color);
    ImGui::PushTextWrapPos(0.0f);  // long lines wrap instead of running off
    ImGui::TextUnformatted(text.c_str(), text.c_str() + text.size());
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    if (!in_block) {
      if (ImGui::IsItemClicked()) {
        selected_command_sequence_ = entry.sequence;
        selected_command_block_ = 0;
      }
      if (ImGui::BeginPopupContextItem("LineMenu")) {
        ImGui::PushFont(nullptr);
        if (ImGui::MenuItem("Copy line")) {
          ImGui::SetClipboardText(entry.message.c_str());
          SetCommandsNotice("Copied line");
        }
        ImGui::PopFont();
        ImGui::EndPopup();
      }
    }
  }
  ImGui::PopID();
  if (indent > 0.0f)
    ImGui::Unindent(indent);
}

namespace {

std::string WithThousands(unsigned long long value) {
  std::string digits = std::to_string(value);
  std::string out;
  for (size_t i = 0; i < digits.size(); ++i) {
    if (i > 0 && (digits.size() - i) % 3 == 0)
      out.push_back(',');
    out.push_back(digits[i]);
  }
  return out;
}

}  // namespace

// A "show logs" result as a table: number, time, level and category, then
// source, code and run when any row has one, and the message. Only the newest
// rows show when there are many; a line above says how many are folded.
void Console::RenderEventTable(uint64_t block, const std::vector<const LogEntry *> &rows,
                               const std::string &filter) {
  constexpr size_t kRowsShown = 25;
  std::vector<const cyxwiz::RuntimeLogEvent *> events;
  events.reserve(rows.size());
  for (const auto *row : rows)
    events.push_back(row->event.get());
  const auto columns = cmd::ColumnsForEvents(events);
  const bool expanded = expanded_command_blocks_.count(block) > 0;
  const size_t first = (!expanded && rows.size() > kRowsShown) ? rows.size() - kRowsShown : 0;
  const float indent = ImGui::CalcTextSize("> ").x + 8.0f;
  ImGui::Indent(indent);

  if (first > 0) {
    ImGui::PushFont(nullptr);
    ImGui::TextColored(kMuted, "\xE2\x80\xA6 %zu older %s folded", first, first == 1 ? "row" : "rows");
    ImGui::SameLine(0.0f, 12.0f);
    if (ui::LinkButton("Show all here"))
      expanded_command_blocks_.insert(block);
    ImGui::SameLine(0.0f, 12.0f);
    const std::string open = "Open in Logs shows all " + WithThousands(rows.size());
    if (ui::LinkButton(open.c_str()))
      OpenLogsWithFilter(filter);
    ImGui::PopFont();
  }

  const int count = 5 + (columns.source ? 1 : 0) + (columns.code ? 1 : 0) + (columns.run ? 1 : 0);
  const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit |
                                ImGuiTableFlags_NoSavedSettings | ImGuiTableFlags_PadOuterX;
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(10.0f, 3.0f));
  ImGui::PushStyleColor(ImGuiCol_TableHeaderBg, ImVec4(0, 0, 0, 0));
  const std::string id = "events" + std::to_string(block);
  if (ImGui::BeginTable(id.c_str(), count, flags)) {
    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Time", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Level", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Category", ImGuiTableColumnFlags_WidthFixed);
    if (columns.source)
      ImGui::TableSetupColumn("Source", ImGuiTableColumnFlags_WidthFixed);
    if (columns.code)
      ImGui::TableSetupColumn("Code", ImGuiTableColumnFlags_WidthFixed);
    if (columns.run)
      ImGui::TableSetupColumn("Run", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Message", ImGuiTableColumnFlags_WidthStretch);

    ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
    ImGui::PushFont(nullptr);
    for (int c = 0; c < count; ++c) {
      ImGui::TableSetColumnIndex(c);
      ImGui::TextColored(kFaint, "%s", ImGui::TableGetColumnName(c));
    }
    ImGui::PopFont();

    for (size_t i = first; i < rows.size(); ++i) {
      const LogEntry &entry = *rows[i];
      const cyxwiz::RuntimeLogEvent &event = *entry.event;
      const size_t level =
          std::min<size_t>(static_cast<size_t>(event.level), kLevelNames.size() - 1);
      ImGui::PushID(static_cast<int>(entry.sequence));
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      // The whole row is the click target, as in the Logs tab: it opens the
      // message under the row (RenderEventMessageCell) and closes it again.
      const bool row_open = open_event_text_.count(entry.sequence) > 0;
      if (ImGui::Selectable("##row", row_open,
                            ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap,
                            ImVec2(0.0f, ImGui::GetTextLineHeight()))) {
        if (row_open)
          open_event_text_.erase(entry.sequence);
        else
          open_event_text_[entry.sequence] = event.message;
      }
      if (ImGui::IsItemHovered())
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
      if (row_open) {
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        ImGui::GetWindowDrawList()->AddRectFilled(min, ImVec2(min.x + 2.0f, max.y), ImGui::GetColorU32(kAccent));
      }
      ImGui::SameLine(0.0f, 0.0f);
      ImGui::TextColored(kFaint, "%s", WithThousands(event.sequence).c_str());
      ImGui::TableNextColumn();
      ImGui::TextColored(kMuted, "%s", cyxwiz::logs::FormatLocalTime(event.timestamp_utc).c_str());
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s UTC", cyxwiz::logs::FormatLocalTimestamp(event.timestamp_utc).c_str());
      ImGui::TableNextColumn();
      ImGui::TextColored(kLevelColors[level], "%s", kLevelNames[level]);
      ImGui::TableNextColumn();
      ImGui::TextColored(kMuted, "%s", event.category.c_str());
      if (columns.source) {
        ImGui::TableNextColumn();
        if (const std::string source = cyxwiz::logs::ShownSource(event); !source.empty())
          ImGui::TextColored(kMuted, "%s", source.c_str());
      }
      if (columns.code) {
        ImGui::TableNextColumn();
        if (!event.primary_error_code.empty())
          ImGui::TextColored(kAccent, "%s", event.primary_error_code.c_str());
      }
      if (columns.run) {
        ImGui::TableNextColumn();
        if (!event.run_id.empty())
          ImGui::TextColored(kMuted, "%s", event.run_id.c_str());
      }
      ImGui::TableNextColumn();
      RenderEventMessageCell(entry);
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  ImGui::PopStyleColor();
  ImGui::PopStyleVar();
  ImGui::Unindent(indent);
}

// The message: wrapped in its column or one line (cut with ...). A click
// opens it as selectable text with the event's other fields under it; a
// JSON payload folds behind Show JSON; right-click copies.
void Console::RenderEventMessageCell(const LogEntry &entry) {
  const cyxwiz::RuntimeLogEvent &event = *entry.event;
  const size_t level = std::min<size_t>(static_cast<size_t>(event.level), kLevelNames.size() - 1);
  auto cached = json_cache_.find(entry.sequence);
  if (cached == json_cache_.end())
    cached = json_cache_.emplace(entry.sequence, cmd::FindJsonPayload(event.message)).first;
  const auto &json = cached->second;
  const std::string &text = json ? json->before : event.message;
  const ImVec4 colour = level >= 4 ? kBright : kText;
  if (commands_wrap_) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
  } else {
    ImGui::TextColored(colour, "%s", FitOneLine(text, ImGui::GetContentRegionAvail().x).c_str());
  }
  const bool open = open_event_text_.count(entry.sequence) > 0;
  if (ImGui::IsItemHovered()) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (!open && !commands_wrap_ && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
      ImGui::SetTooltip("%s", text.c_str());
  }
  if (ImGui::IsItemClicked()) {
    if (open)
      open_event_text_.erase(entry.sequence);
    else
      open_event_text_[entry.sequence] = event.message;
  }
  if (ImGui::BeginPopupContextItem("EventMenu")) {
    ImGui::PushFont(nullptr);
    if (ImGui::MenuItem("Copy message")) {
      ImGui::SetClipboardText(event.message.c_str());
      SetCommandsNotice("Copied message");
    }
    if (ImGui::MenuItem("Copy row")) {
      ImGui::SetClipboardText(entry.message.c_str());
      SetCommandsNotice("Copied row");
    }
    ImGui::PopFont();
    ImGui::EndPopup();
  }

  if (json) {
    const bool json_open = open_json_text_.count(entry.sequence) > 0;
    ImGui::PushFont(nullptr);
    if (ui::LinkButton(json_open ? "Hide JSON" : "Show JSON")) {
      if (json_open)
        open_json_text_.erase(entry.sequence);
      else
        open_json_text_[entry.sequence] = json->pretty;
    }
    ImGui::SameLine();
    ImGui::TextColored(kFaint, "JSON \xC2\xB7 %s \xC2\xB7 %zu %s", Kilobytes(json->bytes).c_str(),
                       json->entries, json->entries == 1 ? "entry" : "entries");
    ImGui::PopFont();
    if (auto found = open_json_text_.find(entry.sequence); found != open_json_text_.end()) {
      const int lines = static_cast<int>(std::count(found->second.begin(), found->second.end(), '\n')) + 1;
      ImGui::InputTextMultiline("##json", &found->second,
                                ImVec2(-1.0f, ImGui::GetTextLineHeightWithSpacing() *
                                                  static_cast<float>(std::clamp(lines, 3, 16)) + 8.0f),
                                ImGuiInputTextFlags_ReadOnly);
    }
  }
  if (auto found = open_event_text_.find(entry.sequence); found != open_event_text_.end()) {
    // As the Logs details: the whole message, wrapped to the column, in a
    // field as tall as it needs (up to 12 lines, then it scrolls).
    const float field_w = ImGui::GetContentRegionAvail().x;
    std::string wrapped =
        WrapForWidth(cyxwiz::gui::DrawableText(ImGui::GetFont(), found->second), field_w - 20.0f);
    const int lines = 1 + static_cast<int>(std::count(wrapped.begin(), wrapped.end(), '\n'));
    const float field_h = static_cast<float>(std::clamp(lines, 1, 12)) * ImGui::GetTextLineHeight() +
                          ImGui::GetStyle().FramePadding.y * 2.0f + 2.0f;
    ImGui::InputTextMultiline("##message", &wrapped, ImVec2(-1.0f, field_h), ImGuiInputTextFlags_ReadOnly);
    ImGui::PushFont(nullptr);
    if (ui::LinkButton("Copy message")) {
      ImGui::SetClipboardText(event.message.c_str());
      SetCommandsNotice("Copied message");
    }
    ImGui::SameLine(0.0f, 12.0f);
    if (ui::LinkButton("Copy row")) {
      ImGui::SetClipboardText(entry.message.c_str());
      SetCommandsNotice("Copied row");
    }
    ImGui::SameLine(0.0f, 12.0f);
    if (ui::LinkButton("Close"))
      open_event_text_.erase(entry.sequence);
    ImGui::PopFont();
    const std::string fields = cmd::EventFieldsLine(event);
    if (!fields.empty()) {
      ImGui::PushFont(nullptr);
      ImGui::PushTextWrapPos(0.0f);
      ImGui::TextColored(kFaint, "%s", fields.c_str());
      ImGui::PopTextWrapPos();
      ImGui::PopFont();
    }
  }
}

void Console::RenderCommandBlock(const LogEntry &command,
                                 const std::vector<const LogEntry *> &lines) {
  const auto found = command_blocks_.find(command.block);
  const CommandBlockState fallback;
  const CommandBlockState &state = found == command_blocks_.end() ? fallback : found->second;
  std::vector<const LogEntry *> text_lines;
  std::vector<const LogEntry *> event_rows;
  std::vector<const cyxwiz::RuntimeLogEvent *> events;
  for (const auto *line : lines) {
    if (line->event) {
      event_rows.push_back(line);
      events.push_back(line->event.get());
    } else {
      text_lines.push_back(line);
    }
  }
  const auto logs_filter = block_logs_filters_.find(command.block);
  const bool unknown = !state.running && !state.success && !text_lines.empty() &&
                       cmd::IsUnknownCommandLine(text_lines.front()->message);
  const double seconds =
      state.running
          ? std::chrono::duration<double>(std::chrono::steady_clock::now() - state.started).count()
          : state.seconds;
  const auto status = cmd::BuildBlockStatus(state.running, state.success, state.cancelled, seconds,
                                            event_rows.size(), unknown);

  ImDrawList *dl = ImGui::GetWindowDrawList();
  ImDrawListSplitter splitter;
  splitter.Split(dl, 2);
  splitter.SetCurrentChannel(dl, 1);
  const ImVec2 start = ImGui::GetCursorScreenPos();
  const float full_w = ImGui::GetContentRegionAvail().x;
  ImGui::PushID(static_cast<int>(command.block));
  ImGui::BeginGroup();

  // Header: prompt and command; at the right the outcome (a dot and a word,
  // the rows, the duration), the time, and the way to the Logs tab.
  ImGui::TextColored(kPrompt, "\xE2\x80\xBA");
  ImGui::SameLine();
  ImGui::TextColored(kBright, "%s", command.message.c_str());
  const std::string when = LocalClock(command.timestamp);
  ImVec4 status_color = kGreen;
  switch (status.kind) {
  case cmd::BlockStatus::Kind::Ok:
    break;
  case cmd::BlockStatus::Kind::Error:
    status_color = kRed;
    break;
  case cmd::BlockStatus::Kind::Running:
    status_color = kAccent;
    break;
  case cmd::BlockStatus::Kind::Cancelled:
    status_color = kAmber;
    break;
  }
  std::vector<std::pair<std::string, std::string>> links;  // label, filter
  if (logs_filter != block_logs_filters_.end()) {
    links.emplace_back("Open in Logs", logs_filter->second);
    const std::string run = cmd::SharedRunId(events);
    if (!run.empty() && logs_filter->second.find(run) == std::string::npos)
      links.emplace_back("Open in Logs with this run", cmd::FilterWithRun(logs_filter->second, run));
  }
  ImGui::PushFont(nullptr);
  const float line_h = ImGui::GetTextLineHeight();
  const float dot = 7.0f;
  const std::string when_text = " \xC2\xB7 " + when;
  float width = dot + 6.0f + ImGui::CalcTextSize(status.text.c_str()).x +
                ImGui::CalcTextSize(when_text.c_str()).x;
  for (const auto &[label, filter] : links)
    width += 12.0f + ImGui::CalcTextSize(label.c_str()).x;
  ImGui::SameLine();
  const float x = start.x + full_w - width - 8.0f;
  if (x > ImGui::GetCursorScreenPos().x)
    ImGui::SetCursorScreenPos(ImVec2(x, ImGui::GetCursorScreenPos().y));
  const ImVec2 at = ImGui::GetCursorScreenPos();
  dl->AddCircleFilled(ImVec2(at.x + dot * 0.5f, at.y + line_h * 0.5f + 1.0f), dot * 0.5f,
                      ImGui::GetColorU32(status_color));
  ImGui::Dummy(ImVec2(dot, line_h));
  ImGui::SameLine(0.0f, 6.0f);
  ImGui::TextColored(status_color, "%s", status.text.c_str());
  ImGui::SameLine(0.0f, 0.0f);
  ImGui::TextColored(kFaint, "%s", when_text.c_str());
  for (const auto &[label, filter] : links) {
    ImGui::SameLine(0.0f, 12.0f);
    if (ui::LinkButton(label.c_str()))
      OpenLogsWithFilter(filter);
    Tooltip(filter.empty() ? "Show these events in the Logs session."
                           : ("Show these events in the Logs session, filtered by: " + filter).c_str());
  }
  ImGui::PopFont();

  if (unknown) {
    // What to type instead, from the forms the command help publishes.
    const auto hint = cmd::HintForUnknownCommand(command_forms_, command.message);
    ImGui::Indent(ImGui::CalcTextSize("> ").x + 8.0f);
    ImGui::PushFont(nullptr);
    ImGui::TextColored(kBright, "No command \"%s\".", hint.missing.c_str());
    if (!hint.suggestion.empty()) {
      ImGui::SameLine();
      ImGui::TextColored(kMuted, "Did you mean");
      ImGui::SameLine();
      if (ui::LinkButton(hint.suggestion.c_str()))
        PutInPrompt(hint.suggestion_insert);
      Tooltip("Put this form in the prompt.");
      ImGui::SameLine(0.0f, 0.0f);
      ImGui::TextColored(kMuted, "?");
    }
    ImGui::SameLine();
    ImGui::TextColored(kMuted, "Type");
    ImGui::SameLine();
    if (ui::LinkButton(hint.help_command.c_str()))
      command_run_pending_ = hint.help_command;
    ImGui::SameLine();
    if (hint.help_command == "help")
      ImGui::TextColored(kMuted, "for the list of commands.");
    else
      ImGui::TextColored(kMuted, "for the %s commands.", hint.help_command.substr(5).c_str());
    ImGui::PopFont();
    ImGui::Unindent(ImGui::CalcTextSize("> ").x + 8.0f);
  } else {
    for (const auto *line : text_lines)
      RenderCommandLine(*line, true);
  }
  if (!event_rows.empty())
    RenderEventTable(command.block, event_rows,
                     logs_filter == block_logs_filters_.end() ? std::string() : logs_filter->second);

  // A wrong form of a known command names the right one.
  if (status.kind == cmd::BlockStatus::Kind::Error && !unknown) {
    const std::string name = cmd::CommandName(command.message);
    const auto usage = std::find_if(command_usages_.begin(), command_usages_.end(),
                                    [&name](const auto &item) { return item.first == name; });
    const bool has_usage_line = std::any_of(lines.begin(), lines.end(), [](const auto *line) {
      return line->message.rfind("Usage:", 0) == 0;
    });
    if (usage != command_usages_.end()) {
      ImGui::Indent(ImGui::CalcTextSize("> ").x + 8.0f);
      ImGui::PushFont(nullptr);
      if (!has_usage_line) {
        ImGui::TextColored(kMuted, "Usage:");
        ImGui::SameLine();
        ImGui::TextColored(kAccent, "%s", usage->second.c_str());
      }
      ImGui::TextColored(kMuted, "help %s lists every form and example.", name.c_str());
      ImGui::PopFont();
      ImGui::Unindent(ImGui::CalcTextSize("> ").x + 8.0f);
    }
  }
  ImGui::EndGroup();

  const ImVec2 min(start.x - 6.0f, start.y - 3.0f);
  const ImVec2 max(start.x + full_w - 2.0f, ImGui::GetItemRectMax().y + 3.0f);
  const bool hovered = ImGui::IsMouseHoveringRect(min, max) && ImGui::IsWindowHovered();
  splitter.SetCurrentChannel(dl, 0);
  if (status.kind == cmd::BlockStatus::Kind::Error)
    dl->AddRectFilled(min, max, ImGui::GetColorU32(::gui::CurrentConsolePalette().error_card), 6.0f);
  if (status.kind == cmd::BlockStatus::Kind::Running)
    dl->AddRectFilled(ImVec2(min.x, min.y), ImVec2(min.x + 2.0f, max.y),
                      ImGui::GetColorU32(kPrompt));
  if (selected_command_block_ == command.block)
    dl->AddRectFilled(min, max, ImGui::GetColorU32(::gui::CurrentConsolePalette().selection),
                      6.0f);
  else if (hovered)
    dl->AddRectFilled(min, max, ImGui::GetColorU32(::gui::CurrentConsolePalette().hover), 6.0f);
  splitter.Merge(dl);

  if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
    selected_command_block_ = command.block;
    selected_command_sequence_ = 0;
  }
  if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
    selected_command_block_ = command.block;
    ImGui::OpenPopup("BlockMenu");
  }
  if (ImGui::BeginPopup("BlockMenu")) {
    ImGui::PushFont(nullptr);
    if (ImGui::MenuItem("Copy command and output", "Ctrl+C")) {
      ImGui::SetClipboardText(CommandBlockText(command.block).c_str());
      SetCommandsNotice("Copied command and output");
    }
    if (ImGui::MenuItem("Copy command")) {
      ImGui::SetClipboardText(command.message.c_str());
      SetCommandsNotice("Copied command");
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Run again", nullptr, false, !state.running))
      command_run_pending_ = command.message;
    if (ImGui::MenuItem("Edit in prompt"))
      PutInPrompt(command.message);
    ImGui::PopFont();
    ImGui::EndPopup();
  }
  ImGui::PopID();
  ImGui::Dummy(ImVec2(0.0f, 6.0f));
}

std::string Console::CommandBlockText(uint64_t block) const {
  std::string text;
  for (const auto &entry : SnapshotEntries()) {
    if (entry.block != block)
      continue;
    text += entry.is_command ? "> " + entry.message : "  " + entry.message;
    text += '\n';
  }
  return text;
}

void Console::CopyCommandTranscript() {
  const auto entries = SnapshotEntries();
  if (entries.empty()) {
    SetCommandsNotice("Nothing to copy");
    return;
  }
  std::string text;
  for (const auto &entry : entries) {
    if (entry.is_command)
      text += "[" + LocalClock(entry.timestamp) + "] > " + entry.message;
    else if (entry.block != 0)
      text += "  " + entry.message;
    else
      text += "[" + LocalClock(entry.timestamp) + "] " + GetLevelPrefix(entry.level) + " " +
              entry.message;
    text += '\n';
  }
  ImGui::SetClipboardText(text.c_str());
  SetCommandsNotice("Copied the whole transcript");
}

void Console::CopySelectedCommand() {
  if (selected_command_block_ != 0) {
    ImGui::SetClipboardText(CommandBlockText(selected_command_block_).c_str());
    SetCommandsNotice("Copied command and output");
    return;
  }
  for (const auto &entry : SnapshotEntries()) {
    if (entry.sequence == selected_command_sequence_) {
      ImGui::SetClipboardText(entry.message.c_str());
      SetCommandsNotice("Copied line");
      return;
    }
  }
  selected_command_sequence_ = 0;
}

void Console::RenderCommandInput(bool request_focus) {
  if (request_focus)
    command_input_focus_pending_ = true;
  const ImGuiStyle &style = ImGui::GetStyle();
  ImFont *mono = CommandsMonoFont();

  const ImGuiID input_id = ImGui::GetID("##command_input");
  const bool active = ImGui::GetActiveID() == input_id;
  if (active) {
    // Escape would revert the text: it only closes the suggestions.
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false))
      command_suggest_open_ = false;
    ImGui::SetKeyOwner(ImGuiKey_Escape, ImGui::GetID("##command_keys"),
                       ImGuiInputFlags_LockThisFrame);
    if (command_suggest_open_ && !command_matches_.empty() &&
        (ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
         ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))) {
      command_accept_pending_ = true;  // applied in the callback, same frame
    }
  }

  // Box: prompt, input, usage hint, Run.
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const ImVec2 box_min = ImGui::GetCursorScreenPos();
  const float box_h = ImGui::GetFrameHeight() + 12.0f;
  const ImVec2 box_max(box_min.x + avail_w, box_min.y + box_h);
  ImDrawList *dl = ImGui::GetWindowDrawList();
  dl->AddRectFilled(box_min, box_max, ImGui::GetColorU32(kInputBg), 8.0f);

  std::string hint;
  if (const auto usage = cmd::UsageFormFor(command_forms_, input_buf_)) {
    const auto &form = command_forms_[*usage];
    const auto described = std::find_if(
        cyxwiz::RuntimeConsoleCommandService::Descriptors().begin(),
        cyxwiz::RuntimeConsoleCommandService::Descriptors().end(),
        [&form](const auto &d) { return d.name == form.command; });
    hint = form.command + " \xC2\xB7 " +
           (described != cyxwiz::RuntimeConsoleCommandService::Descriptors().end()
                ? std::string(described->description)
                : form.description);
  }
  const char *run_label = "Run";
  const float run_w = ui::ButtonWidth(run_label, ui::ButtonSize::Small);
  const float hint_w = hint.empty() ? 0.0f : ImGui::CalcTextSize(hint.c_str()).x + 12.0f;
  const float prompt_w = 26.0f;

  ImGui::SetCursorScreenPos(ImVec2(box_min.x + 10.0f, box_min.y + 6.0f));
  if (mono)
    ImGui::PushFont(mono);
  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(kPrompt, ">");
  ImGui::SameLine(0.0f, 0.0f);
  ImGui::SetCursorScreenPos(ImVec2(box_min.x + prompt_w, box_min.y + 6.0f));
  ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
  ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
  const float input_w =
      std::max(120.0f, avail_w - prompt_w - hint_w - run_w - style.ItemSpacing.x * 2 - 12.0f);
  ImGui::SetNextItemWidth(input_w);
  if (command_input_focus_pending_)
    ImGui::SetKeyboardFocusHere();
  const ImGuiInputTextFlags flags =
      ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackHistory |
      ImGuiInputTextFlags_CallbackCompletion | ImGuiInputTextFlags_CallbackAlways;
  command_accepted_ = false;
  const bool submitted = ImGui::InputTextWithHint(
      "##command_input", "Type a command, e.g. show logs errors", input_buf_,
      IM_ARRAYSIZE(input_buf_), flags, &Console::InputTextCallback, this);
  const bool input_active = ImGui::IsItemActive();
  const ImVec2 input_min = ImGui::GetItemRectMin();
  if (command_input_focus_pending_ && input_active)
    command_input_focus_pending_ = false;
  ImGui::PopStyleVar();
  ImGui::PopStyleColor();

  // Ghost text: the rest of the selected suggestion.
  if (command_suggest_open_ && !command_matches_.empty() && input_active) {
    const auto &form =
        command_forms_[command_matches_[std::clamp(command_match_selected_, 0,
                                                    static_cast<int>(command_matches_.size()) -
                                                        1)]];
    const size_t typed = std::strlen(input_buf_);
    if (form.form.size() > typed) {
      const float text_w = ImGui::CalcTextSize(input_buf_).x;
      dl->AddText(ImVec2(input_min.x + style.FramePadding.x + text_w,
                         input_min.y + style.FramePadding.y),
                  ImGui::GetColorU32(kFaint),
                  form.form.c_str() + typed);
    }
  }
  const float suggest_anchor_y = box_min.y;
  if (mono)
    ImGui::PopFont();

  if (!hint.empty()) {
    ImGui::SameLine();
    ImGui::TextColored(kFaint, "%s", hint.c_str());
  }
  ImGui::SameLine();
  ImGui::SetCursorScreenPos(ImVec2(box_max.x - run_w - 8.0f, box_min.y + 6.0f));
  const bool has_text = input_buf_[0] != '\0';
  const bool run_clicked = ui::PrimaryButton(run_label, has_text, "Type a command first.",
                                             ui::ButtonSize::Small);

  if ((submitted && !command_accepted_) || run_clicked) {
    if (input_buf_[0]) {
      const std::string command = input_buf_;
      input_buf_[0] = '\0';
      command_suggest_open_ = false;
      ExecCommand(command.c_str());
    }
    command_input_focus_pending_ = true;
  } else if (command_accepted_) {
    command_input_focus_pending_ = true;
    command_cursor_to_end_ = 2;
  }

  // Keep the suggestion list in step with the text.
  if (!command_accepted_) {
    command_matches_ = cmd::MatchForms(command_forms_, input_buf_);
    if (command_matches_.empty())
      command_suggest_open_ = false;
    else if (input_active && !command_suggest_open_ && command_last_input_ != input_buf_)
      command_suggest_open_ = true;  // typing opens it
    command_match_selected_ =
        std::clamp(command_match_selected_, 0,
                   std::max(0, static_cast<int>(command_matches_.size()) - 1));
  }

  command_last_input_ = input_buf_;

  // Hints row.
  ImGui::SetCursorScreenPos(ImVec2(box_min.x, box_max.y + 6.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(14.0f, 4.0f));
  ImGui::TextColored(kFaint, "Enter run   Up/Down history   Tab complete   "
                             "Ctrl+L clear   Esc close suggestions");
  const char *scroll_label = auto_scroll_ ? "Auto-scroll on" : "Auto-scroll off";
  ImGui::SameLine();
  float notice_x = ImGui::GetCursorScreenPos().x;
  if (!command_notice_.empty()) {
    if (ImGui::GetTime() < command_notice_until_) {
      ImGui::TextColored(kAccent, "%s", command_notice_.c_str());
      ImGui::SameLine();
      notice_x = ImGui::GetCursorScreenPos().x;
    } else {
      command_notice_.clear();
    }
  }
  const float scroll_x = box_max.x - ImGui::CalcTextSize(scroll_label).x;
  if (scroll_x > notice_x)
    ImGui::SetCursorScreenPos(ImVec2(scroll_x, ImGui::GetCursorScreenPos().y));
  ImGui::TextColored(auto_scroll_ ? kFaint : kAmber, "%s", scroll_label);
  if (ImGui::IsItemHovered()) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    ImGui::SetTooltip("Click to turn auto-scroll %s", auto_scroll_ ? "off" : "on");
  }
  if (ImGui::IsItemClicked())
    auto_scroll_ = !auto_scroll_;
  ImGui::PopStyleVar();

  if (command_suggest_open_ && !command_matches_.empty()) {
    ::gui::NextWindowFollowsCurrent();
    ImGui::SetNextWindowPos(ImVec2(box_min.x, suggest_anchor_y - 4.0f), ImGuiCond_Always,
                            ImVec2(0.0f, 1.0f));
    RenderCommandSuggestions();
  }
}

void Console::RenderCommandSuggestions() {
  ImFont *mono = CommandsMonoFont();
  ImGui::PushStyleColor(ImGuiCol_WindowBg, kPanelBg);
  ImGui::PushStyleColor(ImGuiCol_Border, kBorder);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
  const ImGuiWindowFlags flags =
      ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoDocking;
  if (ImGui::Begin("##command_suggestions", nullptr, flags)) {
    ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    float form_w = 0.0f;
    if (mono)
      ImGui::PushFont(mono);
    for (const size_t index : command_matches_)
      form_w = std::max(form_w, ImGui::CalcTextSize(command_forms_[index].form.c_str()).x);
    if (mono)
      ImGui::PopFont();
    for (size_t i = 0; i < command_matches_.size(); ++i) {
      const auto &form = command_forms_[command_matches_[i]];
      const bool selected = static_cast<int>(i) == command_match_selected_;
      ImGui::PushID(static_cast<int>(i));
      const ImVec2 row = ImGui::GetCursorScreenPos();
      if (ImGui::Selectable("##form", selected, 0,
                            ImVec2(form_w + 320.0f, ImGui::GetTextLineHeight() + 2.0f))) {
        std::strncpy(input_buf_, form.insert_text.c_str(), sizeof(input_buf_) - 1);
        input_buf_[sizeof(input_buf_) - 1] = '\0';
        command_suggest_open_ = false;
        command_input_focus_pending_ = true;
        command_cursor_to_end_ = 2;
      }
      if (selected && command_scroll_selected_)
        ImGui::SetScrollHereY();
      ImGui::SetCursorScreenPos(ImVec2(row.x + 6.0f, row.y + 1.0f));
      if (mono)
        ImGui::PushFont(mono);
      ImGui::TextColored(selected ? kBright : kText, "%s", form.form.c_str());
      if (mono)
        ImGui::PopFont();
      ImGui::SameLine(form_w + 24.0f);
      ImGui::TextColored(kMuted, "%s", form.description.c_str());
      ImGui::PopID();
    }
    command_scroll_selected_ = false;
    ImGui::TextColored(kFaint, "Tab or Enter insert \xC2\xB7 Up/Down choose \xC2\xB7 Esc close "
                               "\xC2\xB7 %d form%s",
                       static_cast<int>(command_matches_.size()),
                       command_matches_.size() == 1 ? "" : "s");
  }
  ImGui::End();
  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor(2);
}

int Console::InputTextCallback(ImGuiInputTextCallbackData *data) {
  return static_cast<Console *>(data->UserData)->HandleInputTextCallback(data);
}

int Console::HandleInputTextCallback(ImGuiInputTextCallbackData *data) {
  const auto insert = [data](const std::string &text) {
    data->DeleteChars(0, data->BufTextLen);
    data->InsertChars(0, text.c_str());
  };
  const bool list_open = command_suggest_open_ && !command_matches_.empty();

  if (data->EventFlag == ImGuiInputTextFlags_CallbackHistory) {
    if (list_open) {
      const int count = static_cast<int>(command_matches_.size());
      command_match_selected_ = (command_match_selected_ +
                                 (data->EventKey == ImGuiKey_UpArrow ? count - 1 : 1)) %
                                count;
      command_scroll_selected_ = true;
      return 0;
    }
    const auto command = data->EventKey == ImGuiKey_UpArrow
                             ? command_service_->PreviousCommand()
                             : command_service_->NextCommand();
    if (command)
      insert(*command);
    return 0;
  }

  if (data->EventFlag == ImGuiInputTextFlags_CallbackCompletion) {
    const auto matches = cmd::MatchForms(command_forms_, std::string(data->Buf, data->BufTextLen));
    if (list_open) {
      insert(command_forms_[command_matches_[command_match_selected_]].insert_text);
      command_suggest_open_ = false;
    } else if (matches.size() == 1) {
      insert(command_forms_[matches.front()].insert_text);
    } else if (!matches.empty()) {
      command_matches_ = matches;
      command_match_selected_ = 0;
      command_suggest_open_ = true;
    } else {
      SetCommandsNotice("No command starts with that");
    }
    return 0;
  }

  if (data->EventFlag == ImGuiInputTextFlags_CallbackAlways) {
    if (command_accept_pending_) {
      command_accept_pending_ = false;
      if (list_open) {
        insert(command_forms_[command_matches_[command_match_selected_]].insert_text);
        command_suggest_open_ = false;
        command_accepted_ = true;
      }
    }
    if (command_cursor_to_end_ > 0) {
      --command_cursor_to_end_;
      data->CursorPos = data->BufTextLen;
      data->SelectionStart = data->SelectionEnd = data->CursorPos;
    }
  }
  return 0;
}

} // namespace gui
