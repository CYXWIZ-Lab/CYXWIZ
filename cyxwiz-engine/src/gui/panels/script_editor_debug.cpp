// Script Editor debugger UI (TOFIX133 P6, approved boards 11-12). The run
// is debugged on the script worker by python_tools/cyxwiz_debug.py; this
// file starts it, draws its toolbar, sends the commands and follows the
// paused line.

#include "script_editor.h"

#include "../../scripting/script_output_sink.h"
#include "../../core/editor/breakpoint_lines.h"
#include "../../scripting/scripting_engine.h"
#include "../editor_fonts.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace cyxwiz {

namespace {
// "%%" section markers are not Python: blank them, keeping the line numbers
// the breakpoints and the paused line refer to.
std::string WithoutSectionMarkers(const std::string& text) {
    std::string out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(start, end - start);
        const size_t a = line.find_first_not_of(" \t\r");
        const size_t b = line.find_last_not_of(" \t\r");
        if (a != std::string::npos && line.substr(a, b - a + 1) == "%%") line.clear();
        out += line;
        if (end == text.size()) break;
        out += '\n';
        start = end + 1;
    }
    return out;
}
}  // namespace

std::vector<scripting::DebugBreakpoint> ScriptEditorPanel::DebugBreakpointsFor(const EditorTab& tab,
                                                                                                const Cell* cell) const {
    return cell ? cell->breakpoints : tab.breakpoints;
}

void ScriptEditorPanel::SyncDebugBreakpoints() {
    if (!debug_run_.active || !scripting_engine_) return;
    const int index = FindTabIndex(debug_run_.document_id);
    if (index < 0) return;
    const EditorTab& tab = *tabs_[index];
    const Cell* cell = nullptr;
    if (!debug_run_.cell_id.empty())
        for (int i = 0; i < tab.cell_manager.GetCellCount(); ++i)
            if (tab.cell_manager.GetCell(i).id == debug_run_.cell_id) cell = &tab.cell_manager.GetCell(i);
    scripting_engine_->DebugSetBreakpoints(DebugBreakpointsFor(tab, cell));
}

CodeEditor* ScriptEditorPanel::DebugEditorFor(const std::string& file, EditorTab** tab_out) {
    if (!debug_run_.active || file.empty() || file != debug_.file) return nullptr;  // other files are not debugged
    const int index = FindTabIndex(debug_run_.document_id);
    if (index < 0) return nullptr;
    EditorTab& tab = *tabs_[index];
    if (tab_out) *tab_out = &tab;
    if (debug_run_.cell_id.empty()) return tab.cell_mode ? nullptr : &tab.editor;
    for (int i = 0; i < tab.cell_manager.GetCellCount(); ++i) {
        Cell& cell = tab.cell_manager.GetCell(i);
        if (cell.id == debug_run_.cell_id) return &cell.editor;
    }
    return nullptr;
}

// Once per frame: the engine's snapshot, the paused line, the end of the run.
void ScriptEditorPanel::UpdateDebugState() {
    if (!scripting_engine_) return;
    debug_ = scripting_engine_->GetDebugSnapshot();
    if (!debug_run_.active) return;
    if (debug_.version != debug_seen_version_) {
        debug_seen_version_ = debug_.version;
        if (debug_.state == "paused") {
            debug_frame_ = 0;
            // Bring the paused line into view (and its tab or cell).
            if (!debug_.stack.empty()) {
                EditorTab* tab = nullptr;
                if (CodeEditor* code = DebugEditorFor(debug_.stack.front().file, &tab)) {
                    const int index = FindTabIndex(tab->document_id);
                    if (index >= 0 && index != active_tab_index_) active_tab_index_ = index;
                    code->GoToLine(std::max(0, debug_.stack.front().line - 1));
                    if (!debug_run_.cell_id.empty())
                        for (int i = 0; i < tab->cell_manager.GetCellCount(); ++i)
                            if (tab->cell_manager.GetCell(i).id == debug_run_.cell_id) tab->scroll_to_cell = i;
                }
            }
        }
    }
    // The run ended (finished, stopped, failed): leave debugging.
    const bool cell_run = !debug_run_.cell_id.empty();
    if (debug_.state == "idle" && !scripting_engine_->IsScriptRunning() && (cell_run || !script_running_)) {
        debug_run_ = DebugRun{};
        debug_frame_ = 0;
    }
}

void ScriptEditorPanel::DebugCommand(const char* command) {
    if (scripting_engine_ && scripting_engine_->IsDebugPaused()) scripting_engine_->DebugCommand(command);
}

void ScriptEditorPanel::StopDebugging() {
    if (!scripting_engine_ || !debug_run_.active) return;
    scripting_engine_->StopScript();  // a paused run ends at once, a running one at its next line
    spdlog::info("Debugging stopped");
}

// Board 11: state, Continue (or Pause while running), steps, Stop.
void ScriptEditorPanel::RenderDebugToolbar() {
    if (!debug_run_.active) return;
    const ui::Tokens& t = ui::CurrentTokens();
    const bool paused = debug_.state == "paused";
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetFrameHeight() + 10.0f;
    ImGui::Dummy(ImVec2(0.0f, 5.0f));
    ImGui::SetCursorScreenPos(ImVec2(p.x + 8.0f, p.y + 5.0f));

    // State pill.
    std::string state = "Running...";
    ImVec4 dot = t.running;
    if (paused) {
        const auto& top = debug_.stack.empty() ? scripting::DebugFrame{} : debug_.stack.front();
        const char* why = debug_.reason == "breakpoint" ? "Paused at a breakpoint"
                          : debug_.reason == "error"    ? "Stopped on an error"
                          : debug_.reason == "pause"    ? "Paused"
                                                        : "Paused after a step";
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s \xC2\xB7 %s, line %d", why, top.name.c_str(), top.line);
        state = buf;
        dot = debug_.reason == "error" ? t.error : t.warning;
    }
    ui::StatusPill("##debug_state", state.c_str(), dot);
    ImGui::SameLine(0.0f, 14.0f);

    if (paused) {
        if (ui::PrimaryButton(ICON_FA_PLAY " Continue", true, nullptr, ui::ButtonSize::Small)) DebugCommand("continue");
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Continue (F5)");
    } else {
        if (ui::SecondaryButton(ICON_FA_PAUSE " Pause", true, nullptr, ui::ButtonSize::Small) && scripting_engine_)
            scripting_engine_->DebugPause();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Pause at the next line");
    }
    struct Step {
        const char* label;
        const char* command;
        const char* key;
    };
    static constexpr Step kSteps[] = {{ICON_FA_ROTATE_RIGHT " Step over", "over", "F10"},
                                      {ICON_FA_ARROW_DOWN " Step into", "into", "F11"},
                                      {ICON_FA_ARROW_UP " Step out", "out", "Shift+F11"}};
    for (const auto& s : kSteps) {
        ImGui::SameLine(0.0f, 6.0f);
        if (ui::GhostButton(s.label, paused, "Only while paused")) DebugCommand(s.command);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s (%s)", s.label + 4, s.key);
    }
    const float stop_w = ui::ButtonWidth(ICON_FA_STOP " Stop", ui::ButtonSize::Small);
    ui::SameLineRight(stop_w + 8.0f);
    if (ui::DangerButton(ICON_FA_STOP " Stop", true, nullptr, ui::ButtonSize::Small)) StopDebugging();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Stop debugging (Shift+F5)");
    if (paused && !debug_.error.empty()) {
        ImGui::SetCursorScreenPos(ImVec2(p.x + 8.0f, p.y + h));
        ImGui::TextColored(debug_.reason == "error" ? t.error : t.warning, "%s", debug_.error.c_str());
    }
    ImGui::SetCursorScreenPos(ImVec2(p.x, ImGui::GetCursorScreenPos().y + 4.0f));
}

// F9 (TOFIX133 P0 item 7: dispatched once, from HandleKeyboardShortcuts,
// through core/script_keys) and gutter clicks.
void ScriptEditorPanel::ToggleBreakpointAtCursor() {
    if (tabs_.empty() || active_tab_index_ < 0) return;
    auto& tab = tabs_[active_tab_index_];
    std::vector<scripting::DebugBreakpoint>* bps = nullptr;
    int line = 0;
    if (tab->cell_mode) {
        if (tab->selected_cell < 0 || tab->selected_cell >= tab->cell_manager.GetCellCount()) return;
        Cell& cell = tab->cell_manager.GetCell(tab->selected_cell);
        if (cell.type != CellType::Code) return;
        bps = &cell.breakpoints;
        line = cell.editor.Doc().Primary().head.line + 1;
    } else {
        bps = &tab->breakpoints;
        line = tab->editor.Doc().Primary().head.line + 1;
    }
    editor::ToggleBreakpoint(*bps, line);
    SyncDebugBreakpoints();  // a run being debugged picks the change up at once
}

void ScriptEditorPanel::Debug() {
    if (!IsActiveTabRunnable() || !scripting_engine_ || debug_run_.active) return;
    if (scripting_engine_->IsScriptRunning()) {
        spdlog::warn("Debug: another run holds the interpreter");
        return;
    }
    auto& tab = tabs_[active_tab_index_];
    if (tab->cell_mode) {
        // Debug cell: the selected code cell, in this notebook's variables.
        if (tab->selected_cell < 0 || tab->selected_cell >= tab->cell_manager.GetCellCount()) return;
        Cell& cell = tab->cell_manager.GetCell(tab->selected_cell);
        if (cell.type != CellType::Code) return;
        cell.SyncSourceFromEditor();
        debug_run_ = DebugRun{true, tab->document_id, cell.id};
        debug_seen_version_ = scripting_engine_->GetDebugSnapshot().version;
        tab->cell_manager.DebugCell(tab->selected_cell, DebugBreakpointsFor(*tab, &cell), debug_stop_on_error_);
        spdlog::info("Debugging cell {}", cell.id);
        return;
    }
    // The script, from the editor's text (saved or not), in the session.
    scripting::ScriptingEngine::RunCallbacks callbacks;
    callbacks.debug = true;
    callbacks.stop_on_error = debug_stop_on_error_;
    callbacks.script_filename = tab->filepath.empty() ? tab->filename : tab->filepath;
    callbacks.breakpoints = DebugBreakpointsFor(*tab, nullptr);
    running_script_name_ = tab->filename;
    running_script_started_ = std::chrono::steady_clock::now();
    if (script_output_sink_) script_output_sink_->AppendScriptOutput(running_script_name_, "", false);
    running_indicator_time_ = 0.0f;
    debug_seen_version_ = scripting_engine_->GetDebugSnapshot().version;
    script_running_ = scripting_engine_->ExecuteScriptAsync(WithoutSectionMarkers(tab->editor.GetText()), std::move(callbacks));
    if (script_running_) {
        debug_run_ = DebugRun{true, tab->document_id, {}};
        spdlog::info("Debugging {}", tab->filename);
    } else if (script_output_sink_) {
        script_output_sink_->ReportScriptRejected(running_script_name_, "Could not start the debug run.");
    }
}

// ---------------------------------------------------------------------------
// Board 11 side area.

float ScriptEditorPanel::DebugSidebarWidth(float available) const {
    if (!debug_run_.active || available < 900.0f) return 0.0f;
    return std::min(480.0f, std::floor(available * 0.36f));
}

void ScriptEditorPanel::SelectDebugFrame(int index) {
    if (index < 0 || index >= static_cast<int>(debug_.stack.size())) return;
    debug_frame_ = index;
    if (CodeEditor* code = DebugEditorFor(debug_.stack[index].file)) code->GoToLine(std::max(0, debug_.stack[index].line - 1));
}

// Watch: each expression in the selected frame, once per pause or frame.
void ScriptEditorPanel::EvaluateWatches() {
    if (!scripting_engine_ || debug_.state != "paused") return;
    if (debug_watch_version_ == debug_.version && debug_watch_frame_ == debug_frame_) return;
    debug_watch_version_ = debug_.version;
    debug_watch_frame_ = debug_frame_;
    for (const auto& expr : debug_watches_) {
        scripting::VariablesService::Request r;
        r.kind = scripting::VariablesService::Kind::Evaluate;
        r.expression = expr;
        r.frame = debug_frame_;
        VariablesView::Read(scripting_engine_.get(), std::move(r), this, [this, expr](const scripting::VariablesService::Result& res) {
            WatchResult w;
            const auto doc = nlohmann::json::parse(res.json.empty() ? "{}" : res.json, nullptr, false);
            if (res.busy || doc.is_discarded()) {
                w.text = "not paused";
                w.error = true;
            } else if (doc.contains("value")) {
                w.text = doc.value("value", "");
            } else {
                w.undefined = doc.value("undefined", false);
                w.text = w.undefined ? "not defined in this frame" : doc.value("error", "");
                w.error = true;
            }
            debug_watch_results_[expr] = std::move(w);
        });
    }
}

void ScriptEditorPanel::RenderDebugSidebar(float width, float height) {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool paused = debug_.state == "paused";
    if (paused) EvaluateWatches();
    ui::FontScope interface_font(ui::Font::Regular);  // drawn inside the editor's code font
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::Mix(t.bg_window, t.text, 0.03f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
    ImGui::BeginChild("##debug_sidebar", ImVec2(width, height), ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_None);  // scrolls when the editor is short
    auto section = [&](const char* title, int count) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        ui::FontScope bold(ui::Font::Bold);
        if (count >= 0) ImGui::Text("%s  ", title);
        else ImGui::TextUnformatted(title);
        if (count >= 0) {
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::TextColored(t.text_dim, "%d", count);
        }
    };
    const float row = ImGui::GetFrameHeight();
    ImFont* mono = gui::GetCodeFont();

    // Heights: Watch, Call stack and Breakpoints take their rows; Variables the rest.
    const int stack_rows = std::min(6, std::max(1, static_cast<int>(debug_.stack.size())));
    const Cell* bp_cell = nullptr;
    const EditorTab* bp_tab = nullptr;
    if (const int i = FindTabIndex(debug_run_.document_id); i >= 0) {
        bp_tab = tabs_[i].get();
        if (!debug_run_.cell_id.empty())
            for (int c = 0; c < bp_tab->cell_manager.GetCellCount(); ++c)
                if (bp_tab->cell_manager.GetCell(c).id == debug_run_.cell_id) bp_cell = &bp_tab->cell_manager.GetCell(c);
    }
    const std::vector<scripting::DebugBreakpoint> no_lines;
    const std::vector<scripting::DebugBreakpoint>& bp_lines = bp_cell ? bp_cell->breakpoints : (bp_tab ? bp_tab->breakpoints : no_lines);
    const float fixed = (row + 6.0f) * 4.0f + row * (static_cast<float>(debug_watches_.size()) + 1.0f) +
                        row * static_cast<float>(stack_rows) + row * (static_cast<float>(bp_lines.size()) + 1.0f) + 30.0f;
    const float vars_h = std::max(140.0f, height - fixed);

    // VARIABLES: the shared view on the selected frame.
    section("VARIABLES", -1);
    if (!debug_variables_) {
        debug_variables_ = std::make_unique<VariablesView>();
        debug_variables_->SetCompact(true);
        debug_variables_->on_open_table = [this](const VariablesView::OpenRequest& request,
                                                 const scripting::VariablesService::Result& result) {
            if (open_variable_callback_) open_variable_callback_(request, result);
        };
    }
    if (paused && debug_frame_ < static_cast<int>(debug_.stack.size())) {
        const char* labels[] = {"Locals", "Globals"};
        ImGui::SameLine(0.0f, 12.0f);
        ui::SegmentedControl("##frame_scope", labels, 2, &debug_variables_which_);
        const auto& frame = debug_.stack[debug_frame_];
        debug_variables_->SetEngine(scripting_engine_.get());
        debug_variables_->SetScope({"debug:" + std::to_string(debug_frame_) + (debug_variables_which_ ? ":globals" : ":locals"),
                                    frame.name, debug_variables_which_ ? "globals" : "locals"});
        debug_variables_->Render(vars_h);
    } else {
        ImGui::TextColored(t.text_dim, "%s", "Running... values show when the run pauses.");
        ImGui::Dummy(ImVec2(0.0f, vars_h - row));
    }

    // WATCH
    section("WATCH", static_cast<int>(debug_watches_.size()));
    int remove = -1;
    for (size_t i = 0; i < debug_watches_.size(); ++i) {
        const std::string& expr = debug_watches_[i];
        ImGui::PushID(static_cast<int>(i));
        if (mono) ImGui::PushFont(mono);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(expr.c_str());
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "=");
        ImGui::SameLine();
        auto it = debug_watch_results_.find(expr);
        if (!paused) ImGui::TextColored(t.text_faint, "%s", "(paused only)");
        else if (it == debug_watch_results_.end()) ImGui::TextColored(t.text_faint, "%s", "...");
        else ImGui::TextColored(it->second.undefined ? t.text_faint : (it->second.error ? t.error : t.info), "%s", it->second.text.c_str());
        if (mono) ImGui::PopFont();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) && it != debug_watch_results_.end())
            ImGui::SetTooltip("%s\n\nRight-click: remove", it->second.text.c_str());
        if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) remove = static_cast<int>(i);
        ImGui::PopID();
    }
    if (remove >= 0) {
        debug_watch_results_.erase(debug_watches_[static_cast<size_t>(remove)]);
        debug_watches_.erase(debug_watches_.begin() + remove);
    }
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::InputTextWithHint("##add_watch", "+ Add an expression (Enter)", debug_watch_input_, sizeof(debug_watch_input_),
                                 ImGuiInputTextFlags_EnterReturnsTrue)) {
        std::string expr = debug_watch_input_;
        expr.erase(0, expr.find_first_not_of(" \t"));
        expr.erase(expr.find_last_not_of(" \t") + 1);
        if (!expr.empty() && std::find(debug_watches_.begin(), debug_watches_.end(), expr) == debug_watches_.end()) {
            debug_watches_.push_back(expr);
            debug_watch_version_ = 0;  // evaluate now
        }
        debug_watch_input_[0] = '\0';
    }

    // CALL STACK: click a frame to go there; Variables and Watch follow it.
    section("CALL STACK", static_cast<int>(debug_.stack.size()));
    ImGui::PushStyleColor(ImGuiCol_Header, t.selection);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, t.hover);
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, t.selection);
    if (debug_.stack.empty()) ImGui::TextColored(t.text_faint, "%s", paused ? "" : "(paused only)");
    for (size_t i = 0; i < debug_.stack.size(); ++i) {
        const auto& f = debug_.stack[i];
        ImGui::PushID(static_cast<int>(i));
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float w = ImGui::GetContentRegionAvail().x;
        if (ImGui::Selectable("##frame", static_cast<int>(i) == debug_frame_, ImGuiSelectableFlags_None, ImVec2(w, row)))
            SelectDebugFrame(static_cast<int>(i));
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float y = p.y + (row - ImGui::GetFontSize()) * 0.5f;
        if (mono) dl->AddText(mono, ImGui::GetFontSize(), ImVec2(p.x + 6.0f, y), ui::ToU32(t.text_bright), f.name.c_str());
        const std::string where = std::filesystem::path(f.file).filename().string() + ":" + std::to_string(f.line);
        const float ww = ImGui::CalcTextSize(where.c_str()).x;
        dl->AddText(ImVec2(p.x + w - ww - 6.0f, y), ui::ToU32(t.text_dim), where.c_str());
        ImGui::PopID();
    }
    ImGui::PopStyleColor(3);

    // BREAKPOINTS: the debugged script's or cell's lines with their hits.
    section("BREAKPOINTS", static_cast<int>(bp_lines.size()));
    std::vector<scripting::DebugBreakpoint> sorted = bp_lines;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.line < b.line; });
    const std::string label = bp_cell ? std::string("this cell") : (bp_tab ? bp_tab->filename : std::string());
    for (const auto& bp : sorted) {
        const int line = bp.line;
        ImGui::PushID(line);
        bool enabled = bp.enabled;
        if (ImGui::Checkbox("##enabled", &enabled)) {
            if (auto* list = BreakpointsOf(debug_run_.document_id, debug_run_.cell_id))
                if (auto* b = editor::BreakpointAt(*list, line)) b->enabled = enabled;
            SyncDebugBreakpoints();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Stop here (off: kept, not stopping)");
        ImGui::SameLine();
        if (ui::LinkButton((label + ", line " + std::to_string(line)).c_str()))
            if (CodeEditor* code = DebugEditorFor(debug_.file)) code->GoToLine(line - 1);
        if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) OpenBreakpointSettings(debug_run_.document_id, debug_run_.cell_id, line);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Go to the line \xC2\xB7 right-click: condition, hit count");
        if (!bp.condition.empty()) {
            ImGui::SameLine();
            ImFont* code_font = gui::GetCodeFont();
            if (code_font) ImGui::PushFont(code_font);
            ImGui::TextColored(t.warning, "if %s", bp.condition.c_str());
            if (code_font) ImGui::PopFont();
        }
        if (bp.hit > 0) {
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "from hit %d", bp.hit);
        }
        auto hit = debug_.hits.find(line);
        if (hit != debug_.hits.end() && hit->second > 0) {
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "hit %d %s", hit->second, hit->second == 1 ? "time" : "times");
        }
        ImGui::PopID();
    }
    if (ImGui::Checkbox("Stop on uncaught errors", &debug_stop_on_error_)) {
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Takes effect at the next Debug");
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ---------------------------------------------------------------------------
// Board 12: a breakpoint's settings.

std::vector<scripting::DebugBreakpoint>* ScriptEditorPanel::BreakpointsOf(std::uint64_t document_id,
                                                                         const std::string& cell_id) {
    const int index = FindTabIndex(document_id);
    if (index < 0) return nullptr;
    EditorTab& tab = *tabs_[index];
    if (cell_id.empty()) return &tab.breakpoints;
    for (int i = 0; i < tab.cell_manager.GetCellCount(); ++i)
        if (tab.cell_manager.GetCell(i).id == cell_id) return &tab.cell_manager.GetCell(i).breakpoints;
    return nullptr;
}

void ScriptEditorPanel::OpenBreakpointSettings(std::uint64_t document_id, const std::string& cell_id, int line) {
    bp_edit_ = BreakpointEdit{};
    bp_edit_.open = true;
    bp_edit_.document_id = document_id;
    bp_edit_.cell_id = cell_id;
    bp_edit_.line = line;
    if (auto* list = BreakpointsOf(document_id, cell_id))
        if (const auto* bp = editor::BreakpointAt(*list, line)) {
            std::snprintf(bp_edit_.condition, sizeof(bp_edit_.condition), "%s", bp->condition.c_str());
            bp_edit_.hit = bp->hit;
            bp_edit_.enabled = bp->enabled;
        }
    bp_edit_.request_open = true;  // a gutter callback runs inside the code view's window
}

void ScriptEditorPanel::RenderBreakpointSettings() {
    if (!bp_edit_.open) return;
    if (bp_edit_.request_open) {
        ImGui::OpenPopup("##breakpoint_settings");
        bp_edit_.request_open = false;
    }
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::SetNextWindowSize(ImVec2(420.0f, 0.0f), ImGuiCond_Appearing);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 12.0f));
    if (!ImGui::BeginPopup("##breakpoint_settings")) {
        ImGui::PopStyleVar();
        bp_edit_.open = false;
        return;
    }
    auto* list = BreakpointsOf(bp_edit_.document_id, bp_edit_.cell_id);
    std::string where = "line " + std::to_string(bp_edit_.line);
    if (const int index = FindTabIndex(bp_edit_.document_id); index >= 0)
        where = (bp_edit_.cell_id.empty() ? tabs_[index]->filename : std::string("this cell")) + ", " + where;
    {
        ui::FontScope bold(ui::Font::Bold);
        ImGui::Text("Breakpoint \xC2\xB7 %s", where.c_str());
    }
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    ImGui::TextColored(t.text_dim, "%s", "Stop only when (a Python expression; empty: always)");
    ImGui::SetNextItemWidth(-1.0f);
    ImFont* code_font = gui::GetCodeFont();
    if (code_font) ImGui::PushFont(code_font);
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    const bool enter = ImGui::InputTextWithHint("##condition", "start == 48", bp_edit_.condition, sizeof(bp_edit_.condition),
                                                ImGuiInputTextFlags_EnterReturnsTrue);
    if (code_font) ImGui::PopFont();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    ImGui::TextColored(t.text_dim, "%s", "Stop from this hit on (0: every hit)");
    ImGui::SetNextItemWidth(120.0f);
    ImGui::InputInt("##hit", &bp_edit_.hit, 0, 0);  // no step buttons (default ImGui ones)
    bp_edit_.hit = std::max(0, bp_edit_.hit);
    ImGui::Checkbox("Enabled", &bp_edit_.enabled);
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    bool done = false;
    if (ui::PrimaryButton("Apply", list != nullptr, "This file or cell is closed") || (enter && list)) {
        scripting::DebugBreakpoint* bp = editor::BreakpointAt(*list, bp_edit_.line);
        if (!bp) {
            editor::ToggleBreakpoint(*list, bp_edit_.line);
            bp = editor::BreakpointAt(*list, bp_edit_.line);
        }
        bp->condition = bp_edit_.condition;
        bp->hit = bp_edit_.hit;
        bp->enabled = bp_edit_.enabled;
        done = true;
    }
    ImGui::SameLine();
    if (ui::SecondaryButton("Cancel")) done = true;
    if (list && editor::BreakpointAt(*list, bp_edit_.line)) {
        const float w = ui::ButtonWidth("Remove", ui::ButtonSize::Small);
        ui::SameLineRight(w);
        if (ui::DangerButton("Remove")) {
            editor::ToggleBreakpoint(*list, bp_edit_.line);
            done = true;
        }
    }
    if (done) {
        SyncDebugBreakpoints();
        bp_edit_.open = false;
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
    ImGui::PopStyleVar();
}

}  // namespace cyxwiz
