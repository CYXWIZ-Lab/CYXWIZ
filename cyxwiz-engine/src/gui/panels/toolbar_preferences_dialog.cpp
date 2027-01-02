// Toolbar preferences modal rendering.

#include "toolbar.h"
#include "../separate_windows.h"
#include "../appearance_settings.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include "../../core/compute_runtime_config.h"
#include "../../core/compute_runtime_paths.h"
#include "../../core/engine_config.h"
#include "../../core/appearance_options.h"
#include "../../core/project_manager.h"
#include "../../core/data_budget.h"
#include "../../core/async_task_manager.h"
#include "../compute_device_inventory.h"
#include "../../core/route_qualification_service.h"
#include "../../core/route_recommendation.h"
#include "../../core/training_manager.h"
#include "../../core/training_trace_collector.h"
#include "../../core/window_manager.h"
#include "../../core/rl_playback_presentation.h"
#include "../../core/rl/policy_stress_test.h"
#include "../../plugin/registries/plugin_preferences_registry.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <imgui_stdlib.h>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <cyxwiz/cyxwiz.h>
#include <imgui.h>
#include <spdlog/spdlog.h>

namespace cyxwiz {
namespace {

// The Preferences tabs a plugin section can name (IPreferencesProvider); any
// other title puts the section in General.
const std::vector<std::string> kPluginPreferenceTabs = {"General", "Editor", "Files", "Python", "Simulation"};

// The plugins' sections at the end of a tab (plugin API 1.4): the heading,
// its hint, then what the plugin draws.
void RenderPluginPreferences(const char* tab) {
    auto& registry = plugin::PluginPreferencesRegistry::Instance();
    for (const auto& entry : registry.SectionsFor(tab, kPluginPreferenceTabs, "General")) {
        ImGui::PushID(entry.key.c_str());
        ImGui::Spacing();
        ImGui::Spacing();
        ImGui::TextUnformatted(entry.section.title.c_str());
        if (!entry.section.hint.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("%s", entry.section.hint.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::Spacing();
        registry.Render(entry.key);
        ImGui::PopID();
    }
}

const char* ArrayFireBackendDisplayName(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "ArrayFire CPU";
        case DeviceType::CUDA: return "CUDA";
        case DeviceType::OPENCL: return "OpenCL";
        case DeviceType::ONEAPI: return "oneAPI";
        default: return "Unsupported";
    }
}

// The pages of Preferences, in the rail's groups; `keys` are what the
// search matches besides the name.
struct PreferencePage {
    const char* id;
    const char* icon;
    const char* group;
    const char* keys;
};
constexpr PreferencePage kPreferencePages[] = {
    {"General", ICON_FA_GEAR, "ENGINE", "start startup reopen last project recent closing ask exit logs debug windows data budget memory"},
    {"Appearance", ICON_FA_PALETTE, "ENGINE", "theme colours colors font text size code sidebar node icons scale "
                                              "interface icon color white colorful follow theme menu palette"},
    {"Shortcuts", ICON_FA_KEYBOARD, "ENGINE", "keyboard keys bindings hotkeys"},
    {"Storage", ICON_FA_HARD_DRIVE, "ENGINE", "cache caches disk space clear folders"},
    {"Servers", ICON_FA_SERVER, "ENGINE", "server address central gateway sign in account deployment node p2p port"},
    {"Data sources", ICON_FA_CLOUD_ARROW_DOWN, "ENGINE", "kaggle hugging face huggingface api token key credential test download dataset ask size limit gb"},
    {"Studio", ICON_FA_DIAGRAM_PROJECT, "STUDIO", "auto save minimap canvas zoom node detail icons previews percentages local debug before train animate animation wires values tags"},
    {"Script Editor", ICON_FA_PEN, "STUDIO", "editor tab size whitespace syntax colours minimap word wrap indent line endings trim newline utf-8 files"},
    {"Python", ICON_FA_CODE, "STUDIO", "interpreter venv virtual environment packages pip startup script numpy pycyxwiz console commands"},
    {"Nodes panel", ICON_FA_CUBES, "STUDIO", "nodes grid list recent"},
    {"Training", ICON_FA_GRADUATION_CAP, "TRAINING", "batchnorm frozen fine-tuning resume checkpoints data loader ppo sac td3 dqn save every minutes keep compare best last policy starts audio clips clip mode length dashboard charts auto scale smooth log loss follow epochs"},
    {"Search", ICON_FA_SLIDERS, "TRAINING", "hyperparameter search nas neural architecture trials grid random bayesian"},
    {"Studio Debugger", ICON_FA_BUG, "TRAINING", "debugger layer capture views"},
    {"Simulation", ICON_FA_WAVE_SQUARE, "TRAINING", "mujoco simulation viewport watch ppo policy stress test"},
    {"Devices", ICON_FA_MICROCHIP, "TRAINING", "gpu cpu cuda opencl oneapi device arrayfire backend packs execution policy"},
    {"Tools", ICON_FA_TOOLBOX, "TOOLS", "utilities calculator units hash json regex monitoring sample readings background tasks finished diagnostics frame rate overlay python commands log"},
};

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool PageMatches(const PreferencePage& page, const std::string& query) {
    if (query.empty()) return true;
    const std::string words = Lower(std::string(page.id) + " " + page.keys);
    // Every word typed is found (in any order)
    size_t start = 0;
    const std::string q = Lower(query);
    while (start < q.size()) {
        const size_t end = q.find(' ', start);
        const std::string word = q.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!word.empty() && words.find(word) == std::string::npos) return false;
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return true;
}

} // namespace

void ToolbarPanel::RenderPreferencesRail(float footer_height) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float width = (std::max)(180.0f, ImGui::CalcTextSize("Studio Debugger").x + ImGui::GetFontSize() * 4.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
    ImGui::BeginChild("##preferences_rail", ImVec2(width, -footer_height), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::InputTextWithHint("##preferences_search", ICON_FA_MAGNIFYING_GLASS " Search settings", &preferences_search_);
    const char* group = nullptr;
    bool any = false;
    for (const auto& page : kPreferencePages) {
        if (!PageMatches(page, preferences_search_)) continue;
        if (!group || std::strcmp(group, page.group) != 0) {
            group = page.group;
            ImGui::Spacing();
            ImGui::TextDisabled("%s", page.group);
        }
        any = true;
        const std::string label = std::string(page.icon) + "  " + page.id;
        if (ImGui::Selectable(label.c_str(), preferences_page_ == page.id)) preferences_page_ = page.id;
    }
    if (!any) ImGui::TextDisabled("No page matches.");
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void ToolbarPanel::RenderPreferencesDialog() {
    const ui::Tokens& t = ui::CurrentTokens();
    // ========== Preferences Dialog ==========
    if (show_preferences_dialog_) {

        ImGui::OpenPopup("Preferences");
        ImVec2 center = ImGui::GetMainViewport()->GetCenter();
        ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        // Fit the Engine window: a fixed 1000x760 overflowed smaller windows and
        // clipped the OK / Cancel footer.
        const ImVec2 viewport = ImGui::GetMainViewport()->WorkSize;
        const ImVec2 limit(viewport.x * 0.92f, viewport.y * 0.92f);
        ImGui::SetNextWindowSize(ImVec2((std::min)(1000.0f, limit.x), (std::min)(760.0f, limit.y)),
                                 ImGuiCond_Appearing);
        ImGui::SetNextWindowSizeConstraints(
            ImVec2((std::min)(560.0f, limit.x), (std::min)(360.0f, limit.y)), limit);

        if (ImGui::BeginPopupModal("Preferences", &show_preferences_dialog_)) {
            // Pages in a rail on the left, in four groups, with a search over
            // them (TOFIX129 B9-1). Every change applies and is saved at once,
            // so the footer has Close only (B9-2).
            if (!preferences_select_tab_.empty()) {
                preferences_page_ = preferences_select_tab_;
                preferences_select_tab_.clear();
            }
            if (preferences_open_appearance_) {
                preferences_page_ = "Appearance";
                preferences_open_appearance_ = false;
            }
            const float footer_height = ImGui::GetFrameHeight() * 2.0f + ImGui::GetStyle().ItemSpacing.y * 3.0f;
            RenderPreferencesRail(footer_height);
            ImGui::SameLine();
            ImGui::BeginChild("PreferencesBody", ImVec2(0.0f, -footer_height), ImGuiChildFlags_AlwaysUseWindowPadding);
            const std::string page = preferences_page_;
            if (page != "Studio" || ImGui::IsWindowAppearing()) pending_node_detail_.reset();
            ImGui::TextColored(t.text_bright, "%s", page.c_str());
            // Long texts wrap at the page's edge instead of clipping (B9-11)
            ImGui::PushTextWrapPos(0.0f);
            {

                // ========== General Tab ==========
                if (page == "General") {
                    ImGui::Spacing();

                    ImGui::Text("Starting");
                    ImGui::Separator();
                    ImGui::Spacing();
                    {
                        // Engine-wide, saved at once (TOFIX129 B9-3, B9-5)
                        auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                        static const char* const kStart[] = {"Show the start page", "Reopen the last project"};
                        int start = engine_config.StartWithLastProject() ? 1 : 0;
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("When the Engine starts");
                        if (ui::SegmentedControl("##general_start", kStart, 2, &start)) {
                            engine_config.SetStartWithLastProject(start == 1);
                            engine_config.Save();
                        }
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled("Reopen: the last project with its scripts and the graph that was open. If "
                                            "its folder is gone, the start page. A project named on the command line "
                                            "always wins.");
                        ImGui::PopTextWrapPos();
                        ImGui::Spacing();
                        int kept = engine_config.RecentProjectsKept();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Recent projects kept");
                        ImGui::SameLine();
                        if (ui::NumberField("##recent_projects", &kept, cyxwiz::core::EngineConfig::kMinRecentProjects,
                                            cyxwiz::core::EngineConfig::kMaxRecentProjects, 1, 60.0f,
                                            "File > Open Recent and the start page")) {
                            engine_config.SetRecentProjectsKept(kept);
                            engine_config.Save();
                            cyxwiz::ProjectManager::Instance().SetRecentProjectsLimit(
                                static_cast<size_t>(engine_config.RecentProjectsKept()));
                        }
                    }

                    ImGui::Spacing();
                    ImGui::Spacing();
                    ImGui::Text("Closing");
                    ImGui::Separator();
                    ImGui::Spacing();
                    {
                        // TOFIX129 B9-6: losing work always asks; Always asks every time
                        auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                        static const char* const kAsk[] = {"When something would be lost", "Always"};
                        int ask = engine_config.AskBeforeClosingAlways() ? 1 : 0;
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Ask before closing");
                        if (ui::SegmentedControl("##general_ask_close", kAsk, 2, &ask)) {
                            engine_config.SetAskBeforeClosingAlways(ask == 1);
                            engine_config.Save();
                        }
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled("Unsaved scripts or graph, a running script or data in memory always ask; "
                                            "Always asks every time.");
                        ImGui::PopTextWrapPos();
                    }

                    ImGui::Spacing();
                    ImGui::Spacing();
                    ImGui::Text("Logs");
                    ImGui::Separator();
                    ImGui::Spacing();
                    {
                        // Engine-wide, applied and saved at once.
                        auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                        bool record_debug = engine_config.RecordDebugLogs();
                        if (ImGui::Checkbox("Record Debug messages", &record_debug)) {
                            engine_config.SetRecordDebugLogs(record_debug);
                            engine_config.Save();
                            spdlog::set_level(record_debug ? spdlog::level::debug : spdlog::level::info);
                        }
                        ImGui::TextDisabled("Shown in the Console under Debug and written to the Engine log. "
                                            "Off: Info, warnings and errors only.");
                    }

                    ImGui::Spacing();
                    ImGui::Spacing();
                    ImGui::Text("Windows");
                    ImGui::Separator();
                    ImGui::Spacing();
                    {
                        // Engine-wide, applied and saved at once (TOFIX129 A8b).
                        auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                        bool every = engine_config.EveryWindowMayLeave();
                        if (ImGui::Checkbox("Any window can have a window of its own", &every)) {
                            engine_config.SetEveryWindowMayLeave(every);
                            engine_config.Save();
                            ::gui::SetEveryWindowMayLeave(every);
                        }
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled("On: drag any panel's tab out of the Engine, or right-click its tab: Move to "
                                            "its own window (View > Window does it for the focused window). Off: only "
                                            "the big windows can (Training Dashboard, Data Studio, Script Editor, Console, "
                                            "Table Viewer, plots). The sidebar, status bar and menus always stay.");
                        ImGui::PopTextWrapPos();
                    }

                    ImGui::Spacing();
                    ImGui::Spacing();
                    ImGui::Text("Data");
                    ImGui::Separator();
                    ImGui::Spacing();
                    {
                        // Engine-wide (it is about this PC), applied and saved
                        // at once (TOFIX154).
                        auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                        int budget_mb = static_cast<int>(engine_config.DataBudgetBytes() >> 20);
                        ImGui::AlignTextToFramePadding();
                        ImGui::Text("Data budget (MB):");
                        ImGui::SameLine();
                        if (ui::NumberField("##data_budget_mb", &budget_mb, 0,
                                            static_cast<int>(cyxwiz::MaxDataBudgetBytes() >> 20), 256, 90.0f,
                                            "MB of memory for data; 0 uses half of this PC's memory")) {
                            budget_mb = std::clamp(budget_mb, 0, 2000000);
                            engine_config.SetDataBudgetBytes(static_cast<uint64_t>(budget_mb) << 20);
                            engine_config.Save();
                            cyxwiz::SetDataBudgetBytes(engine_config.DataBudgetBytes());
                        }
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled(
                            "0 uses half of this PC's memory (%s). Now %s: tables over %s stay on disk, "
                            "and a step that needs more than the budget stops before loading.",
                            cyxwiz::FormatDataBytes(cyxwiz::DefaultDataBudgetBytes()).c_str(),
                            cyxwiz::FormatDataBytes(cyxwiz::DataBudgetBytes()).c_str(),
                            cyxwiz::FormatDataBytes(cyxwiz::DataResultThresholdBytes()).c_str());
                        // The device's share (TOFIX157 A1): kept apart from the data.
                        ImGui::TextDisabled(
                            "The compute device takes about %s of this PC's %s when it starts; data may use at most %s.",
                            cyxwiz::FormatDataBytes(cyxwiz::kDeviceStartupReserveBytes).c_str(),
                            cyxwiz::FormatDataBytes(cyxwiz::PhysicalMemoryBytes()).c_str(),
                            cyxwiz::FormatDataBytes(cyxwiz::MaxDataBudgetBytes()).c_str());
                        if (cyxwiz::RequestedDataBudgetBytes() > cyxwiz::DataBudgetBytes())
                            ImGui::TextColored(ui::CurrentTokens().warning,
                                               "%s is more than that: data gets %s.",
                                               cyxwiz::FormatDataBytes(cyxwiz::RequestedDataBudgetBytes()).c_str(),
                                               cyxwiz::FormatDataBytes(cyxwiz::DataBudgetBytes()).c_str());
                        ImGui::PopTextWrapPos();
                    }

                    RenderPluginPreferences("General");
                }

                // ========== Tools (TOFIX129 B9-1: moved from General) ==========
                if (page == "Tools") {
                    RenderToolsPreferences();
                }

                // ========== Studio (TOFIX129 B9-10) ==========
                if (page == "Studio") {
                    RenderStudioPreferences();
                }

                // ========== Script Editor (Editor + Files, TOFIX129 B9-7, B9-8) ==========
                if (page == "Script Editor") {
                    ImGui::Spacing();
                    // Engine-wide, saved at once; the editor's View menu edits the same values
                    auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                    cyxwiz::core::EditorConfig editor = engine_config.GetEditor();
                    bool changed = false;
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextDisabled("For every project. The Script Editor's View menu changes the same settings.");
                    ImGui::PopTextWrapPos();

                    ImGui::Spacing();
                    ImGui::Text("Text");
                    ImGui::Separator();
                    ImGui::Spacing();
                    static const char* const kTabSizes[] = {"2", "4", "8"};
                    int tab_index = editor.tab_size == 2 ? 0 : editor.tab_size == 8 ? 2 : 1;
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Tab size (spaces)");
                    ImGui::SameLine();
                    if (ui::SegmentedControl("##tab_size", kTabSizes, 3, &tab_index)) {
                        editor.tab_size = tab_index == 0 ? 2 : tab_index == 2 ? 8 : 4;
                        changed = true;
                    }
                    changed |= ImGui::Checkbox("Show whitespace", &editor.show_whitespace);
                    changed |= ImGui::Checkbox("Syntax colours", &editor.syntax_colours);
                    changed |= ImGui::Checkbox("Minimap", &editor.minimap);
                    changed |= ImGui::Checkbox("Word wrap", &editor.word_wrap);
                    changed |= ImGui::Checkbox("Auto indent", &editor.auto_indent);
                    ImGui::AlignTextToFramePadding();
                    const auto& sizes = cyxwiz::appearance::kCodeTextSizes;
                    ImGui::Text("Code text size: %d px",
                                sizes[cyxwiz::appearance::CodeScaleIndex(::gui::CodeTextScale())].pixels);
                    ImGui::SameLine();
                    if (ui::LinkButton("set under Appearance##editor_font")) preferences_open_appearance_ = true;
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextDisabled("Line numbers are always shown and the current line is highlighted. Code "
                                        "colours follow the Engine theme (View > Theme).");
                    ImGui::PopTextWrapPos();

                    ImGui::Spacing();
                    ImGui::Spacing();
                    ImGui::Text("Saving files");
                    ImGui::Separator();
                    ImGui::Spacing();
#ifdef _WIN32
                    static const char* const kEndings[] = {"As the system (CRLF here)", "LF", "CRLF"};
#else
                    static const char* const kEndings[] = {"As the system (LF here)", "LF", "CRLF"};
#endif
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Line endings of new files");
                    if (ui::SegmentedControl("##new_file_eol", kEndings, 3, &editor.new_file_line_endings)) changed = true;
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextDisabled("A file keeps the line endings it has; the Script Editor's status bar changes "
                                        "them for one file.");
                    ImGui::PopTextWrapPos();
                    changed |= ImGui::Checkbox("Trim trailing whitespace on save", &editor.trim_trailing_whitespace);
                    changed |= ImGui::Checkbox("Insert a final newline on save", &editor.final_newline);
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextDisabled("Files are written as UTF-8 (a file with a byte-order mark keeps it). Notebooks "
                                        "are saved as they are.");
                    ImGui::PopTextWrapPos();
                    if (changed) {
                        engine_config.SetEditor(editor);
                        engine_config.Save();
                        if (editor_settings_callback_) editor_settings_callback_(engine_config.GetEditor());
                    }

                    RenderPluginPreferences("Editor");
                    RenderPluginPreferences("Files");
                }

                // ========== Appearance Tab ==========
                if (page == "Appearance") {
                    ImGui::Spacing();
                    RenderAppearancePreferences();
                }

                // ========== Python/Scripting Tab ==========
                if (page == "Python") {
                    ImGui::Spacing();

                    python_settings_panel_.Render(python_diagnostics_callback_);

                    RenderPluginPreferences("Python");
                }

                // ========== Simulation Tab (graph runs) ==========
                if (page == "Simulation") {
                    ImGui::Spacing();
                    ImGui::TextDisabled("Defaults for graph runs (Run Sim). They apply to the next run.");
                    ImGui::Spacing();
                    // Engine-wide, applied and saved at once
                    auto& engine_config = cyxwiz::core::EngineConfig::Instance();
                    if (ImGui::BeginTable("##simulation_prefs", 2, ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("##label", ImGuiTableColumnFlags_WidthFixed, 200.0f);
                        ImGui::TableSetupColumn("##value", ImGuiTableColumnFlags_WidthStretch);
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Tick rate");
                        ImGui::TableNextColumn();
                        int rate_hz = engine_config.SimulationRateHz();
                        if (ui::NumberField("##simulation_rate", &rate_hz,
                                            cyxwiz::core::EngineConfig::kMinSimulationRateHz,
                                            cyxwiz::core::EngineConfig::kMaxSimulationRateHz, 10, 70.0f,
                                            "Ticks a second of a graph run")) {
                            engine_config.SetSimulationRateHz(rate_hz);
                            engine_config.Save();
                        }
                        ImGui::PushTextWrapPos(0.0f);  // under the field, wrapped: no clipping when narrow
                        ImGui::TextDisabled("ticks a second (1 to 1000; 60 by default)");
                        ImGui::PopTextWrapPos();
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Simulation Monitor");
                        ImGui::TableNextColumn();
                        bool open_monitor = engine_config.OpenSimulationMonitorOnRun();
                        if (ImGui::Checkbox("Open it when a run starts (on by default)", &open_monitor)) {
                            engine_config.SetOpenSimulationMonitorOnRun(open_monitor);
                            engine_config.Save();
                        }
                        ImGui::EndTable();
                    }
                    ImGui::Spacing();
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextDisabled("If you close the Monitor during a run it stays closed until the next Run. "
                                        "A Scope's window size and scale are set on the Scope node, in Properties.");
                    ImGui::PopTextWrapPos();

                    // Playing a trained RL policy (TOFIX195 S5): the Policy Playback panel starts from these
                    ImGui::Spacing();
                    ImGui::Spacing();
                    ImGui::TextUnformatted("Policy playback");
                    ImGui::TextDisabled("How the Policy Playback panel starts. Changing it in the panel does not change these.");
                    ImGui::Spacing();
                    if (ImGui::BeginTable("##policy_playback_prefs", 2, ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("##label", ImGuiTableColumnFlags_WidthFixed, 200.0f);
                        ImGui::TableSetupColumn("##value", ImGuiTableColumnFlags_WidthStretch);
                        const auto& kActions = cyxwiz::rl_playback::kActionChoices;
                        const auto& kSpeeds = cyxwiz::rl_playback::kSpeedChoices;
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Actions");
                        ImGui::TableNextColumn();
                        int actions = engine_config.PolicyPlaybackBestActions() ? 0 : 1;
                        if (ui::SegmentedControl("##pref_playback_actions", kActions, 2, &actions)) {
                            engine_config.SetPolicyPlaybackBestActions(actions == 0);
                            engine_config.Save();
                        }
                        // Under the choice, wrapped: it does not clip in a narrow dialog
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled("%s", cyxwiz::rl_playback::kActionChoicesHint);
                        ImGui::PopTextWrapPos();
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Speed");
                        ImGui::TableNextColumn();
                        int speed = engine_config.PolicyPlaybackSpeed();
                        if (ui::SegmentedControl("##pref_playback_speed", kSpeeds, 3, &speed)) {
                            engine_config.SetPolicyPlaybackSpeed(speed);
                            engine_config.Save();
                        }
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("After training");
                        ImGui::TableNextColumn();
                        bool play_after = engine_config.PlayPolicyAfterTraining();
                        if (ImGui::Checkbox("Play the policy when a run finishes (off by default)", &play_after)) {
                            engine_config.SetPlayPolicyAfterTraining(play_after);
                            engine_config.Save();
                        }
                        // The Stress test tab: its disturbance, levels and episodes
                        auto stress = engine_config.PolicyStressTestDefaults();
                        bool stress_changed = false;
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Stress test");
                        ImGui::TableNextColumn();
                        stress_changed |= ui::SegmentedControl("##pref_stress_kind", cyxwiz::rl::StressKindNames(),
                                                               cyxwiz::rl::kStressKindCount, &stress.kind);
                        stress_changed |= ui::NumberField("##pref_stress_levels", &stress.levels, 2, 21, 1, 60.0f,
                                                          "Difficulty 0 to 1 in this many levels");
                        ImGui::SameLine();
                        ImGui::TextDisabled("levels,");
                        ImGui::SameLine();
                        stress_changed |= ui::NumberField("##pref_stress_episodes", &stress.episodes, 1, 100, 1, 60.0f);
                        ImGui::SameLine();
                        ImGui::TextDisabled("episodes a level");
                        if (stress_changed) {
                            engine_config.SetPolicyStressTestDefaults(stress);
                            engine_config.Save();
                        }
                        // Watching a run while it trains (the RL Training Dashboard)
                        int watch_mode = engine_config.WatchTrainingMode();
                        int watch_every = engine_config.WatchTrainingEvery();
                        bool watch_changed = false;
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Watch training");
                        ImGui::TableNextColumn();
                        watch_changed |= ui::SegmentedControl("##pref_watch_training",
                                                              cyxwiz::rl_playback::kWatchChoices,
                                                              cyxwiz::rl_playback::kWatchChoiceCount, &watch_mode);
                        ImGui::TextDisabled("every");
                        ImGui::SameLine();
                        watch_changed |= ui::NumberField("##pref_watch_every", &watch_every, 1, 1000, 1, 60.0f,
                                                         "PPO updates, or reports of SAC, TD3 or DQN, between two "
                                                         "copies of the networks");
                        ImGui::SameLine();
                        ImGui::TextDisabled("updates");
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled("Or reports, for SAC, TD3 and DQN: the live preview takes the networks.");
                        ImGui::PopTextWrapPos();
                        if (watch_changed) {
                            engine_config.SetWatchTraining(watch_mode, watch_every);
                            engine_config.Save();
                        }
                        // A new SAC, TD3 or DQN node's replay buffer (TOFIX216 S4)
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted("Replay buffer size");
                        ImGui::TableNextColumn();
                        int replay = engine_config.ReplayBufferSize();
                        if (ui::NumberField("##pref_replay_buffer", &replay, 1,
                                            cyxwiz::core::EngineConfig::kMaxReplayBufferSize, 100000, 110.0f,
                                            "Steps a new SAC, TD3 or DQN node's replay buffer keeps")) {
                            engine_config.SetReplayBufferSize(replay);
                            engine_config.Save();
                        }
                        ImGui::SameLine();
                        ImGui::TextDisabled("steps");
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextDisabled("What a new SAC, TD3 or DQN node starts with (Tuned for sets the "
                                            "task's own).");
                        ImGui::PopTextWrapPos();
                        ImGui::EndTable();
                    }
                    RenderPluginPreferences("Simulation");
                }

                // ========== Keyboard Shortcuts Tab ==========
                if (page == "Shortcuts") {
                    RenderShortcutsPreferences();
                }

                // ========== Devices Tab ==========
                if (page == "Devices") {
                    ImGui::Spacing();

                    bool backend_manager_verify_requested = false;

                    // Supervised training, or a PPO run: both hold the run's device
                    const bool training_active =
                        cyxwiz::TrainingManager::Instance().IsTrainingActive() ||
                        cyxwiz::HasActiveExecutionDeviceContext();
                    const auto active_run_trace =
                        cyxwiz::TrainingTraceCollector::LatestDeviceTrace();
                    const bool has_run_bound_device =
                        active_run_trace.available &&
                        !active_run_trace.effective_backend.empty();

                    // Show training backend truth. ArrayFire backend state can
                    // be thread-local, so the GUI thread's current device is
                    // not authoritative after a training-thread selection.
                    ImGui::Text(
                        has_run_bound_device
                            ? (training_active
                                   ? "Current Training Backend:"
                                   : "Last Training Backend:")
                            : "Currently Active Backend:");
                    ImGui::SameLine();
                    if (has_run_bound_device) {
                        ImVec4 backend_color = t.text_dim;
                        if (active_run_trace.effective_backend == "arrayfire_cpu") {
                            backend_color = t.series[0];
                        } else if (active_run_trace.effective_backend == "arrayfire_cuda") {
                            backend_color = t.series[1];
                        } else if (active_run_trace.effective_backend == "arrayfire_opencl") {
                            backend_color = t.series[2];
                        } else if (active_run_trace.effective_backend == "arrayfire_oneapi") {
                            backend_color = t.series[3];
                        }
                        ImGui::TextColored(
                            backend_color,
                            "%s %s device %d%s%s",
                            ICON_FA_CIRCLE_CHECK,
                            active_run_trace.effective_backend.c_str(),
                            active_run_trace.effective_device_id,
                            active_run_trace.effective_device_name.empty()
                                ? ""
                                : " - ",
                            active_run_trace.effective_device_name.c_str());
                        ImGui::TextDisabled(
                            "Requested: %s device %d",
                            active_run_trace.requested_backend.empty()
                                ? "Not recorded"
                                : active_run_trace.requested_backend.c_str(),
                            active_run_trace.requested_device_id);
                        ImGui::TextDisabled(
                            "Execution preflight: %s%s%s",
                            active_run_trace.execution_validated
                                ? "Validated"
                                : "Not validated",
                            active_run_trace.preflight_stage.empty()
                                ? ""
                                : " - ",
                            active_run_trace.preflight_stage.c_str());
                        ImGui::TextDisabled(
                            "Requested verification: %s | evidence %s",
                            !active_run_trace
                                 .requested_qualification_evidence_available
                                ? "No evidence"
                                : (active_run_trace.requested_route_qualified
                                       ? "Passed"
                                       : "Failed"),
                            cyxwiz::RouteQualificationEvidenceLabel(
                                active_run_trace
                                    .requested_qualification_matrix_id));
                        ImGui::TextDisabled(
                            "Effective verification: %s | evidence %s",
                            !active_run_trace
                                 .effective_qualification_evidence_available
                                ? "No evidence"
                                : (active_run_trace.effective_route_qualified
                                       ? "Passed"
                                       : "Failed"),
                            cyxwiz::RouteQualificationEvidenceLabel(
                                active_run_trace
                                    .effective_qualification_matrix_id));
                        if (active_run_trace.selection_fallback_applied) {
                            ImGui::TextDisabled(
                                "Selection fallback: Applied to ArrayFire CPU");
                        }
                        ImGui::TextDisabled(
                            "Placement: %s (%llu entries)",
                            active_run_trace.placement_fingerprint.empty()
                                ? "Not recorded"
                                : active_run_trace.placement_fingerprint.c_str(),
                            static_cast<unsigned long long>(
                                active_run_trace.placement_entry_count));
                    } else {
                        try {
                        auto* current_device = cyxwiz::Device::GetCurrentDevice();
                        if (current_device) {
                            const char* backend_name = "Unknown";
                            ImVec4 backend_color = t.text_dim;
                            switch (current_device->GetType()) {
                                case cyxwiz::DeviceType::CPU:
                                    backend_name = "CPU";
                                    backend_color = t.series[0];
                                    break;
                                case cyxwiz::DeviceType::CUDA:
                                    backend_name = "CUDA (NVIDIA)";
                                    backend_color = t.series[1];
                                    break;
                                case cyxwiz::DeviceType::OPENCL:
                                    backend_name = "OpenCL";
                                    backend_color = t.series[2];
                                    break;
                                case cyxwiz::DeviceType::ONEAPI:
                                    backend_name = "oneAPI";
                                    backend_color = t.series[3];
                                    break;
                                case cyxwiz::DeviceType::METAL:
                                    backend_name = "Metal (unsupported)";
                                    backend_color = t.text_dim;
                                    break;
                                case cyxwiz::DeviceType::VULKAN:
                                    backend_name = "Vulkan (unsupported)";
                                    backend_color = t.text_dim;
                                    break;
                                default:
                                    break;
                            }
                            ImGui::TextColored(backend_color, "%s %s", ICON_FA_CIRCLE_CHECK, backend_name);
                        } else {
                            ImGui::TextColored(t.warning, "%s Not Set (using default)", ICON_FA_CIRCLE_EXCLAMATION);
                        }
                        } catch (...) {
                            ImGui::TextDisabled("Unable to query");
                        }
                    }

                    ImGui::Spacing();
                    ImGui::Separator();
                    ImGui::Spacing();

                    ImGui::Text("Execution Policy");
                    ImGui::Separator();
                    ImGui::Spacing();

                    if (has_run_bound_device &&
                        !active_run_trace.execution_policy.empty()) {
                        const bool run_is_strict =
                            cyxwiz::RecordedExecutionPolicyIsStrict(
                                active_run_trace.execution_policy);
                        ImGui::TextDisabled(
                            training_active ? "Current run" : "Last run");
                        ImGui::SameLine(130.0f);
                        ImGui::TextColored(
                            run_is_strict
                                ? t.success
                                : t.warning,
                            "%s",
                            cyxwiz::RecordedExecutionPolicyDisplayName(
                                active_run_trace.execution_policy));
                    }

                    const auto next_run_policy =
                        cyxwiz::GetSessionExecutionPolicy();
                    const auto selected_policy =
                        next_run_policy.value_or(
                            cyxwiz::ExecutionPolicy::Compatibility);
                    ImGui::TextDisabled("Next runs");
                    ImGui::SameLine(130.0f);
                    if (training_active) {
                        ImGui::BeginDisabled();
                    }
                    // One setting, three levels, in the order of the enum
                    static const char* const kPolicies[] = {"Compatibility", "Strict", "Strict + path"};
                    static const cyxwiz::ExecutionPolicy kPolicyOfIndex[] = {
                        cyxwiz::ExecutionPolicy::Compatibility, cyxwiz::ExecutionPolicy::Strict,
                        cyxwiz::ExecutionPolicy::StrictPath};
                    int policy_index = selected_policy == cyxwiz::ExecutionPolicy::StrictPath ? 2
                                       : selected_policy == cyxwiz::ExecutionPolicy::Strict ? 1 : 0;
                    const bool policy_clicked =
                        ui::SegmentedControl("##execution_policy", kPolicies, 3, &policy_index);
                    // One hover for the whole control: each level with what it
                    // does, in the words of ExecutionPolicyDescription
                    static const std::string kPolicyHover = [] {
                        std::string text;
                        for (int i = 0; i < 3; ++i)
                            text += std::string(i ? "\n\n" : "") + kPolicies[i] + ": " +
                                    cyxwiz::ExecutionPolicyDescription(kPolicyOfIndex[i]);
                        return text;
                    }();
                    ui::Tooltip(kPolicyHover.c_str());
                    if (training_active) {
                        ImGui::EndDisabled();
                    }
                    // Wrapped at the pane edge: the description never runs past it
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextDisabled("%s", cyxwiz::ExecutionPolicyDescription(selected_policy));
                    ImGui::PopTextWrapPos();
                    const auto persist_policy = [&](auto policy,
                                                    const char* description) {
                        std::string persistence_error;
                        if (!cyxwiz::UpdateDefaultExecutionPolicyAtomic(
                                cyxwiz::GetComputeRuntimeConfigPath(),
                                policy,
                                persistence_error)) {
                            device_selection_error_ =
                                "stage=commit reason=" + persistence_error;
                            spdlog::error(
                                "Compute execution policy was not saved: {}",
                                persistence_error);
                            return;
                        }
                        cyxwiz::SetSessionExecutionPolicy(policy);
                        device_selection_error_.clear();
                        spdlog::info("Saved {} as the machine default",
                                     description);
                    };
                    if (!training_active && policy_clicked) {
                        const cyxwiz::ExecutionPolicy chosen = kPolicyOfIndex[policy_index];
                        const std::string description =
                            std::string(cyxwiz::ExecutionPolicyWord(chosen)) + " execution policy";
                        persist_policy(chosen, description.c_str());
                    }

                    ImGui::Spacing();
                    ImGui::Separator();
                    ImGui::Spacing();

                    backend_manager_verify_requested =
                        RenderBackendManagerSection(training_active);

                    ImGui::Text("Compute devices");
                    ImGui::Separator();
                    ImGui::Spacing();
                    ImGui::TextDisabled(
                        "Choose a candidate ArrayFire route, then Use this device: it is checked, then used.");
                    if (training_active) {
                        ImGui::TextColored(
                            t.warning,
                            "%s The device is in use (a training run or a playing policy); device changes are disabled until it ends.",
                            ICON_FA_TRIANGLE_EXCLAMATION);
                    } else if (devices_initialized_ && device_selection_dirty_ && selected_device_index_ >= 0 &&
                               selected_device_index_ < static_cast<int>(cached_devices_.size())) {
                        const auto& candidate = cached_devices_[static_cast<size_t>(selected_device_index_)];
                        ImGui::AlignTextToFramePadding();
                        ImGui::Text("Candidate: %s / %s",
                                    ArrayFireBackendDisplayName(static_cast<cyxwiz::DeviceType>(candidate.type)),
                                    candidate.name.c_str());
                        ImGui::SameLine();
                        if (ui::PrimaryButton("Use this device", true, nullptr, ui::ButtonSize::Small)) {
                            CommitDeviceSelection();
                        }
                        ImGui::SameLine();
                        if (ui::LinkButton("Keep the current one##device")) {
                            device_selection_dirty_ = false;
                            selected_device_index_ = -1;
                            selected_backend_type_ = -1;
                            pending_oneapi_device_index_ = -1;
                        }
                    }
                    ImGui::Spacing();

                    if (!devices_initialized_ &&
                        !HasActiveExecutionDeviceContext()) {
                        pending_oneapi_device_index_ = -1;
                        device_selection_recommendation_indices_.clear();
                        device_inventory_notice_.clear();
                        device_evidence_.reset();
                        fastest_route_.reset();
                        try {
                            const auto devices = cyxwiz::DeviceInventoryForDisplay(!reuse_verified_inventory_);
                            auto snapshot = cyxwiz::GetRouteQualificationSnapshot();
                            const int candidate = device_selection_dirty_
                                ? RefreshedDeviceCandidate(cached_devices_, selected_device_index_, devices)
                                : -1;
                            cached_devices_.clear();
                            cached_devices_.reserve(devices.size());
                            for (const auto& dev : devices) {
                                CachedDevice cached;
                                cached.type = static_cast<int>(dev.type);
                                cached.device_id = dev.device_id;
                                cached.name = dev.name;
                                cached.memory_total = dev.memory_total;
                                cached.memory_available = dev.memory_available;
                                cached.kind = static_cast<int>(dev.kind);
                                cached.identity_confidence =
                                    static_cast<int>(
                                        dev.identity_confidence);
                                cached.provider = dev.provider;
                                cached.driver_version = dev.driver_version;
                                cached.physical_fingerprint =
                                    dev.physical_fingerprint;
                                cached.hardware_vendor_id =
                                    dev.hardware_vendor_id;
                                cached.hardware_vendor_id_known =
                                    dev.hardware_vendor_id_known;
                                cached.provider_known = dev.provider_known;
                                cached.driver_version_known =
                                    dev.driver_version_known;
                                cached.pci_location_known =
                                    dev.pci_location_known;
                                cached.pci_domain = dev.pci_domain;
                                cached.pci_bus = dev.pci_bus;
                                cached.pci_device = dev.pci_device;
                                cached.pci_function = dev.pci_function;
                                cached.physical_fingerprint_known =
                                    dev.physical_fingerprint_known;
                                cached.metadata_status =
                                    static_cast<int>(dev.metadata_status);
                                cached.device_selectable =
                                    dev.device_selectable;
                                cached.execution_validated =
                                    dev.execution_validated;
                                cached.name_is_fallback =
                                    dev.name_is_fallback;
                                cached.memory_total_known =
                                    dev.memory_total_known;
                                cached.memory_available_known =
                                    dev.memory_available_known;
                                const auto qualification =
                                    cyxwiz::EvaluateRouteQualification(dev, snapshot);
                                if (cached.name_is_fallback &&
                                    qualification.display_name_available) {
                                    cached.name = qualification.display_name;
                                    cached.name_from_qualification = true;
                                }
                                if (cached.kind == static_cast<int>(
                                        cyxwiz::DeviceKind::Unknown) &&
                                    qualification.device_kind_known) {
                                    cached.kind = static_cast<int>(
                                        qualification.device_kind);
                                }
                                cached.identity_source =
                                    qualification.identity_source;
                                cached.qualification_evidence_available =
                                    qualification.evidence_available;
                                cached.matrix_qualified =
                                    qualification.qualified;
                                const auto authorization =
                                    cyxwiz::EvaluateRouteTrainingAuthorization(
                                        dev, qualification);
                                cached.training_authorized =
                                    authorization.authorized;
                                cached.training_authorization_status =
                                    static_cast<int>(authorization.status);
                                cached.qualification_matrix_id =
                                    qualification.matrix_id;
                                cached.qualification_message =
                                    qualification.message;
                                cached.training_authorization_message =
                                    authorization.message;
                                cached.failure_category =
                                    cyxwiz::RouteFailureCategoryName(
                                        authorization.failure.category);
                                cached.failed_operation =
                                    authorization.failure.operation;
                                cached.observed_failure =
                                    authorization.failure.observed_fact;
                                cached.failure_interpretation =
                                    authorization.failure
                                        .bounded_interpretation;
                                cached.recommended_action =
                                    authorization.failure.recommended_action;
                                cached_devices_.push_back(std::move(cached));
                            }

                            // Filter retained timings against this same inventory and
                            // verification snapshot before choosing the minimum.
                            const auto recommended = cyxwiz::RecommendFastestVerifiedRoute(
                                snapshot, [&](cyxwiz::DeviceType type, int id) {
                                    return std::any_of(cached_devices_.begin(), cached_devices_.end(),
                                        [&](const CachedDevice& card) {
                                            return card.training_authorized &&
                                                   card.type == static_cast<int>(type) && card.device_id == id;
                                        });
                                });
                            if (recommended) fastest_route_ = std::make_shared<RoutePerformanceRecommendation>(*recommended);
                            if (snapshot) device_evidence_ = std::make_shared<RouteQualificationSnapshot>(std::move(*snapshot));
                            selected_device_index_ = candidate;
                            selected_backend_type_ = candidate >= 0 ? cached_devices_[candidate].type : -1;
                            if (device_selection_dirty_ && candidate < 0) {
                                device_selection_dirty_ = false;
                                device_inventory_notice_ =
                                    "Could not confirm the candidate's identity after refresh. Select a device again.";
                            }
                        } catch (...) {
                            cached_devices_.clear();
                            device_evidence_.reset();
                            fastest_route_.reset();
                            device_selection_dirty_ = false;
                            selected_device_index_ = selected_backend_type_ = -1;
                            device_inventory_notice_ = "Device discovery failed. Refresh devices to retry.";
                            spdlog::warn("Failed to enumerate devices");
                        }
                        reuse_verified_inventory_ = false;
                        devices_initialized_ = true;
                    }

                    if (!device_inventory_notice_.empty()) {
                        ImGui::PushTextWrapPos(0.0f);
                        ImGui::TextColored(t.caution, "%s", device_inventory_notice_.c_str());
                        ImGui::PopTextWrapPos();
                    }

                    // Device selection list
                    if (cached_devices_.empty()) {
                        ImGui::TextColored(t.error, "No compute devices found!");
                    } else {
                        auto* active_device = cyxwiz::Device::GetCurrentDevice();
                        const auto pending_selection =
                            cyxwiz::GetPendingExecutionDeviceSelection();
                        const auto saved_selection =
                            cyxwiz::GetSavedExecutionDeviceSelection();
                        auto matches_active_run =
                            [&](const CachedDevice& candidate) {
                                if (!has_run_bound_device ||
                                    active_run_trace.effective_device_id !=
                                        candidate.device_id) {
                                    return false;
                                }
                                switch (static_cast<cyxwiz::DeviceType>(
                                    candidate.type)) {
                                    case cyxwiz::DeviceType::CPU:
                                        return active_run_trace.effective_backend ==
                                            "arrayfire_cpu";
                                    case cyxwiz::DeviceType::CUDA:
                                        return active_run_trace.effective_backend ==
                                            "arrayfire_cuda";
                                    case cyxwiz::DeviceType::OPENCL:
                                        return active_run_trace.effective_backend ==
                                            "arrayfire_opencl";
                                    case cyxwiz::DeviceType::ONEAPI:
                                        return active_run_trace.effective_backend ==
                                            "arrayfire_oneapi";
                                    default:
                                        return false;
                                }
                            };
                        if (!device_selection_dirty_) {
                            selected_device_index_ = -1;
                        if (pending_selection.has_value()) {
                            for (size_t i = 0; i < cached_devices_.size(); ++i) {
                                const auto& candidate = cached_devices_[i];
                                if (pending_selection->type ==
                                        static_cast<cyxwiz::DeviceType>(candidate.type) &&
                                    pending_selection->device_id == candidate.device_id) {
                                    selected_device_index_ = static_cast<int>(i);
                                    break;
                                }
                            }
                        } else if (saved_selection.has_value()) {
                            for (size_t i = 0; i < cached_devices_.size(); ++i) {
                                const auto& candidate = cached_devices_[i];
                                if (saved_selection->type ==
                                        static_cast<cyxwiz::DeviceType>(candidate.type) &&
                                    saved_selection->device_id ==
                                        candidate.device_id) {
                                    selected_device_index_ = static_cast<int>(i);
                                    break;
                                }
                            }
                        } else if (has_run_bound_device) {
                            for (size_t i = 0; i < cached_devices_.size(); ++i) {
                                if (matches_active_run(cached_devices_[i])) {
                                    selected_device_index_ = static_cast<int>(i);
                                    break;
                                }
                            }
                        } else if (active_device) {
                            for (size_t i = 0; i < cached_devices_.size(); ++i) {
                                const auto& candidate = cached_devices_[i];
                                if (active_device->GetType() ==
                                        static_cast<cyxwiz::DeviceType>(candidate.type) &&
                                    active_device->GetDeviceId() == candidate.device_id) {
                                    selected_device_index_ = static_cast<int>(i);
                                    break;
                                }
                            }
                        }

                        if (selected_device_index_ < 0 && !cached_devices_.empty()) {
                            selected_device_index_ = 0;
                        }
                        if (selected_device_index_ >= 0 &&
                            selected_backend_type_ < 0) {
                            selected_backend_type_ =
                                cached_devices_[selected_device_index_].type;
                        }
                        }

                        const auto select_candidate = [&](size_t index) {
                            device_inventory_notice_.clear();
                            const auto& selected = cached_devices_[index];
                            selected_device_index_ = static_cast<int>(index);
                            selected_backend_type_ = selected.type;
                            device_selection_dirty_ = true;
                            spdlog::info(
                                "Selected ArrayFire candidate in Preferences: "
                                "backend={} device={} id={}",
                                ArrayFireBackendDisplayName(
                                    static_cast<cyxwiz::DeviceType>(selected.type)),
                                selected.name,
                                selected.device_id);
                        };

                        const auto request_device = [&](size_t index) {
                            const auto requested_type =
                                static_cast<cyxwiz::DeviceType>(
                                    cached_devices_[index].type);
                            if (requested_type == cyxwiz::DeviceType::ONEAPI &&
                                !cached_devices_[index].training_authorized) {
                                pending_oneapi_device_index_ =
                                    static_cast<int>(index);
                                show_oneapi_training_warning_ = true;
                                return;
                            }
                            select_candidate(index);
                        };

                        const auto& cards_task = route_qualification_task_;
                        ComputeDeviceCardsContext cards_context;
                        cards_context.training_active = training_active;
                        cards_context.verification_running =
                            cards_task &&
                            (cards_task->GetState() == cyxwiz::TaskState::Pending ||
                             cards_task->GetState() == cyxwiz::TaskState::Running);
                        cards_context.is_active = [&](size_t index) {
                            const auto& dev = cached_devices_[index];
                            const auto type =
                                static_cast<cyxwiz::DeviceType>(dev.type);
                            return has_run_bound_device
                                ? matches_active_run(dev)
                                : (active_device && active_device->GetType() == type &&
                                   active_device->GetDeviceId() == dev.device_id);
                        };
                        cards_context.is_pending = [&](size_t index) {
                            const auto& dev = cached_devices_[index];
                            return pending_selection.has_value() &&
                                pending_selection->type ==
                                    static_cast<cyxwiz::DeviceType>(dev.type) &&
                                pending_selection->device_id == dev.device_id;
                        };
                        cards_context.is_saved = [&](size_t index) {
                            const auto& dev = cached_devices_[index];
                            return saved_selection.has_value() &&
                                saved_selection->type ==
                                    static_cast<cyxwiz::DeviceType>(dev.type) &&
                                saved_selection->device_id == dev.device_id;
                        };
                        cards_context.request_device = [&](size_t index) {
                            try {
                                request_device(index);
                            } catch (const std::exception& e) {
                                spdlog::error(
                                    "Failed to queue backend/device: {}", e.what());
                            }
                        };
                        RenderComputeDeviceCards(cards_context);

                        if (show_oneapi_training_warning_) {
                            ImGui::OpenPopup("Compute Route Warning");
                            show_oneapi_training_warning_ = false;
                        }
                        const ImVec2 warning_center =
                            ImGui::GetMainViewport()->GetCenter();
                        ImGui::SetNextWindowPos(
                            warning_center,
                            ImGuiCond_Appearing,
                            ImVec2(0.5f, 0.5f));
                        ImGui::SetNextWindowSizeConstraints(
                            ImVec2(460.0f, 0.0f), ImVec2(620.0f, 500.0f));
                        if (ImGui::IsPopupOpen("Compute Route Warning")) {
                            ImGui::SetNextWindowFocus();
                        }
                        if (ImGui::BeginPopupModal(
                                "Compute Route Warning",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize)) {
                            ImGui::TextColored(
                                t.warning,
                                "%s This compute route is not authorized for normal training.",
                                ICON_FA_TRIANGLE_EXCLAMATION);
                            ImGui::Separator();
                            ImGui::Text("Compatibility result");
                            ImGui::BulletText(
                                "Evidence scope: Backend and device route");
                            ImGui::BulletText("Backend pack: Installed and loadable");
                            ImGui::BulletText("Device enumeration: Passed");
                            ImGui::BulletText(
                                "Bounded execution: Loaded from isolated probes");
                            if (pending_oneapi_device_index_ >= 0 &&
                                pending_oneapi_device_index_ <
                                    static_cast<int>(cached_devices_.size())) {
                                const auto& candidate = cached_devices_[
                                    pending_oneapi_device_index_];
                                ImGui::BulletText("Device: %s (backend ID %d)",
                                                  candidate.name.c_str(),
                                                  candidate.device_id);
                                ImGui::BulletText(
                                    "Metadata: %s",
                                    cyxwiz::DeviceMetadataStatusName(
                                        static_cast<
                                            cyxwiz::DeviceMetadataStatus>(
                                            candidate.metadata_status)));
                                ImGui::BulletText(
                                    "Qualification evidence: %s",
                                    candidate.qualification_evidence_available
                                        ? "Loaded"
                                        : "Not available");
                                ImGui::TextWrapped(
                                    "Evidence: %s",
                                    candidate.qualification_message.c_str());
                                ImGui::TextWrapped(
                                    "Authorization: %s",
                                    candidate.training_authorization_message.c_str());
                                if (!candidate.observed_failure.empty()) {
                                    ImGui::TextWrapped(
                                        "Observed: %s",
                                        candidate.observed_failure.c_str());
                                }
                                if (!candidate.recommended_action.empty()) {
                                    ImGui::TextWrapped(
                                        "Action: %s",
                                        candidate.recommended_action.c_str());
                                }
                            }
                            ImGui::Spacing();
                            ImGui::TextWrapped(
                                pending_oneapi_device_index_ >= 0 &&
                                        pending_oneapi_device_index_ <
                                            static_cast<int>(
                                                cached_devices_.size()) &&
                                        cached_devices_[pending_oneapi_device_index_]
                                            .matrix_qualified
                                    ? "This exact route passed its retained isolated "
                                      "verification, but an explicit current policy still "
                                      "blocks production selection. The previous "
                                      "selection remains unchanged."
                                    : "This exact route failed its retained isolated "
                                      "verification. The Strict policies reject it before model "
                                      "construction. The current selection remains "
                                      "unchanged.");
                            ImGui::Spacing();
                            if (ui::PrimaryButton("Select ArrayFire CPU")) {
                                for (size_t i = 0; i < cached_devices_.size(); ++i) {
                                    if (cached_devices_[i].type ==
                                        static_cast<int>(cyxwiz::DeviceType::CPU)) {
                                        try {
                                            select_candidate(i);
                                        } catch (const std::exception& e) {
                                            spdlog::error(
                                                "Failed to queue ArrayFire CPU: {}",
                                                e.what());
                                        }
                                        break;
                                    }
                                }
                                pending_oneapi_device_index_ = -1;
                                ImGui::CloseCurrentPopup();
                            }
                            ImGui::SameLine();
                            if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) {
                                pending_oneapi_device_index_ = -1;
                                ImGui::CloseCurrentPopup();
                            }
                            ImGui::EndPopup();
                        }
                    }

                    ImGui::Spacing();
                    ImGui::Spacing();

                    const auto qualification_task = route_qualification_task_;
                    const bool qualification_running =
                        qualification_task &&
                        (qualification_task->GetState() ==
                             cyxwiz::TaskState::Pending ||
                         qualification_task->GetState() ==
                             cyxwiz::TaskState::Running);

                    // Individual device and pack checks merge into existing
                    // evidence without a benchmark. Verify all replaces it.
                    const auto begin_verification =
                        [&](std::vector<cyxwiz::DeviceInfo> routes,
                            bool selected_only) {
                            if (routes.empty() || qualification_running ||
                                training_active) {
                                return;
                            }
                            std::string options_error;
                            auto installed_options =
                                cyxwiz::InstalledRouteQualificationOptions(
                                    std::filesystem::path(
                                        cyxwiz::core::WindowManager::GetExecutablePath())
                                        .parent_path(),
                                    options_error);
                            if (!installed_options) {
                                device_selection_error_ = options_error;
                                return;
                            }
                            cyxwiz::RouteQualificationOptions options =
                                std::move(*installed_options);
                            const bool verify_all = !selected_only;
                            options.benchmark_verified_routes = verify_all;
                            const bool with_recovery =
                                selected_only && routes.size() > 1;
                            const auto service =
                                route_qualification_service_;
                            const auto evidence_pending =
                                compute_path_evidence_pending_;
                            device_selection_error_.clear();
                            route_qualification_task_ =
                                std::make_shared<cyxwiz::LambdaTask>(
                                    verify_all
                                        ? "Verify all compute routes"
                                        : with_recovery
                                            ? "Verify compute route and CPU recovery"
                                            : "Verify compute route",
                                    [service, evidence_pending,
                                     routes = std::move(routes),
                                     options = std::move(options),
                                     verify_all](cyxwiz::LambdaTask& task) {
                                        const auto result = verify_all
                                            ? service->VerifyAll(
                                                  routes, options,
                                                  [&](const auto& progress) {
                                                      const float total =
                                                          static_cast<float>(
                                                              progress.route_count *
                                                              progress.operation_count);
                                                      const float completed =
                                                          static_cast<float>(
                                                              progress.route_index *
                                                                  progress.operation_count +
                                                              progress.operation_index);
                                                      task.ReportProgress(
                                                          total > 0.0f
                                                              ? completed / total
                                                              : 0.0f,
                                                          progress.backend + ":" +
                                                              std::to_string(
                                                                  progress.device_id) +
                                                              " " + progress.operation);
                                                  })
                                            : service->VerifyRoutes(
                                                  routes, options,
                                                  [&](const auto& progress) {
                                                      const float total =
                                                          static_cast<float>(
                                                              progress.route_count *
                                                              progress.operation_count);
                                                      task.ReportProgress(
                                                          total > 0.0f
                                                              ? static_cast<float>(
                                                                    progress.route_index *
                                                                        progress.operation_count +
                                                                    progress.operation_index) /
                                                                    total
                                                              : 0.0f,
                                                          progress.backend + ":" +
                                                              std::to_string(
                                                                  progress.device_id) +
                                                              " " + progress.operation);
                                                  });
                                        if (result.status ==
                                            cyxwiz::RouteQualificationRunStatus::
                                                Cancelled) {
                                            task.MarkCancelled();
                                            return;
                                        }
                                        if (!result.published) {
                                            throw std::runtime_error(
                                                result.message);
                                        }
                                        evidence_pending->store(true);
                                        task.MarkCompleted();
                                    });
                            cyxwiz::AsyncTaskManager::Instance().Submit(route_qualification_task_);
                        };

                    // A route's Verify checks only that route; a pack's
                    // "Verify this pack's routes" checks that backend. Both merge
                    // into the saved results. Only Verify All replaces them.
                    if (pending_route_verify_index_ >= 0 ||
                        (backend_manager_verify_requested &&
                         !backend_pack_verify_backend_.empty())) {
                        const int route_index = pending_route_verify_index_;
                        const std::string pack_backend = backend_pack_verify_backend_;
                        pending_route_verify_index_ = -1;
                        backend_pack_verify_backend_.clear();
                        auto inventory = cyxwiz::Device::GetAvailableDevices();
                        inventory.erase(
                            std::remove_if(
                                inventory.begin(), inventory.end(),
                                [&](const auto& route) {
                                    if (route_index >= 0 &&
                                        route_index <
                                            static_cast<int>(cached_devices_.size())) {
                                        const auto& wanted = cached_devices_[route_index];
                                        return !(static_cast<int>(route.type) ==
                                                     wanted.type &&
                                                 route.device_id == wanted.device_id);
                                    }
                                    const char* key =
                                        route.type == cyxwiz::DeviceType::CPU ? "cpu"
                                        : route.type == cyxwiz::DeviceType::CUDA ? "cuda"
                                        : route.type == cyxwiz::DeviceType::OPENCL ? "opencl"
                                        : route.type == cyxwiz::DeviceType::ONEAPI ? "oneapi"
                                        : "";
                                    return pack_backend != key;
                                }),
                            inventory.end());
                        begin_verification(std::move(inventory), true);
                    }

                    if (qualification_running) {
                        const auto progress =
                            route_qualification_service_->GetProgress();
                        const size_t total = progress.route_count *
                                             progress.operation_count;
                        const size_t completed = progress.route_index *
                                                     progress.operation_count +
                                                 progress.operation_index;
                        ui::ProgressLine(total == 0 ? 0.0f
                                                    : static_cast<float>(completed) / static_cast<float>(total),
                                         t.accent);
                        ImGui::TextWrapped("%s", VerificationProgressText(progress).c_str());
                        if (ui::SecondaryButton(ICON_FA_STOP " Cancel verification")) {
                            route_qualification_service_->Cancel();
                            cyxwiz::AsyncTaskManager::Instance().Cancel(
                                qualification_task->GetId());
                        }
                    } else {
                        if (training_active) ImGui::BeginDisabled();
                        if (ui::PrimaryButton(ICON_FA_SHIELD_HALVED " Verify all")) {
                            begin_verification(
                                cyxwiz::Device::GetAvailableDevices(), false);
                        }
                        ui::Tooltip("Verify every route on this machine; on a GPU this also checks its GPU "
                                    "provider. The results replace the saved ones");
                        if (training_active) ImGui::EndDisabled();
                        // Failures used to reach only the task log; show them here.
                        const bool task_failed =
                            qualification_task &&
                            qualification_task->GetState() == cyxwiz::TaskState::Failed;
                        if (task_failed || !device_selection_error_.empty()) {
                            ImGui::PushTextWrapPos(0.0f);
                            ImGui::TextColored(
                                t.caution,
                                "%s Verification did not complete: %s",
                                ICON_FA_TRIANGLE_EXCLAMATION,
                                task_failed
                                    ? qualification_task->GetErrorMessage().c_str()
                                    : device_selection_error_.c_str());
                            ImGui::TextDisabled(
                                "Saved results were not changed. Fix the cause and verify again.");
                            ImGui::PopTextWrapPos();
                        }
                    }

                    if (!qualification_running) {
                        if (device_evidence_) {
                            ImGui::Spacing();
                            ImGui::SeparatorText("Latest verification result");
                            if (const auto& fastest = fastest_route_) {
                                int fastest_index = -1;
                                for (size_t index = 0;
                                     index < cached_devices_.size(); ++index) {
                                    const auto& candidate =
                                        cached_devices_[index];
                                    if (candidate.type == static_cast<int>(
                                            fastest->type) &&
                                        candidate.device_id ==
                                            fastest->device_id) {
                                        fastest_index =
                                            static_cast<int>(index);
                                        break;
                                    }
                                }
                                const char* name =
                                    fastest_index >= 0
                                        ? cached_devices_[fastest_index]
                                              .name.c_str()
                                        : (fastest->display_name.empty()
                                               ? "Verified route"
                                               : fastest->display_name.c_str());
                                std::string fastest_label = name;
                                std::replace(fastest_label.begin(),
                                             fastest_label.end(), '_', ' ');
                                ImGui::TextColored(
                                    t.success,
                                    "%s Fastest verified route for the dense benchmark",
                                    ICON_FA_GAUGE_HIGH);
                                ImGui::BulletText(
                                    "%s / %s (backend ID %d)",
                                    ArrayFireBackendDisplayName(fastest->type),
                                    fastest_label.c_str(), fastest->device_id);
                                ImGui::BulletText(
                                    "Median: %.3f ms/iteration (%d samples, %d iterations each)",
                                    fastest->median_iteration_ms,
                                    fastest->sample_count,
                                    fastest->iterations_per_sample);
                                if (fastest->oneapi_left_out) ImGui::BulletText("%s", cyxwiz::kOneApiLeftOut);
                                ImGui::TextDisabled(
                                    "Fixed 512x512 dense forward/backward compute; actual model performance may differ.");
                                if (fastest_index >= 0) {
                                    if (training_active) ImGui::BeginDisabled();
                                    if (ui::SecondaryButton(ICON_FA_WAND_MAGIC_SPARKLES " Use fastest route")) {
                                        device_inventory_notice_.clear();
                                        selected_device_index_ = fastest_index;
                                        selected_backend_type_ =
                                            cached_devices_[fastest_index].type;
                                        device_selection_dirty_ = true;
                                    }
                                    if (training_active) ImGui::EndDisabled();
                                }
                            } else {
                                ImGui::TextDisabled(
                                    "No performance recommendation is available. Run Verify All to benchmark every verified route.");
                            }

                        }
                    }

                    ImGui::Spacing();

                    // Refresh button
                    if (ui::SecondaryButton(ICON_FA_ARROWS_ROTATE " Refresh devices")) {
                        reuse_verified_inventory_ = false;
                        devices_initialized_ = false;
                    }

                    ImGui::Spacing();
                    ImGui::Separator();
                    ImGui::Spacing();

                }

                if (page == "Studio Debugger") {
                    RenderStudioDebuggerPreferences();
                }

                if (page == "Training") {
                    RenderTrainingPreferences();
                }

                if (page == "Nodes panel") {
                    RenderNodesPanelPreferences();
                }

                if (page == "Search") {
                    RenderSearchPreferences();
                }

                if (page == "Storage") {
                    RenderStorageTab();
                } else {
                    storage_stale_ = true;  // measured again when it opens
                }

                if (page == "Servers") {
                    RenderServersTab();
                } else {
                    servers_loaded_ = false;  // read from the config again when it opens
                }

                if (page == "Data sources") {
                    RenderDataSourcesTab();
                } else {
                    LeaveDataSources();
                }

                RenderRestoreDefaults(page);
            }
            ImGui::PopTextWrapPos();
            ImGui::EndChild();

            // Every change is already saved: Close only
            ImGui::Spacing();
            const char* close_label = "Close";
            const float close_width = ui::ButtonWidth(close_label, ui::ButtonSize::Regular);
            ImGui::PushTextWrapPos(ImGui::GetContentRegionAvail().x - close_width - ImGui::GetStyle().ItemSpacing.x * 2.0f);
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("Changes apply at once and are saved. The device choice, the Python interpreter and a "
                                "token have their own buttons.");
            ImGui::PopTextWrapPos();
            ImGui::SameLine(ImGui::GetContentRegionMax().x - close_width);
            if (ui::SecondaryButton(close_label, true, nullptr, ui::ButtonSize::Regular)) {
                show_preferences_dialog_ = false;
                ImGui::CloseCurrentPopup();
            }

            if (show_device_selection_error_) {
                ImGui::OpenPopup("Device Selection Failed");
                show_device_selection_error_ = false;
            }
            ImGui::SetNextWindowPos(
                ImGui::GetMainViewport()->GetCenter(),
                ImGuiCond_Appearing,
                ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSizeConstraints(
                ImVec2(440.0f, 0.0f), ImVec2(640.0f, 420.0f));
            if (ImGui::BeginPopupModal(
                    "Device Selection Failed",
                    nullptr,
                    ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::TextColored(
                    t.error,
                    "%s Selection was not changed",
                    ICON_FA_TRIANGLE_EXCLAMATION);
                ImGui::Separator();
                ImGui::TextWrapped("%s", device_selection_error_.c_str());
                if (!device_selection_recommendation_indices_.empty()) {
                    ImGui::Spacing();
                    ImGui::Text("Matrix-passed alternatives");
                    bool alternative_selected = false;
                    for (const int index :
                         device_selection_recommendation_indices_) {
                        if (index < 0 || index >=
                            static_cast<int>(cached_devices_.size())) {
                            continue;
                        }
                        const auto& alternative = cached_devices_[index];
                        const std::string label =
                            std::string("Select ") +
                            ArrayFireBackendDisplayName(
                                static_cast<cyxwiz::DeviceType>(
                                    alternative.type)) +
                            " / " + alternative.name + "##recommendation" +
                            std::to_string(index);
                        if (ui::SecondaryButton(label.c_str(), true, nullptr, ui::ButtonSize::Regular)) {
                            selected_device_index_ = index;
                            selected_backend_type_ = alternative.type;
                            device_selection_dirty_ = true;
                            alternative_selected = true;
                            ImGui::CloseCurrentPopup();
                            break;
                        }
                    }
                    if (alternative_selected) {
                        device_selection_recommendation_indices_.clear();
                    }
                    ImGui::TextDisabled(
                        "The alternative remains a candidate until Use this device.");
                }
                ImGui::Spacing();
                if (ui::SecondaryButton("Close", true, nullptr, ui::ButtonSize::Regular)) {
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }

            ImGui::EndPopup();
        }
        if (!show_preferences_dialog_) {
            LeaveDataSources();
            device_selection_dirty_ = false;
            devices_initialized_ = false;
            selected_device_index_ = -1;
            selected_backend_type_ = -1;
            pending_oneapi_device_index_ = -1;
            device_selection_recommendation_indices_.clear();
        }
    }
}


// Use this device: checks and switches to the candidate compute device.
// False when it failed: the reason and the passing alternatives show.
bool ToolbarPanel::CommitDeviceSelection() {
    bool selection_committed = true;
    if (device_selection_dirty_) {
        if (selected_device_index_ < 0 ||
            selected_device_index_ >=
                static_cast<int>(cached_devices_.size())) {
            selection_committed = false;
            device_selection_error_ =
                "stage=inventory reason=Selected candidate is unavailable";
        } else {
            const auto& selected =
                cached_devices_[selected_device_index_];
            const auto type = static_cast<cyxwiz::DeviceType>(
                selected.type);
            if (compute_device_changed_callback_) {
                selection_committed =
                    compute_device_changed_callback_(
                        type,
                        selected.device_id,
                        selected.physical_fingerprint_known
                            ? selected.physical_fingerprint
                            : std::string{},
                        device_selection_error_);
            } else {
                const auto result =
                    cyxwiz::CommitExecutionDeviceSelection(
                        {type,
                         selected.device_id,
                         selected.physical_fingerprint_known
                             ? selected.physical_fingerprint
                             : std::string{}});
                selection_committed = result.committed;
                if (!selection_committed) {
                    device_selection_error_ =
                        "stage=" +
                        std::string(
                            cyxwiz::DeviceSelectionTransactionStageName(
                                result.stage)) +
                        " reason=" + result.message;
                }
            }
        }
    }
    if (selection_committed) {
        device_selection_dirty_ = false;
        device_selection_recommendation_indices_.clear();
        reuse_verified_inventory_ = true;  // commit revalidated the live device list
        devices_initialized_ = false;  // the list shows the device in use
        spdlog::info("Compute device switched");
    } else {
        device_selection_recommendation_indices_.clear();
        if (selected_device_index_ >= 0 &&
            selected_device_index_ <
                static_cast<int>(cached_devices_.size())) {
            std::vector<cyxwiz::DeviceInfo> inventory;
            inventory.reserve(cached_devices_.size());
            for (const auto& cached : cached_devices_) {
                cyxwiz::DeviceInfo info;
                info.type = static_cast<cyxwiz::DeviceType>(
                    cached.type);
                info.device_id = cached.device_id;
                info.name = cached.name;
                info.kind = static_cast<cyxwiz::DeviceKind>(
                    cached.kind);
                info.identity_confidence = static_cast<
                    cyxwiz::DeviceIdentityConfidence>(
                    cached.identity_confidence);
                info.provider = cached.provider;
                info.driver_version = cached.driver_version;
                info.physical_fingerprint =
                    cached.physical_fingerprint;
                info.hardware_vendor_id =
                    cached.hardware_vendor_id;
                info.provider_known = cached.provider_known;
                info.driver_version_known =
                    cached.driver_version_known;
                info.physical_fingerprint_known =
                    cached.physical_fingerprint_known;
                info.hardware_vendor_id_known =
                    cached.hardware_vendor_id_known;
                inventory.push_back(std::move(info));
            }
            const auto recommendations =
                cyxwiz::RecommendExecutionRoutes(
                    inventory[static_cast<size_t>(
                        selected_device_index_)],
                    inventory,
                    cyxwiz::GetRouteQualificationSnapshot());
            for (const auto& recommendation :
                 recommendations.recommendations) {
                for (size_t index = 0;
                     index < cached_devices_.size(); ++index) {
                    if (cached_devices_[index].type ==
                            static_cast<int>(
                                recommendation.route.type) &&
                        cached_devices_[index].device_id ==
                            recommendation.route.device_id) {
                        device_selection_recommendation_indices_
                            .push_back(static_cast<int>(index));
                        break;
                    }
                }
            }
        }
        show_device_selection_error_ = true;
    }
    return selection_committed;
}

} // namespace cyxwiz
