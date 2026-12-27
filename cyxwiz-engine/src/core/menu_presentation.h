// Menu bar presentation model (TOFIX129 step 1.2).
//
// One table of actions drives the main menu bar, the Command Palette, the
// global shortcut handler and Preferences > Shortcuts, so a shortcut printed
// in a menu is always the one that is handled and documented. Pure data in,
// data out: no ImGui, no globals, no backend calls. The GUI layer maps action
// ids to handlers and draws the model.
#pragma once

#include <string>
#include <vector>

namespace cyxwiz::menu {

// Display copy is independent of the keys stored in panel memory.
std::string PanelLabel(const std::string& key);
std::string PanelPurpose(const std::string& key);

enum class StudioLayout : unsigned char { Automatic, Tabbed, Split };
bool SplitStudio(StudioLayout layout, float dock_width);

struct NavigationFit {
    size_t visible_menus = 0;
    bool compact_chips = false;
    bool search_label = false;
};
// Widths include the space after each item. Reserve the compact actions
// and overflow before admitting individual menus.
NavigationFit FitNavigation(float available, const std::vector<float>& menus, float overflow,
                            float full_actions, float compact_actions, float search_extra);

// Which dock window has keyboard focus. Shortcuts are window-wise: the same
// chord can do the matching action in another window (F5 runs a script in
// the Script Editor and starts training elsewhere).
enum class Context { Any, StudioCanvas, ScriptEditor, ScriptDebugging, ScriptNotebook, Variables, TableViewer, DataStudio };

const char* ContextName(Context context);

// WaitingForGpu: the run waits for another run's GPU; it can be stopped, not paused.
enum class TrainingState { Idle, Running, Paused, WaitingForGpu };

// A panel the sidebar knows about, in sidebar order.
struct PanelEntry {
    std::string name;      // window title as registered with the sidebar
    std::string group;     // Workspace, Data, Training, Network, Extensions
    bool visible = false;
    std::string shortcut;  // printed beside the entry when set
};

// A dynamic entry: a theme preset, an icon pack, a tutorial, a recent
// project, a plugin panel.
struct NamedEntry {
    std::string id;
    std::string label;
    bool checked = false;
    std::string group;  // plugin panels: category
};

// A menu command a plugin adds (ICommandProvider, plugin API 1.4).
struct PluginCommandEntry {
    std::string key;    // "<plugin id>:<command id>", the argument of "plugin.command"
    std::string menu;   // the top menu by title; an unknown title goes to Apps
    std::string group;  // a separator between groups
    std::string label;
    std::string hint;
    bool enabled = true;
    std::string disabled_reason;
    bool checkable = false;
    bool checked = false;
    std::string plugin_name;            // the Simulation menu heads a plugin's commands with it
    bool replaced_by_graph_run = false;  // hidden while the open graph is a simulation graph
};

// A command of the open graph's simulation run (core/simulation_commands.h).
struct SimulationCommandEntry {
    std::string action_id;  // "simulation.run"
    std::string label;
    std::string hint;
    bool enabled = false;
    std::string disabled_reason;
};

// A loaded plugin, for the Apps menu (TOFIX125 step 2.10).
struct LoadedPluginEntry {
    std::string id;
    std::string name;
    std::string detail;  // what it adds: "2 nodes", "2 windows, 5 nodes"
    bool has_nodes = false;  // opens its nodes; otherwise the Plugin Manager
};

struct MenuInputs {
    Context focus = Context::Any;
    bool has_project = false;
    int selected_nodes = 0;
    TrainingState training = TrainingState::Idle;
    // The run in progress keeps resume checkpoints (Stop and keep a checkpoint)
    bool run_keeps_checkpoints = false;
    // The run in `training` is the canvas's RL run (PPO, SAC, TD3 or DQN), not
    // the TrainingManager's: its Stop saves a resume checkpoint by itself, and
    // its checkpoints are a setting of its learner node
    bool rl_run = false;
    // That RL run has ended and compares its best policy with its last one:
    // nothing is left to pause, and Stop skips the comparison
    bool rl_comparing = false;
    // Why nothing else may start a training while the canvas's RL run is
    // active, in that run's own words ("A SAC run is training. Stop it
    // first."); empty when none is
    std::string rl_busy;
    bool signed_in = false;
    // The signed-in account (auth::UserInfo): name, user name, email, plan.
    std::string user_name;
    std::string user_username;
    std::string user_email;
    std::string user_role;  // "user", "pro", "admin"
    bool fullscreen = false;
    bool sidebar_visible = true;
    bool sidebar_left = false;
    bool sidebar_auto_hide = false;
    // KNOWN_ISSUES.md ships beside the Engine (found by the toolbar).
    bool known_issues_found = false;
    bool script_open = false;
    bool script_running = false;
    bool onnx_export_available = false;
    bool auto_save = false;
    bool studio_minimap = false;
    bool script_minimap = false;
    bool idle_log = false;
    bool verbose_python = false;
    bool frame_overlay = false;
    // The window that had the focus, for View > Window (TOFIX129 A8): its
    // name as given to ImGui::Begin, whether it may leave the main window
    // and whether it is in a window of its own now.
    std::string focused_window;
    bool focused_window_may_leave = false;
    bool focused_window_outside = false;
    std::vector<PanelEntry> panels;
    std::vector<NamedEntry> recent_projects;  // id = path, label = project name
    std::vector<NamedEntry> themes;
    std::vector<NamedEntry> icon_packs;
    std::vector<NamedEntry> tutorials;      // checked = completed
    std::vector<NamedEntry> plugin_panels;  // checked = visible, group = category
    std::vector<PluginCommandEntry> plugin_commands;
    // The open graph has simulation nodes: the Simulation menu runs it
    // (TOFIX195 S2.4).
    bool simulation_graph = false;
    std::string simulation_graph_name;
    std::vector<SimulationCommandEntry> simulation_commands;
    bool simulation_monitor_visible = false;
    std::vector<LoadedPluginEntry> loaded_plugins;
    // Python node bundles (TOFIX125 P4 step 4.5): detail "2 nodes · not approved".
    std::vector<LoadedPluginEntry> python_bundles;
};

struct MenuItem {
    enum class Kind { Action, Separator, Header, Submenu };
    Kind kind = Kind::Action;
    std::string id;         // action id, for example "file.new_project"
    std::string label;      // as shown, with "..." when it opens a dialog
    std::string shortcut;   // printed chord, empty when none
    std::string hint;       // one sentence for the status bar
    std::string argument;   // parametrised actions: preset, path, panel name
    std::string detail;     // a dim note after the label ("2 nodes"), not a chord
    bool enabled = true;
    std::string disabled_reason;
    bool checkable = false;
    bool checked = false;
    bool planned = false;   // kept visible, not available yet
    std::vector<MenuItem> children;  // Submenu only
};

struct Menu {
    std::string id;
    std::string label;
    std::vector<MenuItem> items;
};

// The account at the top-right corner of the menu bar (TOFIX129 A3b).
struct AccountChip {
    std::string initials;    // "SU": the first letters of the name's first two words
    std::string short_name;  // shown on the bar: the first name when the whole is long
    std::string full_name;   // the name, else the user name, else the email
    std::string email;
    std::string plan;        // "Pro", "Admin"; empty for the free plan
};
AccountChip AccountChipFor(const std::string& name, const std::string& username, const std::string& email,
                           const std::string& role);

struct MenuModel {
    std::vector<Menu> menus;  // File to Help, in drawn order
    Menu account;             // the account menu at the right of the bar
    AccountChip account_chip; // signed in only
    Menu project;             // the open project's menu, left of the account
};

MenuModel BuildMenuModel(const MenuInputs& inputs);

// One row of Preferences > Shortcuts, and the source of every printed chord.
struct ShortcutEntry {
    Context context = Context::Any;
    std::string action_id;
    std::string action_label;
    std::string chord;
    std::string menu_path;      // where the action also appears, may be empty
    bool window_handled = false; // the focused window handles the key itself;
                                 // listed here, not dispatched by the global handler
    bool planned = false;
};

const std::vector<ShortcutEntry>& ShortcutTable();

// The chord printed beside an action for the given focus: the entry for that
// context, else the Any entry, else empty.
std::string ShortcutFor(const std::string& action_id, Context focus);

// A flattened view for the Command Palette: every action with its menu path.
struct PaletteEntry {
    std::string id;
    std::string label;
    std::string menu_path;  // "File > Export Model"
    std::string shortcut;
    std::string hint;
    std::string argument;
    bool enabled = true;
    std::string disabled_reason;
    bool planned = false;
};

std::vector<PaletteEntry> BuildPaletteEntries(const MenuModel& model);

}  // namespace cyxwiz::menu
