// Menu bar presentation model (TOFIX129 step 1.2): the rules the owner set
// for every menu, checked on the model that drives the menus, the Command
// Palette, the shortcut handler and Preferences > Shortcuts.
#include "../src/core/menu_presentation.h"
#include "../src/core/node_label_layout.h"
#include "../src/gui/studio_geometry.h"

#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace cyxwiz::menu;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

MenuInputs SampleInputs() {
    MenuInputs in;
    in.has_project = true;
    in.signed_in = true;
    in.user_name = "Owner";
    in.user_email = "owner@example.com";
    in.script_open = true;
    in.panels = {{"CyxWiz Studio", "Workspace", true, ""}, {"Properties", "Workspace", true, ""},
                 {"Patterns", "Workspace", false, ""}, {"Table Viewer", "Data", false, ""},
                 {"Training", "Training", false, ""}, {"Jobs", "Network", false, ""},
                 {"Plugin Manager", "Extensions", false, ""}};
    in.recent_projects = {{"D:/projects/berean/berean.cyxwiz", "berean", false, ""},
                          {"D:/projects/mnist/mnist.cyxwiz", "mnist", false, ""}};
    in.themes = {{"CyxWizDark", "CyxWiz Dark", true, "CyxWiz"}, {"CyxWizLight", "CyxWiz Light", false, "CyxWiz"},
                 {"Dracula", "Dracula", false, "Vibrant"}};
    in.icon_packs = {{"0", "FontAwesome (Default)", true, ""}, {"1", "Tabler Icons", false, ""}};
    in.tutorials = {{"getting_started", "Getting Started", true, ""}, {"first_model", "Your First Model", false, ""}};
    in.plugin_panels = {{"mujoco_viewport", "MuJoCo Viewport", false, "Simulation"}};
    // Commands a simulation plugin adds (plugin API 1.4), and one for a menu
    // the Engine does not have
    in.plugin_commands = {
        {"sim.plugin:run", "Simulation", "run", "Run Simulation", "Runs the loaded model.", false,
         "Load a model first.", false, false, "Simulation (MuJoCo)", true},
        {"sim.plugin:stop", "Simulation", "run", "Stop", "Stops the run.", false, "Nothing is running.", false, false,
         "Simulation (MuJoCo)", true},
        {"sim.plugin:load", "Simulation", "model", "Load MJCF Model...", "Opens a model file.", true, "", false, false,
         "Simulation (MuJoCo)", false},
        {"other.plugin:sync", "Robots", "", "Sync Robots", "Syncs the robots.", true, "", false, false, "", false}};
    in.loaded_plugins = {{"com.cyxwiz.examples.activation-nodes", "Example Activation Nodes", "2 nodes", true},
                         {"com.cyxwiz.simulation.mujoco", "Simulation (MuJoCo)", "2 windows, 5 nodes", true},
                         {"com.example.viewer", "Viewer", "1 window", false}};
    return in;
}

void Walk(const std::vector<MenuItem>& items, int depth, const std::string& path,
          const std::function<void(const MenuItem&, int, const std::string&)>& fn) {
    for (const auto& item : items) {
        fn(item, depth, path);
        if (item.kind == MenuItem::Kind::Submenu) Walk(item.children, depth + 1, path + " > " + item.label, fn);
    }
}

void WalkModel(const MenuModel& model, const std::function<void(const MenuItem&, int, const std::string&)>& fn) {
    for (const auto& menu : model.menus) Walk(menu.items, 1, menu.label, fn);
    Walk(model.account.items, 1, model.account.label, fn);
}

const MenuItem* Find(const MenuModel& model, const std::string& id, const std::string& argument = "") {
    const MenuItem* found = nullptr;
    WalkModel(model, [&](const MenuItem& item, int, const std::string&) {
        if (!found && item.id == id && (argument.empty() || item.argument == argument)) found = &item;
    });
    return found;
}

bool EndsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

int main() {
    const MenuInputs in = SampleInputs();
    const MenuModel model = BuildMenuModel(in);
    {
        auto hidden = in;
        hidden.sidebar_visible = false;
        hidden.panels.push_back({"Nodes", "Workspace", true, ""});
        const auto nav = BuildMenuModel(hidden);
        const auto* browser = Find(nav, "view.panel", "Nodes");
        Check(browser && browser->checked && browser->label == "Node Browser" &&
                  browser->hint.find("node types") != std::string::npos, "browser keeps its saved key");
        Check(Find(nav, "view.sidebar")->enabled && !Find(nav, "view.sidebar")->checked,
              "hidden sidebar has a recovery action");
        Check(!Find(nav, "view.sidebar_auto")->enabled && !Find(nav, "view.sidebar_auto")->disabled_reason.empty(),
              "hidden sidebar explains auto-hide");
        Check(Find(model, "view.sidebar_right")->checked && !Find(model, "view.sidebar_left")->checked,
              "sidebar placement reflects current state");
        Check(!SplitStudio(StudioLayout::Automatic, 1689) && SplitStudio(StudioLayout::Automatic, 1690),
              "fresh docks split only at desktop widths");
        Check(SplitStudio(StudioLayout::Split, 900) && !SplitStudio(StudioLayout::Tabbed, 1920),
              "explicit layout wins over width");
        float left = 338, right = 385, data = 369, bottom = 390;
        gui::studio::FitSplit(1880, 928, left, right, data, bottom);
        Check(left == 338 && right == 385 && data == 369 && bottom == 390, "wide split unchanged");
        Check(gui::studio::BrowserWidth(338, 280, 1880, 760) == 338, "keep a wider user split");
        Check(gui::studio::BrowserWidth(220, 280, 1224, 510) == 280, "large-text browser tabs fit");
        using cyxwiz::nodes_panel::LabelLines;
        const auto measure = [](std::string_view text) {
            float width = 0;
            for (unsigned char c : text) if ((c & 0xc0) != 0x80) width += 1;
            return width;
        };
        using Lines = std::vector<std::string_view>;
        Check(LabelLines("Deploy to Node Editor", 9, measure) == Lines{"Deploy to", "Node", "Editor"},
              "long card keeps all three lines");
        Check(LabelLines("InstanceNorm", 9, measure) == Lines{"Instance", "Norm"}, "camel case break");
        Check(LabelLines("Squeeze-Excitation", 10, measure) == Lines{"Squeeze-", "Excitation"}, "hyphen break");
        Check(LabelLines("Dense", 5, measure) == Lines{"Dense"}, "exact fit stays on one line");
        Check(LabelLines("\xCE\xB1\xCE\xB2\xCE\xB3", 1, measure) == Lines{"\xCE\xB1", "\xCE\xB2", "\xCE\xB3"},
              "UTF-8 extension name stays intact at narrow widths");
        Check(LabelLines("abc", 0, measure) == Lines{"a", "b", "c"}, "always advances at zero available width");
        Check(gui::studio::BrowserWidth(140, 280, 800, 350) < 178.5f, "keep canvas space on small displays");
        gui::studio::FitSplit(1224, 600, left, right, data, bottom);
        Check(1224 - left - right - data >= 500 && bottom <= 300, "saved desktop split fits a smaller window");
        const gui::studio::Rect canvas{0, 0, 1000, 400}, map{810, 250, 990, 390};
        float x = 900, y = 270;
        gui::studio::AvoidMinimap(x, y, 160, 24, 150, canvas, {});
        Check(x == 900 && y == 270, "hidden minimap reserves no space");
        gui::studio::AvoidMinimap(x, y, 160, 24, 150, canvas, map);
        Check(x == 900 && y + 24 <= 150, "training readout clears bottom minimap");
        x = 990;
        y = 249;
        gui::studio::AvoidMinimap(x, y, 78, 18, map.top - 5, canvas, map);
        Check(x + 39 <= canvas.right && y + 18 < map.top, "loss tag clears map and canvas edge");
        y = 90;
        gui::studio::AvoidMinimap(x, y, 160, 24, 10, canvas, {810, 10, 990, 150});
        Check(x + 80 < 810 && y == 90, "readout fits beside a top-right minimap");
        const auto above = gui::studio::SearchBox({0, 0, 500, 222}, {310, 72, 490, 212}, 32);
        Check(above.right == 490 && above.top >= 0 && above.bottom < 72,
              "large-text search leaves the minimap close button accessible");
        const gui::studio::Rect short_canvas{315, 135, 710, 314};
        const auto box = gui::studio::SearchBox(short_canvas, {520, 164, 700, 304}, 32);
        Check(box.left >= 315 && box.right < 520 && box.right - box.left >= 140 && box.bottom <= 314,
              "compact search fits beside the map above the 20 px footer");
        for (float map_x : {325.0f, 520.0f}) {
            for (float map_y : {145.0f, 164.0f}) {
                const gui::studio::Rect corner{map_x, map_y, map_x + 180, map_y + 140};
                const auto field = gui::studio::SearchBox(short_canvas, corner, 32);
                Check(field.right - field.left >= 140 && field.left >= 315 && field.right <= 710 &&
                      field.top >= 135 && field.bottom <= 314 &&
                      (field.left >= corner.right || field.right <= corner.left ||
                       field.top >= corner.bottom || field.bottom <= corner.top),
                      "short canvas supports search at all four minimap positions");
            }
        }
        const auto no_map = gui::studio::SearchBox(short_canvas, {}, 32);
        Check(no_map.right == 700 && no_map.right - no_map.left == 250, "search expands with minimap off");
        const auto short_box = gui::studio::SearchBox({0, 0, 330, 70}, {}, 32);
        Check(short_box.top >= 0 && short_box.bottom <= 70, "short search clears the footer");
        const std::vector<float> widths = {46, 52, 63, 47};
        for (int w = 150; w <= 1000; ++w) {
            const auto fit = FitNavigation(static_cast<float>(w), widths, 50, 320, 100, 114);
            float used = fit.compact_chips ? 100.0f : 320.0f;
            if (fit.search_label) used += 114;
            if (fit.visible_menus < widths.size()) used += 50;
            for (size_t i = 0; i < fit.visible_menus; ++i) used += widths[i];
            Check(used <= w, "menus and actions fit together");
            Check((fit.visible_menus == widths.size()) == (w >= 308), "overflow only when necessary");
            Check(fit.search_label == (w >= 642), "expand command search when there is room");
        }
    }

    // Rule: 12 menus, File to Help, in this order.
    const std::vector<std::string> expected_menus = {"File", "Edit", "View", "Nodes", "Train", "Data",
                                                     "Tools", "Script", "Deploy", "Simulation", "Apps", "Help"};
    Check(model.menus.size() == expected_menus.size(), "12 menus");
    for (size_t i = 0; i < expected_menus.size(); ++i)
        Check(model.menus[i].label == expected_menus[i], "menu order: " + expected_menus[i]);
    Check(model.account.label == "Account", "account menu");

    // Rule: at most two menu levels; every action has an id, a label and a
    // one-sentence hint; disabled items say why.
    std::set<std::string> dialog_labels;
    std::map<std::string, std::string> label_by_id;
    WalkModel(model, [&](const MenuItem& item, int depth, const std::string& path) {
        Check(depth <= 2, "menu depth <= 2 at " + path);
        if (item.kind == MenuItem::Kind::Separator) return;
        Check(!item.label.empty(), "label at " + path);
        if (item.kind == MenuItem::Kind::Header) return;
        Check(!item.id.empty(), "id for " + item.label);
        Check(!item.hint.empty() && EndsWith(item.hint, "."), "hint sentence for " + item.id);
        if (!item.enabled) Check(!item.disabled_reason.empty(), "disabled reason for " + item.id);
        if (item.planned) Check(!item.enabled, "planned item is disabled: " + item.id);
        if (item.kind == MenuItem::Kind::Action && EndsWith(item.label, "...") && item.id != "plugin.command")
            dialog_labels.insert(item.id);
        if (item.kind == MenuItem::Kind::Action && item.argument.empty()) {
            auto it = label_by_id.find(item.id);
            if (it == label_by_id.end()) label_by_id[item.id] = item.label;
            else Check(it->second == item.label, "one label per action: " + item.id);
        }
    });

    // Rule: "..." only on items that open a dialog. This set is the decision.
    const std::set<std::string> dialog_openers = {
        "file.new_project", "file.open_project", "script.new", "script.open", "file.save_as", "file.import_model",
        "file.preferences", "edit.find", "edit.replace", "edit.find_in_files", "edit.replace_in_files",
        "edit.go_to_line", "view.command_palette", "view.theme_editor", "nodes.python_node_maker", "tools.clear_cache",
        "nodes.freeze_but_last",
        "train.optimizer_settings", "train.compare_test_results", "train.export_test_report",
        "train.load_checkpoint", "train.resume_run", "data.import", "data.create_custom", "deploy.connect", "deploy.deploy",
        "deploy.convert_bin_to_dir", "deploy.convert_dir_to_bin",
        "help.browse_tutorials", "help.shortcuts", "help.report_issue", "help.check_updates", "help.about",
        "account.settings", "account.servers"};
    for (const auto& id : dialog_openers) Check(dialog_labels.count(id) == 1, "dialog opener has ...: " + id);
    for (const auto& id : dialog_labels) Check(dialog_openers.count(id) == 1, "... only on dialog openers: " + id);

    // Rule: every action of the old menu bar still exists (the inventory in
    // survey_menu_bar.md, one id per action).
    const std::vector<std::string> inventory = {
        "file.new_project", "file.open_project", "file.close_project", "file.new_window", "file.open_in_new_window",
        "script.new", "script.open", "file.save", "file.save_as", "file.save_all", "file.auto_save",
        "file.import_model", "export.cyxmodel", "export.safetensors", "export.onnx", "export.gguf",
        "file.open_recent", "file.clear_recent", "account.settings", "file.restart", "file.exit",
        "edit.undo", "edit.redo", "edit.cut", "edit.copy", "edit.paste", "edit.delete", "edit.select_all",
        "edit.go_to_line", "edit.duplicate_line", "edit.move_line_up", "edit.move_line_down", "edit.indent",
        "edit.outdent", "edit.uppercase", "edit.lowercase", "edit.titlecase", "edit.sort_asc", "edit.sort_desc",
        "edit.join_lines", "edit.find", "edit.replace", "edit.find_in_files", "edit.replace_in_files",
        "edit.toggle_line_comment", "edit.toggle_block_comment", "file.preferences",
        "view.panel", "view.save_layout", "view.reset_layout", "view.theme", "view.theme_editor",
        "view.studio_tabbed", "view.studio_split", "view.sidebar", "view.sidebar_left", "view.sidebar_right",
        "view.sidebar_auto",
        "view.studio_minimap", "view.script_minimap", "tools.idle_log", "tools.verbose_python", "view.fullscreen",
        "tools.profiler", "tools.monitor_system", "tools.monitor_memory", "tools.monitor_loaded_data", "tools.monitor_frames",
        "nodes.add_dense", "nodes.add_conv", "nodes.add_pooling", "nodes.add_dropout", "nodes.add_batchnorm",
        "nodes.add_attention", "nodes.group", "nodes.ungroup", "nodes.duplicate", "nodes.delete", "view.icon_pack",
        "nodes.python_node_maker",
        "nodes.freeze_selected", "nodes.unfreeze_selected", "nodes.freeze_loaded", "nodes.freeze_but_head",
        "nodes.freeze_but_last", "nodes.unfreeze_all",
        "train.compile", "train.local_debug", "train.start", "train.pause", "train.stop", "train.dashboard",
        "train.rl_dashboard", "train.optimizer_settings",
        // The Simulation actions come from simulation plugins (plugin API 1.4)
        "plugin.command",
        "train.hyperparam_search", "deploy.serving", "deploy.convert_bin_to_dir", "deploy.convert_dir_to_bin",
        "train.load_checkpoint", "train.run_test", "train.quick_test", "train.view_test_results",
        "train.compare_test_results", "train.export_test_report", "tools.clear_cache", "tools.gc",
        "tools.model_summary", "tools.flops", "tools.lr_finder", "tools.model_health", "tools.projector",
        "data.missing_values", "data.outliers", "data.correlation",
        "data.normalization", "data.standardization", "data.log_transform", "data.boxcox", "data.feature_scaling",
        "tools.descriptive_stats", "tools.hypothesis_test", "tools.regression", "tools.distribution_fitter",
        "tools.cross_validation", "tools.confusion_matrix", "tools.roc_auc", "tools.pr_curve",
        "tools.learning_curves", "tools.kmeans", "tools.dbscan", "tools.hierarchical", "tools.gmm",
        "tools.cluster_eval", "tools.dim_reduction", "tools.feature_importance", "tools.decision_boundary",
        "tools.gradcam", "tools.saliency",
        "tools.matrix_calculator", "tools.eigen", "tools.svd",
        "tools.qr", "tools.cholesky", "tools.fft", "tools.spectrogram", "tools.filter_designer",
        "tools.convolution", "tools.wavelet", "tools.gradient_descent", "tools.convexity", "tools.lp", "tools.qp",
        "tools.differentiation", "tools.integration", "tools.decomposition", "tools.acf_pacf",
        "tools.stationarity", "tools.seasonality", "tools.forecasting", "tools.tokenization",
        "tools.word_frequency", "tools.tfidf", "tools.embeddings", "tools.sentiment", "tools.language_model",
        "tools.speak", "tools.clean_recording", "tools.compare_voices",
        "tools.calculator", "tools.unit_converter", "tools.random_generator", "tools.hash_generator",
        "tools.json_viewer", "tools.regex_tester",
        "data.import", "data.create_custom", "data.statistics", "data.augment",
        "script.python_console", "script.run",
        "deploy.connect", "deploy.quantize_int8", "deploy.quantize_int4", "deploy.quantize_fp16", "deploy.deploy",
        "apps.panel", "apps.plugin", "apps.plugin_manager",
        "help.tutorial", "help.browse_tutorials", "help.documentation", "help.shortcuts", "help.api_reference",
        "help.report_issue", "help.check_updates", "help.about", "account.sign_out",
        // not in any menu today
        "view.command_palette", "script.stop"};
    for (const auto& id : inventory) Check(Find(model, id) != nullptr, "inventory action present: " + id);

    // Rule: the Planned set is exactly this (kept visible, never enabled).
    std::set<std::string> planned;
    WalkModel(model, [&](const MenuItem& item, int, const std::string&) { if (item.planned) planned.insert(item.id); });
    const std::set<std::string> expected_planned = {
        "export.gguf", "deploy.quantize_int8", "deploy.quantize_int4", "deploy.quantize_fp16",
        "help.check_updates", "data.augment"};
    Check(planned == expected_planned, "planned set");

    // Rule: every printed shortcut comes from the table, and within one
    // context a chord names one action.
    const auto& table = ShortcutTable();
    Check(!table.empty(), "shortcut table");
    std::map<std::pair<Context, std::string>, std::string> chord_owner;
    for (const auto& e : table) {
        Check(!e.action_id.empty() && !e.action_label.empty() && !e.chord.empty(), "shortcut entry complete");
        auto key = std::make_pair(e.context, e.chord);
        auto it = chord_owner.find(key);
        if (it == chord_owner.end()) chord_owner[key] = e.action_id;
        else Check(it->second == e.action_id, "chord used once per context: " + e.chord);
        if (e.context == Context::Any) Check(!e.window_handled || e.action_id == "file.exit",
                                             "global chord handled globally: " + e.chord);
    }
    WalkModel(model, [&](const MenuItem& item, int, const std::string&) {
        if (item.shortcut.empty()) return;
        const std::string id = (item.id == "view.panel" && item.argument == "Patterns") ? "view.patterns" : item.id;
        bool in_table = false;
        for (const auto& e : table) if (e.action_id == id && e.chord == item.shortcut) in_table = true;
        Check(in_table, "printed shortcut is documented: " + item.id + " " + item.shortcut);
    });
    // The collisions found in the survey are gone.
    Check(ShortcutFor("file.save_as", Context::Any) == "Ctrl+Shift+S", "Save As chord");
    Check(ShortcutFor("canvas.subgraph", Context::StudioCanvas) != "Ctrl+Shift+S", "subgraph moved off Save As");
    Check(ShortcutFor("script.cell_mode", Context::ScriptEditor) != "Ctrl+Shift+N", "cell mode moved off New Project");
    // Notebook command-mode keys are documented (TOFIX133 P0 item 7).
    Check(ShortcutFor("notebook.delete_cell", Context::ScriptNotebook) == "D, D", "notebook delete documented");
    Check(ShortcutFor("notebook.to_markdown", Context::ScriptNotebook) == "M", "notebook M documented");
    Check(ShortcutFor("script.cell_mode", Context::ScriptNotebook) == "Ctrl+Shift+M", "leave notebook documented");
    Check(ShortcutFor("variables.view_data", Context::Variables) == "Enter" &&
              ShortcutFor("variables.delete", Context::Variables) == "Delete",
          "Variable Explorer keys documented");
    Check(std::string(ContextName(Context::Variables)) == "Variable Explorer", "Variable Explorer context name");
    Check(ShortcutFor("table.slice_step", Context::TableViewer) == "Up, Down", "Data Viewer slice keys documented");
    Check(ShortcutFor("editor.select_occurrences", Context::ScriptEditor) == "Ctrl+Shift+L", "editor keys documented");
    Check(ShortcutFor("tools.model_summary", Context::Any).empty(), "Model Summary has no chord");
    // Window-wise: F5 and Ctrl+S do the matching action in the Script Editor.
    Check(ShortcutFor("train.start", Context::Any) == "F5" && ShortcutFor("script.run", Context::ScriptEditor) == "F5",
          "F5 runs in both windows");
    Check(ShortcutFor("file.save", Context::Any) == "Ctrl+S" && ShortcutFor("script.save", Context::ScriptEditor) == "Ctrl+S",
          "Ctrl+S saves in both windows");
    // Every menu path in the table names a real menu.
    std::set<std::string> menu_labels;
    for (const auto& m : model.menus) menu_labels.insert(m.label);
    for (const auto& e : table) {
        if (e.menu_path.empty()) continue;
        const std::string first = e.menu_path.substr(0, e.menu_path.find_first_of(" ,"));
        Check(menu_labels.count(first) == 1, "menu path names a menu: " + e.menu_path);
    }

    // Context: nothing focused disables editing with a reason; the Script
    // Editor enables it; the canvas needs a selection for node actions.
    {
        MenuInputs none = in;
        none.focus = Context::Any;
        const auto m0 = BuildMenuModel(none);
        Check(!Find(m0, "edit.undo")->enabled, "undo disabled with no focus");
        Check(!Find(m0, "nodes.group")->enabled, "group disabled off canvas");
        Check(Find(m0, "edit.find_in_files")->enabled, "find in files works everywhere");

        MenuInputs script = in;
        script.focus = Context::ScriptEditor;
        const auto m1 = BuildMenuModel(script);
        Check(Find(m1, "edit.undo")->enabled, "undo enabled in the Script Editor");
        Check(Find(m1, "edit.go_to_line")->enabled, "go to line enabled in the Script Editor");
        Check(Find(m1, "edit.undo")->shortcut == "Ctrl+Z", "undo chord");

        MenuInputs canvas = in;
        canvas.focus = Context::StudioCanvas;
        canvas.selected_nodes = 0;
        const auto m2 = BuildMenuModel(canvas);
        Check(!Find(m2, "nodes.group")->enabled && !Find(m2, "nodes.group")->disabled_reason.empty(),
              "group needs a selection");
        Check(!Find(m2, "edit.replace")->enabled, "replace is script-only");
        canvas.selected_nodes = 2;
        const auto m3 = BuildMenuModel(canvas);
        Check(Find(m3, "nodes.group")->enabled && Find(m3, "edit.cut")->enabled, "group and cut with a selection");
    }

    // Training state: Start disabled while running; Pause becomes Resume; a run
    // waiting for the GPU has Stop and no Pause.
    {
        MenuInputs running = in;
        running.training = TrainingState::Running;
        const auto m = BuildMenuModel(running);
        Check(!Find(m, "train.start")->enabled && Find(m, "train.stop")->enabled && Find(m, "train.pause")->enabled,
              "running state");
        MenuInputs paused = in;
        paused.training = TrainingState::Paused;
        const auto mp = BuildMenuModel(paused);
        Check(Find(mp, "train.resume") != nullptr && Find(mp, "train.pause") == nullptr, "paused shows Resume");
        MenuInputs waiting = in;
        waiting.training = TrainingState::WaitingForGpu;
        const auto mw = BuildMenuModel(waiting);
        Check(Find(mw, "train.pause") == nullptr && Find(mw, "train.resume") == nullptr, "waiting for the GPU hides Pause");
        Check(Find(mw, "train.stop")->enabled && !Find(mw, "train.start")->enabled, "waiting for the GPU can be stopped");
        Check(!Find(model, "train.stop")->enabled, "stop disabled when idle");
        // Resume a run starts a training: not while any trains, an RL run
        // included, with that run's own reason (its learner; its comparison).
        Check(Find(model, "train.resume_run")->enabled, "resume a run enabled when nothing trains");
        Check(!Find(m, "train.resume_run")->enabled, "resume a run disabled while training runs");
        MenuInputs sac = in;
        sac.rl_busy = "A SAC run is training. Stop it first.";
        const auto mr = BuildMenuModel(sac);
        Check(!Find(mr, "train.resume_run")->enabled &&
                  Find(mr, "train.resume_run")->disabled_reason == "A SAC run is training. Stop it first.",
              "resume a run disabled while an RL run is active, with the run's reason");
        MenuInputs both = sac;
        both.training = TrainingState::Running;
        Check(Find(BuildMenuModel(both), "train.resume_run")->disabled_reason == "Training is running. Stop it first.",
              "a training run's reason comes first");

        // The canvas's RL run is a training as any other: the same entries
        // act on it, and it says in its own words why nothing else starts.
        MenuInputs rl = in;
        rl.training = TrainingState::Running;
        rl.rl_run = true;
        rl.run_keeps_checkpoints = true;
        rl.rl_busy = "A SAC run is training. Stop it first.";
        const auto ml = BuildMenuModel(rl);
        Check(!Find(ml, "train.start")->enabled && Find(ml, "train.start")->disabled_reason == rl.rl_busy &&
                  !Find(ml, "train.resume_run")->enabled && Find(ml, "train.resume_run")->disabled_reason == rl.rl_busy,
              "an RL run: nothing else starts, in the run's words");
        Check(Find(ml, "train.pause")->enabled && Find(ml, "train.stop")->enabled &&
                  Find(ml, "train.stop_keep_checkpoint")->enabled,
              "an RL run is paused and stopped from the menu");
        Check(Find(ml, "train.stop")->hint ==
                      "Stops the run. It saves a resume checkpoint where it stops; Resume a run continues it." &&
                  Find(ml, "train.stop_keep_checkpoint")->hint ==
                      "Stops the run, which saves a resume checkpoint where it stops, as Stop Training does for a "
                      "reinforcement learning run; Resume a run continues it.",
              "an RL run's Stop saves a checkpoint, and both entries say so");
        MenuInputs rl_none = rl;
        rl_none.run_keeps_checkpoints = false;
        const auto mn = BuildMenuModel(rl_none);
        Check(Find(mn, "train.stop")->enabled && Find(mn, "train.stop")->hint == "Stops the run." &&
                  !Find(mn, "train.stop_keep_checkpoint")->enabled &&
                  Find(mn, "train.stop_keep_checkpoint")->disabled_reason ==
                      "This run keeps no resume checkpoints: its learner node's Keep resume checkpoints is 0.",
              "an RL run that keeps no checkpoints names its learner node");
        MenuInputs rl_paused = rl;
        rl_paused.training = TrainingState::Paused;
        const auto mrp = BuildMenuModel(rl_paused);
        Check(Find(mrp, "train.resume") != nullptr && Find(mrp, "train.resume")->enabled &&
                  Find(mrp, "train.pause") == nullptr && Find(mrp, "train.stop")->enabled,
              "a paused RL run shows Resume");
        MenuInputs rl_waiting = rl;
        rl_waiting.training = TrainingState::WaitingForGpu;
        const auto mrw = BuildMenuModel(rl_waiting);
        Check(Find(mrw, "train.pause") == nullptr && Find(mrw, "train.resume") == nullptr &&
                  Find(mrw, "train.stop")->enabled,
              "an RL run that waits for the GPU can only be stopped");
        // It has ended and compares its two policies: nothing to pause, Stop skips the comparison
        MenuInputs comparing = rl;
        comparing.rl_comparing = true;
        comparing.rl_busy = "The SAC run is comparing its best policy with its last one. Skip the comparison on the RL "
                            "Training Dashboard, or wait for it.";
        const auto mc = BuildMenuModel(comparing);
        Check(!Find(mc, "train.pause")->enabled &&
                  Find(mc, "train.pause")->disabled_reason ==
                      "The run has ended: it compares its best policy with its last one." &&
                  Find(mc, "train.stop")->enabled &&
                  Find(mc, "train.stop")->hint == "Skips the comparison: the run keeps its last policy." &&
                  !Find(mc, "train.stop_keep_checkpoint")->enabled &&
                  Find(mc, "train.stop_keep_checkpoint")->disabled_reason ==
                      "The run has ended: Stop Training skips the comparison of its two policies." &&
                  Find(mc, "train.start")->disabled_reason == comparing.rl_busy,
              "an RL run that compares its two policies");
        // The words of a graph's own training run are as they were
        const auto ms = BuildMenuModel(running);
        Check(Find(ms, "train.start")->disabled_reason == "Training is already running. Stop it first." &&
                  Find(ms, "train.stop")->hint == "Stops the run." &&
                  Find(ms, "train.stop_keep_checkpoint")->disabled_reason ==
                      "This run keeps no resume checkpoints: its Data Loader's Keep resume checkpoints is 0." &&
                  Find(ms, "train.stop_keep_checkpoint")->hint.rfind("Saves a resume checkpoint where the run stops", 0) == 0,
              "a training run's own words");
        // What is left of an RL run's flags when nothing trains changes nothing
        MenuInputs left = in;
        left.rl_run = true;
        left.rl_comparing = true;
        left.run_keeps_checkpoints = true;
        const auto mi = BuildMenuModel(left);
        Check(Find(mi, "train.start")->enabled && !Find(mi, "train.stop")->enabled &&
                  Find(mi, "train.stop")->hint == "Stops the run." &&
                  Find(mi, "train.pause")->disabled_reason == "No training is running." &&
                  Find(mi, "train.stop_keep_checkpoint")->disabled_reason == "No training is running." &&
                  Find(mi, "train.resume_run")->enabled,
              "no run: the RL flags change nothing");
    }

    // Dynamic lists: panels grouped with headers, themes, packs, recent
    // projects, plugin panels, tutorials.
    {
        const MenuItem* panels = Find(model, "view.panels");
        Check(panels && panels->kind == MenuItem::Kind::Submenu, "panels submenu");
        int headers = 0, entries = 0;
        for (const auto& c : panels->children) {
            if (c.kind == MenuItem::Kind::Header) ++headers;
            if (c.kind == MenuItem::Kind::Action) { ++entries; Check(c.checkable, "panel entry is checkable"); }
        }
        Check(headers == 5 && entries == 7, "panel groups and entries");
        Check(Find(model, "view.panel", "Patterns")->shortcut == "Ctrl+Shift+P", "Patterns panel shortcut");
        Check(Find(model, "view.panel", "CyxWiz Studio")->checked, "visible panel is checked");
        Check(Find(model, "view.theme", "CyxWizDark")->checked && !Find(model, "view.theme", "Dracula")->checked,
              "theme check state");
        Check(Find(model, "file.open_recent", in.recent_projects[1].id)->label == "mnist", "recent project entry");
        Check(Find(model, "apps.panel", "mujoco_viewport") != nullptr, "plugin panel entry");
        // Every loaded plugin is listed, with what it adds (TOFIX125 step 2.10).
        const MenuItem* activation = Find(model, "apps.plugin", "com.cyxwiz.examples.activation-nodes");
        Check(activation && activation->label == "Example Activation Nodes" && activation->detail == "2 nodes",
              "node-only plugin entry");
        Check(Find(model, "apps.plugin", "com.cyxwiz.simulation.mujoco")->detail == "2 windows, 5 nodes",
              "plugin with windows entry");
        Check(Find(model, "apps.plugin", "com.example.viewer") == nullptr &&
                  Find(model, "apps.plugin_manager", "com.example.viewer") != nullptr,
              "a plugin without nodes opens the Plugin Manager");
        MenuInputs node_only = in;
        node_only.plugin_panels.clear();
        Check(Find(BuildMenuModel(node_only), "apps.plugin", "com.cyxwiz.examples.activation-nodes") != nullptr,
              "node-only plugin listed without any window");
        MenuInputs none = in;
        none.plugin_panels.clear();
        none.loaded_plugins.clear();
        Check(Find(BuildMenuModel(none), "apps.plugin") == nullptr, "no plugins, no entries");
        // Python node bundles are listed under their own heading (TOFIX125 P4 step 4.5).
        MenuInputs bundles = none;
        bundles.python_bundles = {{"com.example.acts", "example-acts", "2 nodes \xC2\xB7 not approved", true}};
        const MenuModel bundle_model = BuildMenuModel(bundles);
        const MenuItem* bundle = Find(bundle_model, "apps.plugin", "com.example.acts");
        Check(bundle && bundle->label == "example-acts" && bundle->detail == "2 nodes \xC2\xB7 not approved",
              "a Python bundle opens its nodes");
        bool heading = false;
        for (const auto& menu : bundle_model.menus) {
            for (const auto& item : menu.items) heading = heading || item.label == "Python node bundles";
        }
        Check(heading, "under the heading Python node bundles");
        Check(Find(model, "help.tutorial", "getting_started")->checked, "completed tutorial is checked");
        Check(Find(model, "account.sign_out") != nullptr && Find(model, "account.sign_in") == nullptr,
              "signed in account menu");
        MenuInputs out = in;
        out.signed_in = false;
        Check(Find(BuildMenuModel(out), "account.sign_in") != nullptr, "signed out account menu");
        MenuInputs no_recent = in;
        no_recent.recent_projects.clear();
        Check(!Find(BuildMenuModel(no_recent), "file.recent")->enabled, "empty recent list is disabled with a reason");
    }

    // The Simulation menu: with no simulation graph open, what simulation
    // plugins add (their commands in groups under their name), then the
    // Simulation Monitor and their windows; without a plugin it says so.
    const auto simulation_menu = [](const MenuModel& built) {
        const Menu* sim = nullptr;
        for (const auto& menu : built.menus) if (menu.label == "Simulation") sim = &menu;
        return sim;
    };
    {
        const Menu* sim = simulation_menu(model);
        Check(sim && sim->items.size() == 8, "Simulation: a heading, 3 commands, 2 separators, 2 windows");
        Check(sim->items[0].kind == MenuItem::Kind::Header && sim->items[0].label == "Simulation (MuJoCo)",
              "the plugin's commands sit under its name");
        Check(sim->items[1].id == "plugin.command" && sim->items[1].argument == "sim.plugin:run" &&
                  !sim->items[1].enabled && sim->items[1].disabled_reason == "Load a model first.",
              "a disabled command keeps the plugin's reason");
        Check(sim->items[2].argument == "sim.plugin:stop" && sim->items[3].kind == MenuItem::Kind::Separator &&
                  sim->items[4].label == "Load MJCF Model..." && sim->items[4].enabled,
              "a separator between command groups");
        Check(sim->items[5].kind == MenuItem::Kind::Separator && sim->items[6].id == "simulation.monitor" &&
                  sim->items[6].checkable && !sim->items[6].checked,
              "the Simulation Monitor follows as a toggle");
        Check(sim->items[7].id == "apps.panel" && sim->items[7].argument == "mujoco_viewport" &&
                  sim->items[7].checkable,
              "the plugin's Simulation windows follow as toggles");

        // A simulation graph open: its run comes first and the plugin's own
        // run commands give way to it
        MenuInputs graph = in;
        graph.simulation_graph = true;
        graph.simulation_graph_name = "cartpole";
        graph.simulation_monitor_visible = true;
        graph.simulation_commands = {
            {"simulation.run", "Run Sim", "Runs the open graph's simulation.", true, ""},
            {"simulation.pause", "Pause", "Pauses the graph run.", false, "Nothing is running."},
            {"simulation.step", "Step Once", "Pauses the graph run and advances it one tick.", false,
             "Run the graph first."},
            {"simulation.stop", "Stop", "Stops the graph run.", false, "Nothing is running."},
            {"simulation.clear", "Clear Traces", "Empties every Signal Scope's trace; a run goes on.", true, ""}};
        const MenuModel graph_model = BuildMenuModel(graph);
        const Menu* run = simulation_menu(graph_model);
        Check(run && run->items.size() == 12, "graph run: heading, 5 commands, plugin heading, 1 command, 2 windows");
        Check(run->items[0].kind == MenuItem::Kind::Header && run->items[0].label == "Graph run: cartpole",
              "the graph run is headed by the graph's name");
        Check(run->items[1].id == "simulation.run" && run->items[1].enabled && run->items[2].id == "simulation.pause" &&
                  !run->items[2].enabled && run->items[2].disabled_reason == "Nothing is running." &&
                  run->items[5].id == "simulation.clear",
              "the graph run's commands with their reasons");
        Check(run->items[6].kind == MenuItem::Kind::Separator && run->items[7].label == "Simulation (MuJoCo)" &&
                  run->items[8].argument == "sim.plugin:load",
              "the plugin's run commands give way; its other commands stay");
        Check(run->items[10].id == "simulation.monitor" && run->items[10].checked, "the Monitor shows as open");
        const MenuItem* sync = Find(model, "plugin.command", "other.plugin:sync");
        bool robots_heading = false;
        for (const auto& menu : model.menus)
            if (menu.label == "Apps")
                for (const auto& item : menu.items) robots_heading = robots_heading || item.label == "Robots";
        Check(sync && robots_heading, "a command for an unknown menu sits in Apps under its title");
        // A command naming another Engine menu sits at that menu's end, after
        // a separator, and nowhere else
        MenuInputs named = in;
        named.plugin_commands.push_back({"tool.plugin:export", "Tools", "", "Export Robots", "Exports the robots.", true,
                                         "", false, false, "Tool Plugin", false});
        const MenuModel named_model = BuildMenuModel(named);
        int tools_hits = 0, other_hits = 0;
        bool at_end_after_separator = false;
        for (const auto& menu : named_model.menus) {
            for (size_t k = 0; k < menu.items.size(); ++k) {
                const auto& item = menu.items[k];
                if (item.id != "plugin.command" || item.argument != "tool.plugin:export") continue;
                if (menu.label == "Tools") {
                    ++tools_hits;
                    at_end_after_separator = k > 0 && menu.items[k - 1].kind == MenuItem::Kind::Separator &&
                                             k + 1 == menu.items.size();
                } else {
                    ++other_hits;
                }
            }
        }
        Check(tools_hits == 1 && other_hits == 0 && at_end_after_separator,
              "a command for an Engine menu sits once at that menu's end, after a separator");
        bool in_palette = false;
        for (const auto& entry : BuildPaletteEntries(named_model))
            in_palette = in_palette || (entry.argument == "tool.plugin:export" && entry.menu_path == "Tools");
        Check(in_palette, "the Command Palette lists it under its menu");
        MenuInputs bare = in;
        bare.plugin_commands.clear();
        bare.plugin_panels.clear();
        const MenuModel bare_model = BuildMenuModel(bare);
        const Menu* none = simulation_menu(bare_model);
        Check(none && none->items.size() == 3 && none->items[0].kind == MenuItem::Kind::Header &&
                  none->items[2].id == "simulation.monitor",
              "no simulation plugin: the menu says so and keeps the Monitor");
        // A plugin registered again (its commands around another plugin's):
        // each plugin heads its commands once, each of its groups stays whole
        MenuInputs mixed = bare;
        mixed.plugin_commands = {
            {"a.plugin:run", "Simulation", "run", "Run A", "", true, "", false, false, "Plugin A", false},
            {"b.plugin:run", "Simulation", "run", "Run B", "", true, "", false, false, "Plugin B", false},
            {"a.plugin:stop", "Simulation", "run", "Stop A", "", true, "", false, false, "Plugin A", false}};
        const MenuModel mixed_model = BuildMenuModel(mixed);
        const Menu* mixed_menu = simulation_menu(mixed_model);
        std::vector<std::string> labels;
        if (mixed_menu)
            for (const auto& item : mixed_menu->items)
                if (item.kind == MenuItem::Kind::Header || item.id == "plugin.command") labels.push_back(item.label);
        Check(labels.size() >= 5 && labels[0] == "Plugin A" && labels[1] == "Run A" && labels[2] == "Stop A" &&
                  labels[3] == "Plugin B" && labels[4] == "Run B",
              "a plugin's commands stay under one heading, in one group");
        MenuInputs signal_only = graph;
        signal_only.plugin_commands.clear();
        signal_only.plugin_panels.clear();
        const MenuModel signal_model = BuildMenuModel(signal_only);
        const Menu* signal = simulation_menu(signal_model);
        Check(signal && signal->items.size() == 10 && signal->items[6].kind == MenuItem::Kind::Separator &&
                  signal->items[7].kind == MenuItem::Kind::Header && signal->items[9].id == "simulation.monitor",
              "a signal graph without a plugin: its run, a separator, the note, the Monitor");
    }

    // ONNX export follows the build.
    Check(!Find(model, "export.onnx")->enabled, "ONNX disabled when not compiled");
    MenuInputs onnx = in;
    onnx.onnx_export_available = true;
    Check(Find(BuildMenuModel(onnx), "export.onnx")->enabled, "ONNX enabled when compiled");

    // Palette: one flat list with menu paths.
    const auto palette = BuildPaletteEntries(model);
    Check(palette.size() > 150, "palette has every action");
    for (const auto& e : palette) Check(!e.menu_path.empty() && !e.label.empty(), "palette entry complete: " + e.id);
    bool has_summary = false;
    for (const auto& e : palette) if (e.id == "tools.model_summary") has_summary = e.menu_path == "Tools > Model";
    Check(has_summary, "Model Summary path");
    // The Model window replaced Architecture Diagram and DNN Inference (TOFIX129 D11);
    // Architecture Suggestions went with them. Neural Architecture Search stays
    // (it trains its best versions, TOFIX178 H2), last under Tools > Model.
    for (const char* gone : {"tools.architecture_diagram", "tools.architecture_suggestions", "tools.dnn_inference"})
        Check(Find(model, gone) == nullptr, std::string("removed from the menu: ") + gone);
    Check(Find(model, "tools.nas") != nullptr, "Neural Architecture Search is under Tools > Model");

    // The account chip at the top-right corner (TOFIX129 A3b).
    {
        const AccountChip a = AccountChipFor("Sample User", "sample", "sample@example.com", "pro");
        Check(a.initials == "SU" && a.short_name == "Sample User" && a.plan == "Pro" && a.email == "sample@example.com",
              "a name gives initials, the whole short name and the plan");
        const AccountChip b = AccountChipFor("Maximilian Alexander Thorne", "", "m@example.com", "user");
        Check(b.initials == "MA" && b.short_name == "Maximilian" && b.full_name == "Maximilian Alexander Thorne" &&
                  b.plan.empty(),
              "a long name shows its first word; the free plan has no badge");
        const AccountChip c = AccountChipFor("", "code_wizard", "x@example.com", "admin");
        Check(c.full_name == "code_wizard" && c.initials == "CW" && c.plan == "Admin", "no name: the user name");
        const AccountChip d = AccountChipFor(" ", "", "jo@example.com", "");
        Check(d.full_name == "jo" && d.initials == "JO", "no name or user name: the email's local part");
        MenuInputs signed_in = in;
        signed_in.signed_in = true;
        signed_in.user_name = "Sample User";
        signed_in.user_email = "sample@example.com";
        signed_in.user_role = "pro";
        const MenuModel with_user = BuildMenuModel(signed_in);
        Check(with_user.account_chip.initials == "SU" && Find(with_user, "account.servers") != nullptr,
              "signed in: the chip and Servers... in the account menu");
        MenuInputs with_project = in;
        with_project.has_project = true;
        const MenuModel project_model = BuildMenuModel(with_project);
        Check(project_model.project.items.size() == 4 && project_model.project.items[0].id == "file.show_project_folder" &&
                  project_model.project.items[1].id == "file.copy_project_path",
              "the project chip's menu: Show in Explorer, Copy Path, Close Project");
        MenuInputs no_project = in;
        no_project.has_project = false;
        const MenuModel bare = BuildMenuModel(no_project);
        const MenuItem* show = Find(bare, "file.show_project_folder");
        Check(bare.project.items.empty() && show && !show->enabled, "no project: no chip menu, File > Show Project Folder greyed");
        MenuInputs fs = in;
        fs.fullscreen = true;
        const MenuModel fs_model = BuildMenuModel(fs);  // Find points into the model: keep it alive
        const MenuItem* full = Find(fs_model, "view.fullscreen");
        Check(full && full->enabled && full->checkable && full->checked && full->shortcut == "F11", "Full Screen is a real toggle on F11");
        const MenuItem* known = Find(bare, "help.known_issues");
        Check(known && !known->enabled && !known->disabled_reason.empty(), "Known Issues greyed with its reason when the file is missing");
        Check(Find(bare, "help.documentation")->shortcut == "F1" && Find(bare, "help.open_logs") != nullptr &&
                  Find(bare, "help.whats_new") != nullptr,
              "Help: Documentation (F1), What's New, Open Logs Folder");
    }

    std::cout << "menu presentation: " << palette.size() << " palette entries, " << table.size()
              << " shortcut entries, " << planned.size() << " planned items. OK\n";
    return 0;
}
