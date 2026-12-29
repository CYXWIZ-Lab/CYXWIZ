// Writes what the generated menu and shortcut reference of the docs is made
// from, as JSON: every menu of the menu bar (BuildMenuModel) and every row of
// the shortcut table (ShortcutTable), the one action table behind the menu
// bar, the Command Palette, the shortcut handler and Preferences > Shortcuts.
//
//   tool_menu_reference_dump <file.json>
//
// scripts/docs/generate_menu_reference.py runs this tool and writes
// docs/reference/menus.md and the tables of docs/reference/shortcuts.md.
//
// The menus are built for one stated input: a project open, nothing focused,
// training idle, signed out. Every list that changes at run time (recent
// projects, panels, themes, icon packs, tutorials, plugin windows, plugin
// commands, loaded plugins, Python node bundles, the simulation graph's run)
// gets one marked entry, so the commands that only show beside a list (Clear
// Recent Projects) appear; the generator writes one line for each such list.
// The menus are then built again with the lists empty, training paused or
// running, an RL run training or comparing its two policies, signed in, no project, the canvas or the
// Script Editor focused, and a build without ONNX export or KNOWN_ISSUES.md.
// A command that only one of those inputs shows is added with "only_when";
// every reason a command is greyed out under any of them is kept in
// "disabled_reasons".

#include "../src/core/menu_presentation.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
namespace menu = cyxwiz::menu;
using Kind = menu::MenuItem::Kind;

// A marked entry of a run-time list: the list's name follows the mark.
const std::string kMark = "@@";

const char* KindName(Kind kind) {
    switch (kind) {
        case Kind::Action: return "action";
        case Kind::Separator: return "separator";
        case Kind::Header: return "header";
        case Kind::Submenu: return "submenu";
    }
    return "action";
}

// The run-time list an entry was made from, or "" for a fixed entry.
std::string ListOf(const menu::MenuItem& item) {
    for (const std::string* text : {&item.label, &item.argument}) {
        const std::size_t at = text->find(kMark);
        if (at == std::string::npos) continue;
        std::size_t end = at + kMark.size();
        while (end < text->size() && (((*text)[end] >= 'a' && (*text)[end] <= 'z') || (*text)[end] == '_')) ++end;
        return text->substr(at + kMark.size(), end - at - kMark.size());
    }
    return {};
}

Json ItemsJson(const std::vector<menu::MenuItem>& items);

Json ItemJson(const menu::MenuItem& item) {
    Json j = Json::object();
    j["kind"] = KindName(item.kind);
    if (item.kind == Kind::Separator) return j;
    j["id"] = item.id;
    j["label"] = item.label;
    j["shortcut"] = item.shortcut;
    j["hint"] = item.hint;
    j["enabled"] = item.enabled;
    Json reasons = Json::array();
    if (!item.enabled && !item.planned && !item.disabled_reason.empty()) reasons.push_back(item.disabled_reason);
    j["disabled_reasons"] = reasons;
    j["checkable"] = item.checkable;
    j["planned"] = item.planned;
    if (item.kind == Kind::Submenu) j["children"] = ItemsJson(item.children);
    return j;
}

// The items of one menu level. The marked entries of a list become one
// {"kind": "dynamic", "list": name} entry; a heading whose entries (up to the
// next heading or separator) all come from one list belongs to that list.
Json ItemsJson(const std::vector<menu::MenuItem>& items) {
    std::vector<std::string> lists;
    lists.reserve(items.size());
    for (const auto& item : items) lists.push_back(ListOf(item));
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (items[i].kind != Kind::Header || !lists[i].empty()) continue;
        std::string list;
        std::size_t count = 0;
        bool one_list = true;
        for (std::size_t k = i + 1;
             k < items.size() && items[k].kind != Kind::Header && items[k].kind != Kind::Separator; ++k) {
            if (lists[k].empty() || (!list.empty() && lists[k] != list)) {
                one_list = false;
                break;
            }
            list = lists[k];
            ++count;
        }
        if (one_list && count > 0) lists[i] = list;
    }
    Json out = Json::array();
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (!lists[i].empty()) {
            if (!out.empty() && out.back()["kind"] == "dynamic" && out.back()["list"] == lists[i]) continue;
            out.push_back({{"kind", "dynamic"}, {"list", lists[i]}});
            continue;
        }
        out.push_back(ItemJson(items[i]));
    }
    return out;
}

std::string Key(const Json& item) {
    const std::string kind = item["kind"];
    if (kind == "separator") return {};
    if (kind == "dynamic") return "dynamic|" + item["list"].get<std::string>();
    return kind + "|" + item["id"].get<std::string>() + "|" + item["label"].get<std::string>();
}

void AddUnique(Json& array, const std::string& value) {
    for (const auto& v : array)
        if (v == value) return;
    array.push_back(value);
}

// One other input the menus are built with.
struct Variant {
    std::string name;       // what the variant input is, for "only_when"
    std::string base_name;  // what the stated input is, against this variant
    bool adds_items = true; // false: only its disabled reasons and headings are kept
    menu::MenuInputs inputs;
};

std::vector<Variant> Variants();

// An item only another variant shows (its "only_when" names that variant, not
// a stated input): this variant says nothing about it.
bool AddedByVariant(const Json& item) {
    static const std::set<std::string> names = [] {
        std::set<std::string> s;
        for (const auto& v : Variants()) s.insert(v.name);
        return s;
    }();
    for (const auto& when : item["only_when"])
        if (names.count(when.get<std::string>())) return true;
    return false;
}

// Folds a variant's items into the stated input's: the variant's greyed-out
// reasons, its headings that name the focus, and (when it adds items) the
// items only it shows, after the item they follow there.
void Merge(Json& base, const Json& variant, const Variant& v) {
    std::vector<bool> matched(base.size(), false);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < variant.size(); ++i) {
        const Json& item = variant[i];
        const std::string key = Key(item);
        if (key.empty()) continue;
        std::size_t found = base.size();
        for (std::size_t b = 0; b < base.size(); ++b) {
            if (Key(base[b]) == key) {
                found = b;
                break;
            }
        }
        if (found < base.size()) {
            matched[found] = true;
            Json& target = base[found];
            if (item["kind"] == "submenu" && target["kind"] == "submenu")
                Merge(target["children"], item["children"], v);
            if (item.contains("disabled_reasons"))
                for (const auto& reason : item["disabled_reasons"]) AddUnique(target["disabled_reasons"], reason);
            cursor = found + 1;
            continue;
        }
        if (v.adds_items) {
            Json added = item;
            added["only_when"] = Json::array({v.name});
            base.insert(base.begin() + static_cast<std::ptrdiff_t>(cursor), added);
            matched.insert(matched.begin() + static_cast<std::ptrdiff_t>(cursor), true);
            ++cursor;
        } else if (item["kind"] == "header" && i < base.size() && base[i]["kind"] == "header") {
            if (!base[i].contains("other_labels")) base[i]["other_labels"] = Json::array();
            AddUnique(base[i]["other_labels"], item["label"].get<std::string>());
        }
    }
    if (!v.adds_items) return;
    for (std::size_t b = 0; b < base.size(); ++b) {
        Json& item = base[b];
        if (matched[b] || Key(item).empty() || item["kind"] == "dynamic") continue;
        if (!item.contains("only_when")) item["only_when"] = Json::array({v.base_name});
        else if (!AddedByVariant(item)) AddUnique(item["only_when"], v.base_name);  // hidden by both inputs
    }
}

Json MenuJson(const menu::Menu& m) {
    return {{"id", m.id}, {"label", m.label}, {"items", ItemsJson(m.items)}};
}

menu::MenuInputs StatedInputs() {
    menu::MenuInputs in;
    in.focus = menu::Context::Any;
    in.has_project = true;
    in.training = menu::TrainingState::Idle;
    in.signed_in = false;
    in.known_issues_found = true;
    in.onnx_export_available = true;
    // One marked entry in every run-time list.
    in.panels.push_back({kMark + "panels", kMark + "panels", false, ""});
    in.recent_projects.push_back({kMark + "recent_projects", kMark + "recent_projects", false, ""});
    in.themes.push_back({kMark + "themes", kMark + "themes", false, ""});
    in.icon_packs.push_back({kMark + "icon_packs", kMark + "icon_packs", false, ""});
    in.tutorials.push_back({kMark + "tutorials", kMark + "tutorials", false, ""});
    in.plugin_panels.push_back({kMark + "plugin_panels", kMark + "plugin_panels", false, kMark + "plugin_panels"});
    in.plugin_panels.push_back({kMark + "simulation_windows", kMark + "simulation_windows", false, "Simulation"});
    menu::PluginCommandEntry simulation;
    simulation.key = kMark + "simulation_plugin_commands:command";
    simulation.menu = "Simulation";
    simulation.label = kMark + "simulation_plugin_commands";
    simulation.plugin_name = kMark + "simulation_plugin_commands";
    in.plugin_commands.push_back(simulation);
    menu::PluginCommandEntry own_menu;
    own_menu.key = kMark + "plugin_menu_commands:command";
    own_menu.menu = kMark + "plugin_menu_commands";
    own_menu.label = kMark + "plugin_menu_commands";
    own_menu.plugin_name = kMark + "plugin_menu_commands";
    in.plugin_commands.push_back(own_menu);
    in.simulation_graph = true;
    in.simulation_graph_name = kMark + "simulation_graph";
    in.simulation_commands.push_back({"simulation.run", kMark + "simulation_graph", "", true, ""});
    in.loaded_plugins.push_back({kMark + "loaded_plugins", kMark + "loaded_plugins", "", true});
    in.python_bundles.push_back({kMark + "python_bundles", kMark + "python_bundles", "", true});
    return in;
}

std::vector<Variant> Variants() {
    const menu::MenuInputs stated = StatedInputs();
    std::vector<Variant> out;
    {
        Variant v{"lists_empty", "lists_filled", true, stated};
        auto& in = v.inputs;
        in.panels.clear();
        in.recent_projects.clear();
        in.themes.clear();
        in.icon_packs.clear();
        in.tutorials.clear();
        in.plugin_panels.clear();
        in.plugin_commands.clear();
        in.simulation_graph = false;
        in.simulation_graph_name.clear();
        in.simulation_commands.clear();
        in.loaded_plugins.clear();
        in.python_bundles.clear();
        out.push_back(v);
    }
    {
        Variant v{"training_paused", "training_not_paused", true, stated};
        v.inputs.training = menu::TrainingState::Paused;
        out.push_back(v);
    }
    {
        Variant v{"training_running", "training_not_running", true, stated};
        v.inputs.training = menu::TrainingState::Running;
        out.push_back(v);
    }
    {
        Variant v{"training_waiting_for_gpu", "training_not_waiting_for_gpu", true, stated};
        v.inputs.training = menu::TrainingState::WaitingForGpu;
        out.push_back(v);
    }
    {
        // The canvas's RL run as the window gives it: it is the training in
        // progress, and it says why nothing else may start. This one keeps no
        // checkpoints, for that reason's words.
        Variant v{"rl_training", "", false, stated};
        v.inputs.training = menu::TrainingState::Running;
        v.inputs.rl_run = true;
        v.inputs.rl_busy = "A PPO run is training. Stop it first.";
        out.push_back(v);
    }
    {
        // It has ended and compares its best policy with its last one
        Variant v{"rl_comparing", "", false, stated};
        v.inputs.training = menu::TrainingState::Running;
        v.inputs.rl_run = true;
        v.inputs.rl_comparing = true;
        v.inputs.run_keeps_checkpoints = true;
        v.inputs.rl_busy = "The PPO run is comparing its best policy with its last one. Skip the comparison on the RL "
                           "Training Dashboard, or wait for it.";
        out.push_back(v);
    }
    {
        Variant v{"signed_in", "signed_out", true, stated};
        v.inputs.signed_in = true;
        v.inputs.user_name = "Account";
        out.push_back(v);
    }
    {
        Variant v{"no_project", "project_open", true, stated};
        v.inputs.has_project = false;
        out.push_back(v);
    }
    {
        Variant v{"canvas_focused", "", false, stated};
        v.inputs.focus = menu::Context::StudioCanvas;
        out.push_back(v);
    }
    {
        Variant v{"script_editor_focused", "", false, stated};
        v.inputs.focus = menu::Context::ScriptEditor;
        out.push_back(v);
    }
    {
        Variant v{"build_without_extras", "", false, stated};
        v.inputs.onnx_export_available = false;
        v.inputs.known_issues_found = false;
        out.push_back(v);
    }
    return out;
}

const std::vector<menu::Context>& Contexts() {
    static const std::vector<menu::Context> contexts = {
        menu::Context::Any,       menu::Context::StudioCanvas,   menu::Context::ScriptEditor,
        menu::Context::ScriptDebugging, menu::Context::ScriptNotebook, menu::Context::Variables,
        menu::Context::TableViewer, menu::Context::DataStudio};
    return contexts;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: tool_menu_reference_dump <file.json>\n";
        return 1;
    }

    const menu::MenuModel stated = menu::BuildMenuModel(StatedInputs());
    Json menus = Json::array();
    for (const auto& m : stated.menus) menus.push_back(MenuJson(m));
    Json account = MenuJson(stated.account);
    Json project = MenuJson(stated.project);

    for (const auto& v : Variants()) {
        const menu::MenuModel model = menu::BuildMenuModel(v.inputs);
        for (const auto& m : model.menus) {
            bool found = false;
            for (auto& target : menus) {
                if (target["id"] != m.id) continue;
                Merge(target["items"], ItemsJson(m.items), v);
                found = true;
            }
            if (!found) {
                std::cerr << "menu '" << m.id << "' is only built for the input '" << v.name << "'\n";
                return 1;
            }
        }
        Merge(account["items"], ItemsJson(model.account.items), v);
        if (!model.project.id.empty()) Merge(project["items"], ItemsJson(model.project.items), v);
    }

    Json contexts = Json::array();
    for (const auto context : Contexts()) contexts.push_back(menu::ContextName(context));
    Json shortcuts = Json::array();
    for (const auto& e : menu::ShortcutTable()) {
        shortcuts.push_back({{"context", menu::ContextName(e.context)},
                             {"action_id", e.action_id},
                             {"label", e.action_label},
                             {"chord", e.chord},
                             {"menu_path", e.menu_path},
                             {"window_handled", e.window_handled},
                             {"planned", e.planned}});
    }

    Json document = {
        {"input", "A project open, nothing focused, training idle, signed out; one marked entry in each run-time list"},
        {"menus", menus},
        {"project", project},
        {"account", account},
        {"contexts", contexts},
        {"shortcuts", shortcuts}};

    std::ofstream out(argv[1], std::ios::binary);
    if (!out) {
        std::cerr << "cannot write " << argv[1] << '\n';
        return 1;
    }
    out << document.dump(2) << '\n';
    out.close();
    if (!out) {
        std::cerr << "cannot write " << argv[1] << '\n';
        return 1;
    }
    std::cout << "Menu reference dump: " << argv[1] << " (" << menus.size() << " menus, " << shortcuts.size()
              << " shortcuts)\n";
    return 0;
}
