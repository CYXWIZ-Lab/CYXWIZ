#pragma once

// Plugins across sessions and what each one adds (TOFIX125 P2 steps 2.9 and
// 2.10, approved mockup row 5, "Plugin Manager card" and "Apps menu").
//
// The startup list remembers the plugins loaded in the Engine and whether
// each loads again when the Engine starts. It is stored as JSON next to the
// plugin permissions (plugin_startup_store.h). Pure data in, data out.

#include "../plugin/plugin_pack.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

struct PluginStartupEntry {
    std::string id;
    std::string folder;  // the folder holding plugin.json
    bool load_at_startup = true;
};

struct PluginStartupList {
    std::vector<PluginStartupEntry> entries;  // in the order they were first loaded
};

// Unknown or damaged text gives an empty list and the reason in `error`.
PluginStartupList ParsePluginStartupList(const std::string& json_text, std::string* error = nullptr);
std::string SerializePluginStartupList(const PluginStartupList& list);

// A plugin was loaded: listed with startup on; a listed one keeps its choice
// and takes the new folder.
void RecordPluginLoaded(PluginStartupList& list, const std::string& id, const std::string& folder);
// The user unloaded it: it no longer loads at startup.
void RecordPluginRemoved(PluginStartupList& list, const std::string& id);
void SetPluginLoadAtStartup(PluginStartupList& list, const std::string& id, bool on);
// A listed plugin keeps the user's choice. One not listed loads at startup
// only when it is an installed add-on (PluginsToLoadAtStartup loads those).
bool PluginLoadsAtStartup(const PluginStartupList& list, const std::string& id, bool installed_add_on = false);
// The plugins to load when the Engine starts. `pack_plugins` are the plugin
// packs active in the installed runtime (id and their current folder): a listed
// one loads from that folder, whatever folder was recorded (a pack update moves
// it); an installed pack not listed yet loads too, since installing it was the
// user's choice. A plugin the user set not to load stays off.
std::vector<PluginStartupEntry> PluginsToLoadAtStartup(
    const PluginStartupList& list, const std::vector<PluginStartupEntry>& pack_plugins = {});

// What a loaded plugin adds to the Engine.
struct PluginContribution {
    size_t windows = 0;
    size_t trainable_nodes = 0;
    size_t simulation_nodes = 0;
    std::vector<std::string> node_categories;  // the plugin's own grouping, in order
    size_t dataset_formats = 0;                // Data Input formats (IDataProvider)
    size_t analytics = 0;                      // Explore > Plugins analytics (IAnalyticsProvider)
};

// The card's note under "Load when the Engine starts", naming what the
// plugin adds (nodes, dataset formats, analytics, windows).
std::string PluginStartupNote(bool on, const PluginContribution& contribution);

// "Adds: 2 trainable nodes (Activations)", "Adds: 1 dataset format, 1
// analytic"; empty when it adds nothing.
std::string PluginAddsLine(const PluginContribution& contribution);
// The Apps menu entry's note: "2 nodes", "2 windows, 5 nodes", "1 format, 1 analytic".
std::string PluginMenuDetail(const PluginContribution& contribution);

// ---- The Plugin Manager card (TOFIX129 C6, approved mockup "Plugin Manager")

enum class PluginRunState { Loaded, Running, Failed, Disabled, Unloaded };

struct PluginCardFacts {
    std::string id;
    std::string name;
    PluginRunState state = PluginRunState::Loaded;
    std::string error;          // the manager's message: why it failed, or "waits for X, which ..."
    bool awaiting_answer = false;  // a permission request for it is open or queued
};

enum class PluginTone { Good, Waiting, Problem, Off };
enum class PluginAction { None, Disable, Start, TryAgain, Enable };

struct PluginCardView {
    std::string state_word;  // "Active", "Not started", "Waiting", "Failed", "Disabled", "Unloaded"
    PluginTone tone = PluginTone::Off;
    std::string reason;      // the sentence under the description; empty when Active
    PluginAction action = PluginAction::None;
    std::string action_label;
};

PluginCardView DescribePluginCard(const PluginCardFacts& facts);

// The list in name order (case-insensitive, then id), so a card keeps its
// place when another plugin loads or unloads.
std::vector<size_t> PluginCardOrder(const std::vector<PluginCardFacts>& cards);

// The Plugin Manager's status line, under the list. Its first line counts the
// loaded plugins and the add-ons the check refused, every state that has
// one, in a fixed order: "1 plugin: 1 active", "3 plugins: 1 active, 1
// waiting, 1 failed", "2 plugins: 1 active, 1 not loaded (check failed)";
// "No plugins" for none. A second line, "1 signed add-on verified", when any
// loaded plugin is an installed add-on that passed its check.
std::vector<std::string> PluginListSummary(const std::vector<PluginCardFacts>& cards,
                                           std::size_t refused_add_ons = 0, std::size_t verified_add_ons = 0);

// What a plugin asked for and what the user answered.
enum class PermissionAnswer { NotAsked, Allowed, Denied };

struct PluginPermissionFacts {
    std::string name;          // "Training Hooks"
    std::string description;   // "Hook into the training pipeline"
    bool needs_answer = false; // a dangerous permission: the user decides
    PermissionAnswer answer = PermissionAnswer::NotAsked;
    std::string help{};        // for a hover: what it lets through, and what happens without it
};

struct PluginPermissionRow {
    std::string name;
    std::string description;
    std::string answer;  // "Allowed", "Denied", "Not asked yet", "Allowed (low risk, not asked)"
    std::string help;
    bool can_change = false;
};

// A program a plugin may start (plugin.json "programs").
struct PluginProgramFacts {
    std::string name;         // "Scan Viewer"
    bool stays_open = false;  // an application: closing the Engine leaves it open
    bool of_another = false;  // another add-on brings it and lets this plugin start it
};
// "It brings Scan Viewer, which stays open when the Engine closes."; one of another add-on: "It can start
// Scan Viewer from another add-on, which..."; for none, that another add-on can offer one when it runs.
std::string PluginProgramsSentence(const std::vector<PluginProgramFacts>& programs);

std::vector<PluginPermissionRow> PluginPermissionRows(const std::vector<PluginPermissionFacts>& permissions);
// The card's link: "Permissions (2 allowed)", "Permissions (1 allowed, 1 denied)"; empty when it asks for none.
std::string PluginPermissionsLink(const std::vector<PluginPermissionFacts>& permissions);

// The Unload confirmation: what closes and what stops working.
std::string PluginUnloadQuestion(const std::string& name, const PluginContribution& contribution);

// ---- Where a plugin comes from, and whether it was checked (the Plugin
// Manager's trust line, approved mockup of 2026-11-25) ----

enum class PluginTrustKind {
    Developer,     // a folder from a search path or Install...: loaded as built
    SignedAddOn,   // an installed add-on, checked against its signed inventory
    RefusedAddOn   // an installed add-on the check refused: not loaded
};

enum class PluginTrustTone { Verified, Failed, Muted };

struct PluginTrustFacts {
    PluginTrustKind kind = PluginTrustKind::Developer;
    std::string package_version;
    std::string pack_id;
    std::string companion_base_id;
    std::string folder;              // as shown: relative to the Engine or the runtime where it can be
    std::size_t files_checked = 0;   // a signed add-on: what its check read
    std::uint64_t bytes_checked = 0;
    double check_ms = 0.0;
    std::string checked_at;          // "14:02"
    bool at_start = true;            // checked while the Engine started (else Refresh, Install...)
    // A refused add-on
    std::string reason;              // "bin\mujoco.dll does not match its signed package"
    std::string detail;              // the check's own words (a metadata refusal)
    std::size_t files_listed = 0;    // files in its signed inventory; 0 when its metadata was refused
    std::vector<plugin::PackFileIssue> issues;
};

struct PluginTrustView {
    std::string line;    // "Signed add-on, verified at start"
    std::string note;    // "package version 2", "loaded from plugins\examples\activation_nodes"
    PluginTrustTone tone = PluginTrustTone::Muted;
    std::string body;    // a refused add-on: what happened
    std::string hint;    // a refused add-on: what to do
    std::vector<std::pair<std::string, std::string>> details;  // empty values skipped
};

PluginTrustView PluginTrustLine(const PluginTrustFacts& facts);

// "8.7 MB", "512 KB"
std::string FormatPackBytes(std::uint64_t bytes);

// One file's problem in words: "same size, different contents".
std::string PackFileProblemText(plugin::PackFileProblem problem);

}  // namespace cyxwiz
