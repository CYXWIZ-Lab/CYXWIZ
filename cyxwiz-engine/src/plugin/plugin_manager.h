#pragma once

#include "plugin_types.h"
#include "plugin_loader.h"
#include "plugin_pack.h"
#include "engine_plugin_context.h"
#include "security/permission_requests.h"
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <mutex>
#include <set>
#include <filesystem>
#include <functional>
#include <string>

namespace cyxwiz::plugin {

// Forward declarations
class PluginContext;
struct AssistantContextSnapshot;
struct AssistantCommandRequest;
struct AssistantCommandResponse;

// ============================================================================
// PluginManager - Singleton managing plugin discovery, loading, and lifecycle
// ============================================================================

class PluginManager {
public:
    static PluginManager& Instance();

    // Non-copyable
    PluginManager(const PluginManager&) = delete;
    PluginManager& operator=(const PluginManager&) = delete;

    // ===== Discovery =====

    // Set directories to search for plugins (in priority order)
    void SetSearchPaths(const std::vector<std::filesystem::path>& paths);
    const std::vector<std::filesystem::path>& GetSearchPaths() const { return search_paths_; }

    // The add-ons (plugin packs) active in the installed runtime, from
    // ConfigureInstalledPluginPacks (plugin_pack_trust.h): the verified ones
    // are listed by discovery and loaded at startup from their folders, each
    // checked against its signed inventory first; the refused ones are kept
    // with their reason. LoadPlugin then tells a folder apart: an active
    // add-on loads checked, a refused one or any other folder under the
    // runtime's plugins/ is refused, anything else is a developer plugin.
    void SetPackPlugins(InstalledPluginPacks packs);
    const std::vector<PackPlugin>& GetPackPlugins() const { return installed_packs_.packs; }
    // The add-ons not loaded and why: refused at start (signed metadata) or
    // when their files were checked (cleared when one later loads).
    std::vector<PackRefusal> GetPackRefusals() const;
    // Set while the Engine loads its plugins at start: an add-on's check then
    // reads "at start", later ones (Refresh, Install...) "when it loaded".
    void SetStartupLoading(bool loading);

    // Discover all plugin directories in search paths and the active plugin packs
    std::vector<std::filesystem::path> DiscoverPlugins() const;

    // ===== Loading =====

    // Load a single plugin from a directory containing plugin.json. On
    // failure the reason goes to the log and, when given, to *error.
    bool LoadPlugin(const std::filesystem::path& plugin_dir, std::string* error = nullptr);

    // Load all plugins from search paths
    void LoadAllFromSearchPaths();

    // ===== Lifecycle =====

    // Initialize a loaded plugin (calls OnLoad + OnInitialize)
    bool InitializePlugin(const std::string& plugin_id);

    // Initialize all loaded plugins (respects dependency order)
    void InitializeAll();

    // Shutdown a running plugin (calls OnShutdown)
    void ShutdownPlugin(const std::string& plugin_id);

    // Shutdown all running plugins (reverse dependency order)
    void ShutdownAll();

    // Unload a plugin (calls OnUnload, frees DLL)
    void UnloadPlugin(const std::string& plugin_id);

    // Unload all plugins
    void UnloadAll();

    // Enable a disabled plugin
    bool EnablePlugin(const std::string& plugin_id);

    // Disable a running plugin
    void DisablePlugin(const std::string& plugin_id);

    // Called on the UI thread before a plugin is shut down or unloaded, outside
    // the manager's locks: whatever runs the plugin's code (a graph simulation
    // run) stops there first.
    void SetPluginStoppingHandler(std::function<void(const std::string& plugin_id)> handler);

    // ===== Querying =====

    // Get plugin by ID (returns nullptr if not found)
    IPlugin* GetPlugin(const std::string& plugin_id) const;

    // Get loaded plugin info by ID
    LoadedPlugin* GetLoadedPlugin(const std::string& plugin_id) const;

    // Get all loaded plugins
    std::vector<const LoadedPlugin*> GetAllPlugins() const;

    // Get plugin IDs
    std::vector<std::string> GetPluginIds() const;

    // Get plugin count
    size_t GetPluginCount() const;

    // Get plugin state
    PluginState GetPluginState(const std::string& plugin_id) const;

    // Set plugin state (used by security/error handling)
    void SetPluginState(const std::string& plugin_id, PluginState state);

    // Get context for plugin
    PluginContext* GetContext(const std::string& plugin_id) const;

    // Publish assistant context to all initialized plugin contexts.
    void SetAssistantContextSnapshotForAll(const AssistantContextSnapshot& snapshot);

    // Run a slash-command request through the first loaded assistant provider.
    AssistantCommandResponse RunAssistantCommand(const AssistantCommandRequest& request);

    // ===== Dependency Resolution =====

    // Get load order respecting dependencies (topological sort)
    std::vector<std::string> ResolveLoadOrder() const;

    // Removes the plugin's nodes, panels, data loaders, training hooks and
    // analytics from their registries. Each registry takes its own lock.
    void RemoveRegistrations(const std::string& plugin_id);

    // ===== Security =====

    // The permission requests of starting plugins (gui/plugin_permission_request draws the shown one)
    security::PermissionRequests& PermissionRequestQueue() { return permission_requests_; }
    // A permission request for this plugin is shown or waiting.
    bool IsAwaitingPermission(const std::string& plugin_id) const;

private:
    PluginManager() = default;
    ~PluginManager();

    // Per plugin: the lease every module of its trainable nodes holds
    // (TOFIX125). On unload the plugin's library moves into the lease, so
    // it is freed only when the last module made by it is destroyed.
    struct ExtensionLease;
    std::unordered_map<std::string, std::shared_ptr<ExtensionLease>> extension_leases_;

    std::function<void(const std::string& plugin_id)> plugin_stopping_handler_;

    // Plugin storage: id -> LoadedPlugin
    std::unordered_map<std::string, std::unique_ptr<LoadedPlugin>> plugins_;

    // Plugin contexts: id -> the Engine's context for that plugin
    std::unordered_map<std::string, std::unique_ptr<EnginePluginContext>> contexts_;

    // Search paths for plugin directories
    std::vector<std::filesystem::path> search_paths_;
    InstalledPluginPacks installed_packs_;
    std::unordered_map<std::string, PackRefusal> load_refusals_;  // plugin id -> refused at load
    bool startup_loading_ = false;

    // Thread safety
    mutable std::recursive_mutex mutex_;
    mutable std::mutex assistant_command_mutex_;

    // Permission approval dialog
    security::PermissionRequests permission_requests_;

    // Why `plugin` cannot start now, from plugin.json "dependencies": one is
    // not installed, has a version outside the constraint, or failed (`wait`
    // false); one has not started yet (`wait` true). "" when all are running.
    // Must be called with mutex_ held.
    std::string DependencyProblem(const LoadedPlugin& plugin, bool& wait) const;

    // Topological sort for dependency resolution (Kahn's algorithm)
    // Must be called with mutex_ already held.
    std::vector<std::string> TopologicalSortInternal(
        const std::unordered_map<std::string, std::vector<std::string>>& graph,
        const std::set<std::string>& loaded_ids
    ) const;
};

} // namespace cyxwiz::plugin
