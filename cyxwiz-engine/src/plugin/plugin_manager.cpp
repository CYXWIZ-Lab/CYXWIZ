#include "plugin_manager.h"
#include "plugin_version_constraint.h"
#include "plugin_context.h"
#include <imgui.h>
#include "security/safe_execute.h"
#include "security/permission_store.h"
#include "../core/extension_node_registry.h"
#include "registries/plugin_panel_registry.h"
#include "registries/plugin_command_registry.h"
#include "registries/plugin_preferences_registry.h"
#include "registries/plugin_simulation_registry.h"
#include "registries/plugin_environment_registry.h"
#include "registries/plugin_task_registry.h"
#include "registries/plugin_data_loader_registry.h"
#include "registries/plugin_training_hook_manager.h"
#include "registries/plugin_analytics_registry.h"
#include "interfaces/i_panel_provider.h"
#include "interfaces/i_node_provider.h"
#include "interfaces/i_simulation_provider.h"
#include "interfaces/i_environment_provider.h"
#include "interfaces/i_environment_evaluation_provider.h"
#include "interfaces/i_environment_rules_provider.h"
#include "interfaces/i_task_provider.h"
#include "interfaces/i_tensor_node_provider.h"
#include <cyxwiz/sequential.h>
#include "interfaces/i_training_hook.h"
#include "interfaces/i_data_provider.h"
#include "interfaces/i_analytics_provider.h"
#include "interfaces/i_assistant_provider.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <optional>
#include <queue>
#include <set>

namespace cyxwiz::plugin {

// Owns an unloaded plugin's library while modules made by it are alive.
struct PluginManager::ExtensionLease {
    std::unique_ptr<LoadedPlugin> parked;
};

namespace {

// Adapts a plugin's ITensorNodeProvider to the engine's factory for one
// node type. Every call into the plugin goes through crash isolation, and
// a fault becomes an error on the node instead of ending the Engine.
class PluginTensorNodeFactory : public ITensorNodeFactory {
public:
    PluginTensorNodeFactory(std::string plugin_id, std::string type_name, ITensorNodeProvider* provider)
        : plugin_id_(std::move(plugin_id)), type_name_(std::move(type_name)), provider_(provider) {}

    ExtensionShapeResult InferOutputShape(
        const std::vector<size_t>& input_shape,
        const std::map<std::string, std::string>& parameters) const override {
        ExtensionShapeResult result;
        const auto call = security::SafeExecute(plugin_id_, "InferOutputShape", [&]() {
            result = provider_->InferOutputShape(type_name_, input_shape, parameters);
        });
        if (!call.success) {
            return {false, {}, call.error_message.empty() ? "the plugin failed" : call.error_message};
        }
        return result;
    }

    std::unique_ptr<Module> CreateModule(
        const std::vector<size_t>& input_shape,
        const std::map<std::string, std::string>& parameters,
        std::string& error) const override {
        std::unique_ptr<Module> module;
        const auto call = security::SafeExecute(plugin_id_, "CreateModule", [&]() {
            module = provider_->CreateModule(type_name_, input_shape, parameters, error);
        });
        if (!call.success) {
            error = call.error_message.empty() ? "the plugin failed" : call.error_message;
            return nullptr;
        }
        return module;
    }

private:
    std::string plugin_id_;
    std::string type_name_;
    ITensorNodeProvider* provider_;
};

// A folder as the file system names it (case folded on Windows), to tell an
// add-on's folder apart however the caller spelled it.
std::string FolderKey(const std::filesystem::path& folder) {
    std::error_code ec;
    auto canonical = std::filesystem::weakly_canonical(std::filesystem::absolute(folder, ec), ec);
    if (ec) canonical = std::filesystem::absolute(folder, ec).lexically_normal();
    std::string key = canonical.generic_string();
    while (key.size() > 1 && key.back() == '/') key.pop_back();
#ifdef _WIN32
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    return key;
}

bool IsInside(const std::string& folder_key, const std::string& root_key) {
    return folder_key.size() > root_key.size() && folder_key.compare(0, root_key.size(), root_key) == 0 &&
           folder_key[root_key.size()] == '/';
}

std::string RefusalLogLine(const PackRefusal& refusal) {
    return "Add-on " + refusal.title + " was not loaded: " + refusal.reason +
           ". Repair it in CyxWiz Installer > Add-ons.";
}

std::vector<std::string> SplitChoices(const char* text) {
    std::vector<std::string> choices;
    std::string current;
    for (const char* c = text ? text : ""; *c; ++c) {
        if (*c == ',') {
            if (!current.empty()) choices.push_back(current);
            current.clear();
        } else {
            current += *c;
        }
    }
    if (!current.empty()) choices.push_back(current);
    return choices;
}

}  // namespace

// ============================================================================
// Singleton
// ============================================================================

PluginManager& PluginManager::Instance() {
    static PluginManager instance;
    return instance;
}

PluginManager::~PluginManager() {
    ShutdownAll();
    UnloadAll();
}

// ============================================================================
// Discovery
// ============================================================================

void PluginManager::SetSearchPaths(const std::vector<std::filesystem::path>& paths) {
    std::lock_guard lock(mutex_);
    search_paths_ = paths;
    spdlog::debug("PluginManager: {} search paths configured", search_paths_.size());
    for (const auto& p : search_paths_) {
        spdlog::debug("  Plugin search path: {}", p.string());
    }
}

void PluginManager::SetPackPlugins(InstalledPluginPacks packs) {
    std::lock_guard lock(mutex_);
    installed_packs_ = std::move(packs);
    load_refusals_.clear();
    for (const auto& pack : installed_packs_.packs) {
        spdlog::debug("  Plugin pack {} ({}): {}", pack.plugin_id, pack.pack_id, pack.directory.string());
    }
}

void PluginManager::SetStartupLoading(bool loading) {
    std::lock_guard lock(mutex_);
    startup_loading_ = loading;
}

std::vector<PackRefusal> PluginManager::GetPackRefusals() const {
    std::lock_guard lock(mutex_);
    std::vector<PackRefusal> refusals = installed_packs_.refusals;
    for (const auto& pack : installed_packs_.packs) {
        if (const auto it = load_refusals_.find(pack.plugin_id); it != load_refusals_.end())
            refusals.push_back(it->second);
    }
    return refusals;
}

std::vector<std::filesystem::path> PluginManager::DiscoverPlugins() const {
    std::vector<std::filesystem::path> plugin_dirs;
    for (const auto& pack : installed_packs_.packs) plugin_dirs.push_back(pack.directory);

    for (const auto& search_path : search_paths_) {
        if (!std::filesystem::exists(search_path)) {
            continue;
        }

        try {
            // Use recursive iterator to find nested plugins (e.g., simulation/mujoco/)
            for (const auto& entry : std::filesystem::recursive_directory_iterator(search_path)) {
                if (!entry.is_directory()) continue;

                // Check if directory contains plugin.json
                auto manifest_path = entry.path() / "plugin.json";
                if (std::filesystem::exists(manifest_path)) {
                    plugin_dirs.push_back(entry.path());
                }
            }
        } catch (const std::filesystem::filesystem_error& e) {
            spdlog::warn("PluginManager: Error scanning {}: {}", search_path.string(), e.what());
        }
    }

    spdlog::info("PluginManager: Discovered {} plugin directories", plugin_dirs.size());
    return plugin_dirs;
}

// ============================================================================
// Loading
// ============================================================================

bool PluginManager::LoadPlugin(const std::filesystem::path& plugin_dir, std::string* error_out) {
    // An installed add-on's folder: loaded only as the active, verified pack.
    std::optional<PackPlugin> pack;
    PackFileChecks checks;
    {
        std::lock_guard lock(mutex_);
        if (!installed_packs_.runtime_root.empty()) {
            const std::string key = FolderKey(plugin_dir);
            for (const auto& candidate : installed_packs_.packs) {
                if (FolderKey(candidate.directory) == key) pack = candidate;
            }
            if (!pack) {
                for (const auto& refusal : installed_packs_.refusals) {
                    if (FolderKey(refusal.directory) != key) continue;
                    if (error_out) *error_out = refusal.reason;
                    spdlog::debug("PluginManager: {} is refused: {}", plugin_dir.string(), refusal.reason);
                    return false;
                }
                if (IsInside(key, FolderKey(installed_packs_.runtime_root / "plugins"))) {
                    const std::string reason = "not an active installed add-on";
                    spdlog::warn("PluginManager: {} was not loaded: {}", plugin_dir.string(), reason);
                    if (error_out) *error_out = reason;
                    return false;
                }
            }
            checks = installed_packs_.checks;
        }
        if (pack && plugins_.count(pack->plugin_id)) {
            spdlog::debug("PluginManager: Plugin {} is already loaded", pack->plugin_id);
            return true;
        }
    }
    if (pack) {
        // Checked before plugin.json is read: its id comes from the signed pack.
        const PackLoadCheck check{pack->pack_id, pack->package_version, pack->components, checks};
        PackLoadResult result;
        std::string error;
        auto loaded = PluginLoader::LoadFromDirectory(plugin_dir, error, &check, &result);
        std::lock_guard lock(mutex_);
        if (!loaded) {
            if (result.refused) {
                PackRefusal refusal;
                refusal.plugin_id = pack->plugin_id;
                refusal.pack_id = pack->pack_id;
                refusal.title = pack->title;
                refusal.package_version = pack->package_version;
                refusal.directory = pack->directory;
                refusal.reason = error;
                refusal.issues = std::move(result.issues);
                refusal.files_listed = pack->components.size();
                refusal.checked_at = std::chrono::system_clock::now();
                refusal.at_start = startup_loading_;
                spdlog::warn("{}", RefusalLogLine(refusal));
                load_refusals_[pack->plugin_id] = std::move(refusal);
            } else {
                spdlog::error("PluginManager: Failed to load plugin from {}: {}", plugin_dir.string(), error);
            }
            if (error_out) *error_out = error;
            return false;
        }
        if (loaded->manifest.id != pack->plugin_id) {
            const std::string reason = "its plugin.json names " + loaded->manifest.id + ", not " + pack->plugin_id;
            spdlog::error("PluginManager: Failed to load plugin from {}: {}", plugin_dir.string(), reason);
            if (error_out) *error_out = reason;
            return false;
        }
        load_refusals_.erase(pack->plugin_id);
        loaded->pack_checked_at_start = startup_loading_;
        if (plugins_.count(pack->plugin_id)) {
            spdlog::warn("PluginManager: Plugin {} already loaded, skipping", pack->plugin_id);
            if (error_out) *error_out = "a plugin with the id " + pack->plugin_id + " is already loaded";
            return false;
        }
        spdlog::debug("PluginManager: Loaded plugin {} ({})", loaded->manifest.name, pack->plugin_id);
        plugins_[pack->plugin_id] = std::move(loaded);
        return true;
    }

    // Pre-check: parse manifest to get ID before loading DLL.
    // Avoids loading (and then unloading) a DLL that's already in use,
    // which would FreeLibrary the active plugin's code and crash.
    {
        PluginManifest manifest;
        std::string manifest_error;
        if (PluginLoader::ParseManifest(plugin_dir, manifest, manifest_error)) {
            std::lock_guard lock(mutex_);
            if (plugins_.count(manifest.id)) {
                spdlog::debug("PluginManager: Plugin {} is already loaded", manifest.id);
                return true;
            }
        }
    }

    std::string error;
    auto loaded = PluginLoader::LoadFromDirectory(plugin_dir, error);

    if (!loaded) {
        spdlog::error("PluginManager: Failed to load plugin from {}: {}", plugin_dir.string(), error);
        if (error_out) *error_out = error;
        return false;
    }

    const std::string& id = loaded->manifest.id;

    std::lock_guard lock(mutex_);

    // Double-check for duplicate (race condition guard)
    if (plugins_.count(id)) {
        spdlog::warn("PluginManager: Plugin {} already loaded, skipping", id);
        if (error_out) *error_out = "a plugin with the id " + id + " is already loaded";
        return false;
    }

    spdlog::debug("PluginManager: Loaded plugin {} ({})", loaded->manifest.name, id);
    plugins_[id] = std::move(loaded);
    return true;
}

void PluginManager::LoadAllFromSearchPaths() {
    // Library copies left by earlier sessions go before this one loads any.
    static std::once_flag pruned;
    std::call_once(pruned, [] { PluginLoader::PruneLibraryCache(); });

    auto plugin_dirs = DiscoverPlugins();

    for (const auto& dir : plugin_dirs) {
        LoadPlugin(dir);
    }
}

// ============================================================================
// Lifecycle
// ============================================================================

bool PluginManager::InitializePlugin(const std::string& plugin_id) {
    std::lock_guard lock(mutex_);

    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) {
        spdlog::error("PluginManager: Cannot initialize unknown plugin {}", plugin_id);
        return false;
    }

    auto& plugin = it->second;

    if (plugin->state == PluginState::Initialized ||
        plugin->state == PluginState::Active) {
        return true;
    }

    if (plugin->state != PluginState::Loaded) {
        spdlog::warn("PluginManager: Plugin {} is in state {}, expected Loaded",
                     plugin_id, PluginStateToString(plugin->state));
        return false;
    }

    if (!plugin->instance) {
        spdlog::error("PluginManager: Plugin {} has no instance", plugin_id);
        plugin->state = PluginState::Failed;
        return false;
    }

    // Its dependencies run first (plugin.json "dependencies"); one that has
    // not started yet starts this plugin when it does.
    {
        bool wait = false;
        const std::string problem = DependencyProblem(*plugin, wait);
        if (!problem.empty()) {
            plugin->error_message = problem;
            if (wait) {
                spdlog::info("PluginManager: Plugin {} {}", plugin_id, problem);
            } else {
                spdlog::error("PluginManager: Plugin {} cannot start: {}", plugin_id, problem);
                plugin->state = PluginState::Failed;
            }
            return false;
        }
    }

    // Check for undecided dangerous permissions
    {
        auto& perm_store = security::PermissionStore::Instance();
        auto undecided = perm_store.GetUndecidedDangerous(
            plugin_id, plugin->manifest.version.ToString(), plugin->manifest.permissions);

        if (!undecided.empty()) {
            // Queue permission dialog — initialization will be deferred
            if (permission_requests_.RequestApproval(plugin->manifest, undecided,
                    [this, plugin_id](const security::PermissionRequests::PendingApproval& approval) {
                        auto& store = security::PermissionStore::Instance();
                        for (size_t i = 0; i < approval.permissions.size(); ++i) {
                            store.SetDecision(
                                approval.plugin_id, approval.plugin_version,
                                approval.permissions[i],
                                approval.allowed[i] ? security::PermissionDecision::Allowed
                                                    : security::PermissionDecision::Denied);
                        }
                        store.Save();
                        spdlog::info("PluginManager: Permission decisions saved for '{}', retrying init",
                                     approval.plugin_name);
                        // Retry initialization now that decisions are stored
                        InitializePlugin(plugin_id);
                    })) {
                spdlog::info("PluginManager: Plugin {} awaiting permission approval", plugin_id);
                return false;
            }
        }
    }

    // Create PluginContext for this plugin
    auto ctx = std::make_unique<EnginePluginContext>(plugin_id, plugin->manifest.version.ToString(),
                                                     plugin->manifest.api_version, plugin->instance,
                                                     plugin->plugin_dir);

    // Share engine's ImGui context with the DLL so plugin UI rendering works
    plugin->instance->SetImGuiContext(ImGui::GetCurrentContext());

    // Call OnLoad (with crash isolation)
    {
        bool load_ok = false;
        auto result = security::SafeExecuteBool(plugin_id, "OnLoad",
            [&]() { return plugin->instance->OnLoad(*ctx); }, load_ok);
        if (!result.success) {
            plugin->state = PluginState::Failed;
            plugin->error_message = result.error_message;
            return false;
        }
        if (!load_ok) {
            spdlog::error("PluginManager: Plugin {} OnLoad() returned false", plugin_id);
            plugin->state = PluginState::Failed;
            plugin->error_message = "OnLoad() returned false";
            return false;
        }
    }

    // From here a failure (OnInitialize, a crashing registration) still gives
    // the plugin its last call, OnUnload, with the context OnLoad got and
    // while that context lives: a plugin may keep it (MuJoCo's log handlers
    // do) and must let go of it there. Its registrations go too, and an
    // earlier start's context with them (OnUnload has run; UnloadPlugin must
    // not call it again).
    bool started = false;
    struct OnUnloadUnlessStarted {
        PluginManager& manager;
        LoadedPlugin& plugin;
        EnginePluginContext& context;
        const std::string& plugin_id;
        const bool& started;
        ~OnUnloadUnlessStarted() {
            if (started) return;
            security::SafeExecute(plugin_id, "OnUnload", [&]() { plugin.instance->OnUnload(context); });
            manager.RemoveRegistrations(plugin_id);
            manager.contexts_.erase(plugin_id);
        }
    } unload_on_failure{*this, *plugin, *ctx, plugin_id, started};

    // Its programs can be started from OnInitialize on.
    PluginPrograms::Instance().Register(plugin_id, plugin->plugin_dir, plugin->programs);

    // Call OnInitialize (with crash isolation)
    {
        bool init_ok = false;
        auto result = security::SafeExecuteBool(plugin_id, "OnInitialize",
            [&]() { return plugin->instance->OnInitialize(*ctx); }, init_ok);
        if (!result.success) {
            plugin->state = PluginState::Failed;
            plugin->error_message = result.error_message;
            return false;
        }
        if (!init_ok) {
            spdlog::error("PluginManager: Plugin {} OnInitialize() returned false", plugin_id);
            plugin->state = PluginState::Failed;
            plugin->error_message = "OnInitialize() returned false";
            return false;
        }
    }

    // Engine-side registration via QueryInterface (bypasses DLL singleton duplication).
    // Virtual dispatch on IPlugin* resolves to DLL code, returning correct interface pointers.
    // Each registration is wrapped in SafeExecute to catch crashes from buggy plugins.
    {
        auto* instance = plugin->instance;

        // What a plugin offers through QueryInterface needs the same
        // permission as the context's Register* call for it; without it the
        // offer is not registered and the reason is reported.
        const auto permitted = [&](PluginPermission permission, const char* what) {
            if (ctx->CheckPermission(permission, what)) return true;
            plugin->skipped_nodes.push_back(std::string(what) + ": GetRequiredPermissions() does not include the " +
                                            ctx->PermissionLabel(permission) + " permission");
            return false;
        };
        plugin->skipped_nodes.clear();

        // Register panels (with crash isolation)
        auto* panel_provider = static_cast<IPanelProvider*>(instance->QueryInterface("IPanelProvider"));
        if (panel_provider && !permitted(PluginPermission::UIModify, "IPanelProvider")) panel_provider = nullptr;
        if (auto* p = panel_provider) {
            auto reg_result = security::SafeExecute(plugin_id, "RegisterPanels", [&]() {
                auto dll_panels = p->GetPanels();
                for (const auto& pi : dll_panels) {
                    PluginPanelRegistry::Instance().RegisterDirect(
                        plugin_id,
                        std::string(pi.panel_id.c_str()),
                        std::string(pi.title.c_str()),
                        std::string(pi.category.c_str()),
                        pi.show_by_default, p);
                }
                spdlog::info("PluginManager: Registered {} panels for '{}'", dll_panels.size(), plugin_id);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
        }

        // Register menu commands (plugin API 1.4, with crash isolation)
        auto* command_provider = static_cast<ICommandProvider*>(instance->QueryInterface("ICommandProvider"));
        if (command_provider && !permitted(PluginPermission::UIModify, "ICommandProvider")) command_provider = nullptr;
        if (auto* p = command_provider) {
            auto reg_result = security::SafeExecute(plugin_id, "RegisterCommands", [&]() {
                const auto commands = p->GetCommands();
                for (const auto& command : commands) PluginCommandRegistry::Instance().Register(plugin_id, command, p);
                spdlog::info("PluginManager: Registered {} menu commands for '{}'", commands.size(), plugin_id);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
        }

        // Register the Preferences sections (plugin API 1.4, with crash isolation)
        auto* preferences_provider = static_cast<IPreferencesProvider*>(instance->QueryInterface("IPreferencesProvider"));
        if (preferences_provider && !permitted(PluginPermission::UIModify, "IPreferencesProvider")) preferences_provider = nullptr;
        if (auto* p = preferences_provider) {
            auto reg_result = security::SafeExecute(plugin_id, "RegisterPreferences", [&]() {
                const auto sections = p->GetPreferenceSections();
                for (const auto& section : sections) PluginPreferencesRegistry::Instance().Register(plugin_id, section, p);
                spdlog::info("PluginManager: Registered {} Preferences sections for '{}'", sections.size(), plugin_id);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
        }

        // Register the nodes that run in a graph simulation (plugin API 1.4, with crash isolation)
        auto* simulation_provider = static_cast<ISimulationProvider*>(instance->QueryInterface("ISimulationProvider"));
        if (simulation_provider && !permitted(PluginPermission::UIModify, "ISimulationProvider")) simulation_provider = nullptr;
        if (auto* p = simulation_provider) {
            auto reg_result = security::SafeExecute(plugin_id, "RegisterSimulationNodes", [&]() {
                const auto nodes = p->GetSimulationNodes();
                for (const auto& node : nodes) PluginSimulationRegistry::Instance().Register(plugin_id, node, p);
                spdlog::info("PluginManager: Registered {} simulation nodes for '{}'", nodes.size(), plugin_id);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
        }

        // Register the environments for reinforcement learning (plugin API 1.4, with crash isolation)
        auto* environment_provider = static_cast<IEnvironmentProvider*>(instance->QueryInterface("IEnvironmentProvider"));
        if (environment_provider && !permitted(PluginPermission::Training, "IEnvironmentProvider")) environment_provider = nullptr;
        if (auto* p = environment_provider) {
            // Optional, under the same permission: their rules in words, and how to test a policy
            auto* rules = static_cast<IEnvironmentRulesProvider*>(instance->QueryInterface("IEnvironmentRulesProvider"));
            auto* evaluation =
                static_cast<IEnvironmentEvaluationProvider*>(instance->QueryInterface("IEnvironmentEvaluationProvider"));
            auto& lease = extension_leases_[plugin_id];
            if (!lease) lease = std::make_shared<ExtensionLease>();
            auto reg_result = security::SafeExecute(plugin_id, "RegisterEnvironments", [&]() {
                const auto environments = p->GetEnvironments();
                for (const auto& environment : environments)
                    PluginEnvironmentRegistry::Instance().Register(plugin_id, environment, p, lease, rules, evaluation);
                spdlog::info("PluginManager: Registered {} environments for '{}'", environments.size(), plugin_id);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
        }

        // Register the tasks built in the graph (plugin API 1.7, with crash isolation)
        auto* task_provider = static_cast<ITaskProvider*>(instance->QueryInterface("ITaskProvider"));
        if (task_provider && !permitted(PluginPermission::Training, "ITaskProvider")) task_provider = nullptr;
        if (auto* p = task_provider) {
            auto& lease = extension_leases_[plugin_id];
            if (!lease) lease = std::make_shared<ExtensionLease>();
            auto reg_result = security::SafeExecute(plugin_id, "RegisterTasks", [&]() {
                const auto description = p->DescribeTasks();
                PluginTaskRegistry::Instance().Register(plugin_id, description, p, lease);
                spdlog::info("PluginManager: Registered {} task term kinds for '{}'", description.kinds.size(), plugin_id);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
        }

        // Register nodes (with crash isolation)
        auto* node_provider = static_cast<INodeProvider*>(instance->QueryInterface("INodeProvider"));
        if (node_provider && !permitted(PluginPermission::UIModify, "INodeProvider")) node_provider = nullptr;
        if (auto* p = node_provider) {
            struct EnumState {
                std::string plugin_id;
                INodeProvider* provider;
                std::string source_path;
                PluginNodeTypeInfo current;
                size_t count = 0;
            };
            EnumState state;
            state.plugin_id = plugin_id;
            state.provider = p;
            state.source_path = plugin->plugin_dir.string();

            NodeTypeCallback cb{};
            cb.user_data = &state;
            cb.on_node = [](void* ud, const char* type_name, const char* display_name,
                           const char* category, const char* description,
                           uint32_t color, const char* icon,
                           bool supports_dynamic_pins, const char* dynamic_pin_trigger) {
                auto* s = static_cast<EnumState*>(ud);
                s->current = PluginNodeTypeInfo{};
                s->current.type_name = type_name ? type_name : "";
                s->current.display_name = display_name ? display_name : "";
                s->current.category = category ? category : "";
                s->current.description = description ? description : "";
                s->current.color = color;
                s->current.icon = icon ? icon : "";
                s->current.supports_dynamic_pins = supports_dynamic_pins;
                s->current.dynamic_pin_trigger = dynamic_pin_trigger ? dynamic_pin_trigger : "";
            };
            cb.on_pin = [](void* ud, const char* name, const char* type, bool is_input) {
                auto* s = static_cast<EnumState*>(ud);
                s->current.pins.push_back({name ? name : "", type ? type : "", is_input});
            };
            cb.on_param = [](void* ud, const char* key, const char* value) {
                auto* s = static_cast<EnumState*>(ud);
                if (key && value) {
                    s->current.default_parameters[key] = value;
                }
            };
            cb.on_node_done = [](void* ud) {
                auto* s = static_cast<EnumState*>(ud);
                ExtensionNodeRegistry::Registration registration;
                registration.descriptor = DescribeSignalNode(s->plugin_id, s->current);
                registration.descriptor.source_path = s->source_path;
                registration.signal_provider = s->provider;
                // Already registered by this plugin through RegisterNodeProvider.
                const auto existing = ExtensionNodeRegistry::Instance().Find(MakeExtensionTypeId(
                    registration.descriptor.provider_id, registration.descriptor.type_name));
                if (existing && existing->provider_id == s->plugin_id) {
                    s->count++;
                    return;
                }
                std::string error;
                if (ExtensionNodeRegistry::Instance().Register(std::move(registration), error)) {
                    s->count++;
                } else {
                    spdlog::warn("PluginManager: node not registered: {}", error);
                }
            };

            auto reg_result = security::SafeExecute(plugin_id, "RegisterNodes", [&]() {
                p->EnumerateNodeTypes(cb);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
            spdlog::info("PluginManager: Registered {} nodes for '{}'", state.count, plugin_id);
        }

        // Register trainable nodes (TOFIX125, API 1.1), with crash isolation
        auto* tensor_provider = static_cast<ITensorNodeProvider*>(instance->QueryInterface("ITensorNodeProvider"));
        if (tensor_provider && !permitted(PluginPermission::Training, "ITensorNodeProvider")) tensor_provider = nullptr;
        if (auto* p = tensor_provider) {
            struct TensorEnumState {
                std::string plugin_id;
                std::string source_path;
                ITensorNodeProvider* provider = nullptr;
                std::shared_ptr<void> lease;
                ExtensionNodeDescriptor current;
                size_t count = 0;
                std::vector<std::string> skipped;
            };
            TensorEnumState tstate;
            tstate.plugin_id = plugin_id;
            tstate.source_path = plugin->plugin_dir.string();
            tstate.provider = p;
            auto& lease = extension_leases_[plugin_id];
            if (!lease) lease = std::make_shared<ExtensionLease>();
            tstate.lease = lease;

            TensorNodeCallback cb{};
            cb.user_data = &tstate;
            cb.on_node = [](void* ud, const char* type_name, const char* display_name,
                            const char* category, const char* description, const char* version,
                            uint32_t color, const char* icon, bool is_activation) {
                auto* s = static_cast<TensorEnumState*>(ud);
                s->current = ExtensionNodeDescriptor{};
                auto& d = s->current;
                d.provider_id = s->plugin_id;
                d.type_name = type_name ? type_name : "";
                d.version = version ? version : "";
                d.source = ExtensionSource::NativePlugin;
                d.source_path = s->source_path;
                d.kind = ExtensionNodeKind::TensorLayer;
                d.role = is_activation ? ExtensionLayerRole::Activation : ExtensionLayerRole::Layer;
                d.menu_category = category ? category : "";
                d.color = color;
                d.metadata.name = (display_name && *display_name) ? display_name : d.type_name;
                d.metadata.brief_description = description ? description : "";
                d.metadata.icon = icon ? icon : "";
            };
            cb.on_pin = [](void* ud, const char* name, bool is_input) {
                auto* s = static_cast<TensorEnumState*>(ud);
                PortDefinition port(name ? name : "", PinType::Tensor);
                (is_input ? s->current.metadata.inputs : s->current.metadata.outputs).push_back(std::move(port));
            };
            cb.on_parameter = [](void* ud, const char* name, const char* type, const char* default_value,
                                 const char* description, const char* choices) {
                auto* s = static_cast<TensorEnumState*>(ud);
                s->current.metadata.parameters.emplace_back(
                    name ? name : "", type ? type : "string", default_value ? default_value : "",
                    description ? description : "", SplitChoices(choices));
            };
            cb.on_node_done = [](void* ud) {
                auto* s = static_cast<TensorEnumState*>(ud);
                ExtensionNodeRegistry::Registration registration;
                registration.descriptor = std::move(s->current);
                registration.tensor_factory = std::make_shared<PluginTensorNodeFactory>(
                    s->plugin_id, registration.descriptor.type_name, s->provider);
                registration.provider_lease = s->lease;
                std::string error;
                if (registration.descriptor.metadata.inputs.size() != 1 ||
                    registration.descriptor.metadata.outputs.size() != 1) {
                    s->skipped.push_back(registration.descriptor.type_name +
                                         ": it needs exactly one input and one output pin");
                    spdlog::warn("PluginManager: trainable node {}:{} not registered: {}", s->plugin_id,
                                 registration.descriptor.type_name, s->skipped.back());
                } else if (ExtensionNodeRegistry::Instance().Register(std::move(registration), error)) {
                    s->count++;
                } else {
                    s->skipped.push_back(error);
                    spdlog::warn("PluginManager: trainable node not registered: {}", error);
                }
            };

            auto reg_result = security::SafeExecute(plugin_id, "RegisterTensorNodes", [&]() {
                p->EnumerateTensorNodes(cb);
            });
            if (!reg_result.success) {
                plugin->state = PluginState::Failed;
                plugin->error_message = reg_result.error_message;
                return false;
            }
            plugin->skipped_nodes.insert(plugin->skipped_nodes.end(), tstate.skipped.begin(), tstate.skipped.end());
            spdlog::info("PluginManager: Registered {} trainable nodes for '{}'", tstate.count, plugin_id);
        }

        // Register training hook (with crash isolation)
        auto* hook = static_cast<ITrainingHook*>(instance->QueryInterface("ITrainingHook"));
        if (hook && !permitted(PluginPermission::Training, "ITrainingHook")) hook = nullptr;
        if (auto* p = hook) {
            auto reg_result = security::SafeExecute(plugin_id, "RegisterTrainingHook", [&]() {
                PluginTrainingHookManager::Instance().RegisterHook(plugin_id, p);
            });
            if (reg_result.success) {
                spdlog::info("PluginManager: Registered ITrainingHook for '{}'", plugin_id);
            }
        }

        // Data and analytics providers: only in a plugin built for their
        // current shape (an older one would be called with another layout).
        const auto data_interfaces = [&](const char* what) {
            if (ctx->CheckDataInterfaces(what)) return true;
            plugin->skipped_nodes.push_back(std::string(what) + ": built for plugin API " +
                                            plugin->manifest.api_version.ToString() + "; it needs " +
                                            kDataInterfacesApi.ToString() + " or newer (rebuild the plugin)");
            return false;
        };

        // Register data provider (with crash isolation: GetLoaders runs plugin code)
        auto* data_provider = static_cast<IDataProvider*>(instance->QueryInterface("IDataProvider"));
        if (data_provider && permitted(PluginPermission::DataRegistry, "IDataProvider") &&
            data_interfaces("IDataProvider")) {
            security::SafeExecute(plugin_id, "RegisterDataProvider", [&]() {
                PluginDataLoaderRegistry::Instance().Register(plugin_id, plugin->manifest.version.ToString(),
                                                              data_provider);
            });
        }

        // Register analytics provider (with crash isolation)
        auto* analytics = static_cast<IAnalyticsProvider*>(instance->QueryInterface("IAnalyticsProvider"));
        if (analytics && permitted(PluginPermission::DataRegistry, "IAnalyticsProvider") &&
            data_interfaces("IAnalyticsProvider")) {
            security::SafeExecute(plugin_id, "RegisterAnalyticsProvider", [&]() {
                PluginAnalyticsRegistry::Instance().Register(plugin_id, plugin->manifest.version.ToString(), analytics);
            });
        }
    }

    plugin->state = PluginState::Initialized;
    plugin->error_message.clear();
    started = true;
    contexts_[plugin_id] = std::move(ctx);

    spdlog::info("PluginManager: Plugin {} initialized successfully", plugin_id);

    // Plugins that waited for this one.
    std::vector<std::string> waiting;
    for (const auto& [id, other] : plugins_) {
        if (other->state != PluginState::Loaded) continue;
        for (const auto& dep : other->manifest.dependencies) {
            if (dep.plugin_id == plugin_id) waiting.push_back(id);
        }
    }
    for (const auto& id : waiting) InitializePlugin(id);
    return true;
}

std::string PluginManager::DependencyProblem(const LoadedPlugin& plugin, bool& wait) const {
    wait = false;
    std::string waiting_for;
    for (const auto& dep : plugin.manifest.dependencies) {
        const std::string wanted = dep.plugin_id + (dep.version_constraint.empty() ? "" : " " + dep.version_constraint);
        const auto it = plugins_.find(dep.plugin_id);
        if (it == plugins_.end()) return "needs " + wanted + ", which is not installed";
        const LoadedPlugin& other = *it->second;
        std::string error;
        if (!VersionMeetsConstraint(other.manifest.version, dep.version_constraint, &error)) {
            if (!error.empty()) return "its dependency on " + dep.plugin_id + ": " + error;
            return "needs " + wanted + "; version " + other.manifest.version.ToString() + " is installed";
        }
        if (other.state == PluginState::Initialized || other.state == PluginState::Active) continue;
        if (other.state == PluginState::Loaded) {
            if (waiting_for.empty()) waiting_for = dep.plugin_id;
            continue;
        }
        return "needs " + dep.plugin_id + ", which did not start" +
               (other.error_message.empty() ? std::string() : " (" + other.error_message + ")");
    }
    if (waiting_for.empty()) return {};
    wait = true;
    return "waits for " + waiting_for + ", which has not started yet";
}

void PluginManager::InitializeAll() {
    // Get load order from dependency resolution
    auto order = ResolveLoadOrder();

    size_t ready_count = 0;
    size_t initialized_count = 0;
    for (const auto& id : order) {
        const auto state = GetPluginState(id);
        if (state == PluginState::Initialized || state == PluginState::Active) {
            ready_count++;
            continue;
        }
        if (state != PluginState::Loaded) {
            continue;
        }
        if (InitializePlugin(id)) {
            ready_count++;
            initialized_count++;
        }
    }

    spdlog::info("PluginManager: {}/{} plugins ready ({} initialized)",
                 ready_count, order.size(), initialized_count);
}

// Everything a plugin registered points into its library: remove it all
// before the library can be freed.
void PluginManager::RemoveRegistrations(const std::string& plugin_id) {
    ExtensionNodeRegistry::Instance().RemoveByProvider(plugin_id);
    PluginPanelRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginCommandRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginPreferencesRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginSimulationRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginEnvironmentRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginTaskRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginDataLoaderRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginTrainingHookManager::Instance().RemoveByPlugin(plugin_id);
    PluginAnalyticsRegistry::Instance().RemoveByPlugin(plugin_id);
    PluginPrograms::Instance().RemoveByPlugin(plugin_id);
}

void PluginManager::SetPluginStoppingHandler(std::function<void(const std::string& plugin_id)> handler) {
    plugin_stopping_handler_ = std::move(handler);
}

void PluginManager::ShutdownPlugin(const std::string& plugin_id) {
    if (plugin_stopping_handler_) plugin_stopping_handler_(plugin_id);
    std::lock_guard assistant_lock(assistant_command_mutex_);
    std::lock_guard lock(mutex_);

    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) return;

    auto& plugin = it->second;
    if (plugin->state != PluginState::Initialized && plugin->state != PluginState::Active) {
        return;
    }

    auto ctx_it = contexts_.find(plugin_id);
    if (ctx_it == contexts_.end()) return;

    security::SafeExecute(plugin_id, "OnShutdown",
        [&]() { plugin->instance->OnShutdown(*ctx_it->second); });

    RemoveRegistrations(plugin_id);

    plugin->state = PluginState::Loaded;
    // The context stays until UnloadPlugin: OnUnload is the plugin's last call
    // and gets it (erasing it here skipped OnUnload after a shutdown, as at
    // every Engine exit). A new InitializePlugin replaces it.

    spdlog::info("PluginManager: Plugin {} shut down", plugin_id);
}

void PluginManager::ShutdownAll() {
    // Get order, then shutdown outside lock
    auto order = ResolveLoadOrder();
    std::reverse(order.begin(), order.end());

    for (const auto& id : order) {
        ShutdownPlugin(id);
    }
}

void PluginManager::UnloadPlugin(const std::string& plugin_id) {
    if (plugin_stopping_handler_) plugin_stopping_handler_(plugin_id);
    std::lock_guard assistant_lock(assistant_command_mutex_);
    std::lock_guard lock(mutex_);

    // Clear any pending permission requests for this plugin
    permission_requests_.ClearPendingForPlugin(plugin_id);

    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) return;

    auto& plugin = it->second;
    auto ctx_it = contexts_.find(plugin_id);

    // Shutdown if initialized/active
    if (plugin->state == PluginState::Initialized || plugin->state == PluginState::Active) {
        if (plugin->instance && ctx_it != contexts_.end()) {
            security::SafeExecute(plugin_id, "OnShutdown",
                [&]() { plugin->instance->OnShutdown(*ctx_it->second); });
        }
        plugin->state = PluginState::Loaded;
    }
    // Before OnUnload and before the library is freed: its nodes, panels,
    // loaders and hooks point into it (Unload used to skip this).
    RemoveRegistrations(plugin_id);

    // Call OnUnload while context still exists (with crash isolation)
    if (plugin->instance && ctx_it != contexts_.end()) {
        security::SafeExecute(plugin_id, "OnUnload",
            [&]() { plugin->instance->OnUnload(*ctx_it->second); });
    }

    spdlog::info("PluginManager: Unloading plugin {}", plugin_id);
    contexts_.erase(plugin_id);

    // Modules of its trainable nodes may still live in a model (a training
    // run, a trained model kept for export). Their code is in this library:
    // hand it to the lease, which frees it with the last such module.
    const auto lease_it = extension_leases_.find(plugin_id);
    if (lease_it != extension_leases_.end()) {
        if (lease_it->second.use_count() > 1) {
            spdlog::info("PluginManager: {} stays loaded until the {} module(s) made by it are released",
                         plugin_id, lease_it->second.use_count() - 1);
        }
        lease_it->second->parked = std::move(it->second);
        extension_leases_.erase(lease_it);  // frees the library now when nothing holds it
    }
    plugins_.erase(it);
}

void PluginManager::UnloadAll() {
    auto order = ResolveLoadOrder();
    std::reverse(order.begin(), order.end());

    for (const auto& id : order) {
        UnloadPlugin(id);
    }
}

bool PluginManager::EnablePlugin(const std::string& plugin_id) {
    std::lock_guard lock(mutex_);

    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) return false;

    auto& plugin = it->second;
    if (plugin->state == PluginState::Disabled) {
        plugin->state = PluginState::Loaded;
        // Re-initialize will be done by caller
        return true;
    }
    return false;
}

void PluginManager::DisablePlugin(const std::string& plugin_id) {
    ShutdownPlugin(plugin_id);

    std::lock_guard lock(mutex_);
    auto it = plugins_.find(plugin_id);
    if (it != plugins_.end()) {
        it->second->state = PluginState::Disabled;
        spdlog::info("PluginManager: Plugin {} disabled", plugin_id);
    }
}

// ============================================================================
// Querying
// ============================================================================

IPlugin* PluginManager::GetPlugin(const std::string& plugin_id) const {
    std::lock_guard lock(mutex_);
    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) return nullptr;
    return it->second->instance;
}

LoadedPlugin* PluginManager::GetLoadedPlugin(const std::string& plugin_id) const {
    std::lock_guard lock(mutex_);
    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) return nullptr;
    return it->second.get();
}

std::vector<const LoadedPlugin*> PluginManager::GetAllPlugins() const {
    std::lock_guard lock(mutex_);
    std::vector<const LoadedPlugin*> result;
    result.reserve(plugins_.size());
    for (const auto& [id, plugin] : plugins_) {
        result.push_back(plugin.get());
    }
    return result;
}

std::vector<std::string> PluginManager::GetPluginIds() const {
    std::lock_guard lock(mutex_);
    std::vector<std::string> ids;
    ids.reserve(plugins_.size());
    for (const auto& [id, _] : plugins_) {
        ids.push_back(id);
    }
    return ids;
}

size_t PluginManager::GetPluginCount() const {
    std::lock_guard lock(mutex_);
    return plugins_.size();
}

PluginState PluginManager::GetPluginState(const std::string& plugin_id) const {
    std::lock_guard lock(mutex_);
    auto it = plugins_.find(plugin_id);
    if (it == plugins_.end()) return PluginState::Unloaded;
    return it->second->state;
}

void PluginManager::SetPluginState(const std::string& plugin_id, PluginState state) {
    std::lock_guard lock(mutex_);
    auto it = plugins_.find(plugin_id);
    if (it != plugins_.end()) {
        it->second->state = state;
    }
}

PluginContext* PluginManager::GetContext(const std::string& plugin_id) const {
    std::lock_guard lock(mutex_);
    auto it = contexts_.find(plugin_id);
    if (it == contexts_.end()) return nullptr;
    return it->second.get();
}

void PluginManager::SetAssistantContextSnapshotForAll(
    const AssistantContextSnapshot& snapshot) {
    std::lock_guard lock(mutex_);
    for (auto& [id, context] : contexts_) {
        if (context) {
            context->SetAssistantContextSnapshot(snapshot);
        }
    }
}

AssistantCommandResponse PluginManager::RunAssistantCommand(
    const AssistantCommandRequest& request) {
    std::lock_guard assistant_lock(assistant_command_mutex_);

    IAssistantProvider* provider = nullptr;
    {
        std::lock_guard lock(mutex_);
        for (const auto& [plugin_id, plugin] : plugins_) {
            if (!plugin || !plugin->instance) {
                continue;
            }
            if (plugin->state != PluginState::Initialized &&
                plugin->state != PluginState::Active) {
                continue;
            }
            provider = static_cast<IAssistantProvider*>(
                plugin->instance->QueryInterface("IAssistantProvider"));
            if (provider) {
                break;
            }
        }
    }

    if (!provider) {
        AssistantCommandResponse response;
        response.handled = false;
        response.success = false;
        response.error = "No assistant provider plugin is loaded.";
        return response;
    }

    auto response = provider->RunAssistantCommand(request);
    response.handled = true;
    return response;
}

// ============================================================================
// Dependency Resolution (Kahn's topological sort)
// ============================================================================

std::vector<std::string> PluginManager::ResolveLoadOrder() const {
    std::lock_guard lock(mutex_);

    // Build dependency graph
    std::unordered_map<std::string, std::vector<std::string>> graph;
    // Snapshot of loaded plugin IDs for filtering
    std::set<std::string> loaded_ids;

    for (const auto& [id, plugin] : plugins_) {
        loaded_ids.insert(id);
        if (graph.find(id) == graph.end()) {
            graph[id] = {};
        }

        for (const auto& dep : plugin->manifest.dependencies) {
            // Only add dependency edges for plugins that are actually loaded
            // A missing one is reported when the plugin starts.
            if (plugins_.count(dep.plugin_id)) {
                graph[id].push_back(dep.plugin_id);
            }
            if (graph.find(dep.plugin_id) == graph.end()) {
                graph[dep.plugin_id] = {};
            }
        }
    }

    return TopologicalSortInternal(graph, loaded_ids);
}

std::vector<std::string> PluginManager::TopologicalSortInternal(
    const std::unordered_map<std::string, std::vector<std::string>>& graph,
    const std::set<std::string>& loaded_ids
) const {
    // Build reverse graph: edge = "is depended upon by"
    // In our graph, edges point from plugin -> its dependencies.
    // For topological order, we want dependencies loaded FIRST.
    std::unordered_map<std::string, std::vector<std::string>> reverse_graph;
    std::unordered_map<std::string, int> reverse_in_degree;

    for (const auto& [node, _] : graph) {
        reverse_graph[node] = {};
        reverse_in_degree[node] = 0;
    }

    for (const auto& [node, deps] : graph) {
        reverse_in_degree[node] = static_cast<int>(deps.size());
        for (const auto& dep : deps) {
            reverse_graph[dep].push_back(node);
        }
    }

    // Kahn's algorithm
    std::queue<std::string> ready;
    for (const auto& [node, deg] : reverse_in_degree) {
        if (deg == 0) {
            ready.push(node);
        }
    }

    std::vector<std::string> order;
    while (!ready.empty()) {
        auto current = ready.front();
        ready.pop();

        // Only include if actually loaded
        if (loaded_ids.count(current)) {
            order.push_back(current);
        }

        for (const auto& dependent : reverse_graph[current]) {
            reverse_in_degree[dependent]--;
            if (reverse_in_degree[dependent] == 0) {
                ready.push(dependent);
            }
        }
    }

    // Check for circular dependencies
    if (order.size() < loaded_ids.size()) {
        spdlog::error("PluginManager: Circular dependency detected! Ordered {} of {} plugins",
                     order.size(), loaded_ids.size());
    }

    return order;
}

// ============================================================================
// Security — Permission Dialog Rendering
// ============================================================================

bool PluginManager::IsAwaitingPermission(const std::string& plugin_id) const {
    return permission_requests_.IsPendingFor(plugin_id);
}

} // namespace cyxwiz::plugin
