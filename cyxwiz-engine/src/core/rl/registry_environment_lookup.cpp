#include "registry_environment_lookup.h"

#include "../../plugin/registries/plugin_environment_registry.h"
#include "../rl_graph_compile.h"

#include <map>
#include <string>

namespace cyxwiz::rl {

void UseRegistryEnvironments() {
    SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>& settings,
                              plugin::PluginEnvironmentInfo& info, std::string& error) {
        auto& registry = plugin::PluginEnvironmentRegistry::Instance();
        plugin::PluginEnvironmentRegistry::Environment environment;
        if (!registry.Find(key, environment)) return false;
        // As the node's settings make it (an extra observation switched on)
        if (!registry.Describe(key, settings, environment, error)) return false;
        info = environment.info;
        return true;
    });
    // An environment that takes its task from the graph's task nodes says so
    // where it is listed
    SetRLTaskSettingLookup([](const std::string& key) {
        plugin::PluginEnvironmentRegistry::Environment environment;
        return plugin::PluginEnvironmentRegistry::Instance().Find(key, environment) ? environment.info.task_setting
                                                                                  : std::string();
    });
}

}  // namespace cyxwiz::rl
