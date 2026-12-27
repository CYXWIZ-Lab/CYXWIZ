// config_manager.h - YAML configuration loading/saving
#pragma once

#include "core/backend_manager.h"
#include <functional>
#include <mutex>
#include <string>

namespace cyxwiz::servernode::core {

class ConfigManager {
public:
    ConfigManager();
    ~ConfigManager() = default;

    // Reads the settings file and keeps it: GetConfig() and Update() are about
    // this file from now on. A key the file leaves out has its default.
    bool Load(const std::string& path);
    NodeConfig GetConfig() const;

    // Changes the settings file: reads it again, so what another program changed
    // meanwhile (the window writes the same file) is kept, applies `change` and
    // saves. False, with nothing changed, when the file cannot be read or written.
    bool Update(const std::function<void(NodeConfig&)>& change);

    // `why`: gets what is wrong with a file that cannot be read, which else goes to the log
    static bool LoadConfig(const std::string& path, NodeConfig& config, std::string* why = nullptr);
    bool SaveConfig(const NodeConfig& config, const std::string& path);

    // Sets in `into` what differs between `before` and `after`: a window saves
    // what its user changed, not everything it showed.
    static void CopyChanges(const NodeConfig& before, const NodeConfig& after, NodeConfig& into);

    // Get default config
    static NodeConfig GetDefaultConfig();

    // Get config file path (checks multiple locations)
    static std::string FindConfigFile();

private:
    // first_read: also says what is wrong in the file
    static bool Read(const std::string& path, NodeConfig& config, bool first_read, std::string* why = nullptr);

    mutable std::mutex mutex_;  // guards the two below
    std::string path_;
    NodeConfig cached_config_;
};

} // namespace cyxwiz::servernode::core
