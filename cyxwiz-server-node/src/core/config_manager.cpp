// config_manager.cpp - YAML configuration implementation
#include "core/config_manager.h"
#include "core/log_level.h"
#include "common/server_address.h"
#include <yaml-cpp/yaml.h>
#include <fstream>
#include <filesystem>
#include <set>
#include <type_traits>
#include <spdlog/spdlog.h>

namespace cyxwiz::servernode::core {

namespace {

// Every key of server_config.yaml, once: what is read is what is saved, and a key
// that is not here does nothing, which the log then says. `visit` gets the
// section, the key and the setting of each of `c`, section by section.
template <class Visit, class... Config>
void ForEachSetting(Visit&& visit, Config&... c) {
    visit("node", "name", c.node_name...);
    visit("node", "region", c.region...);

    visit("network", "cyxwiz_server", c.cyxwiz_server...);
    visit("network", "server_ca_file", c.server_ca_file...);
    visit("network", "central_server", c.central_server...);
    visit("network", "auth_api_url", c.auth_api_url...);
    visit("network", "ipc_address", c.ipc_address...);
    visit("network", "p2p_address", c.p2p_address...);
    visit("network", "node_service_address", c.node_service_address...);
    visit("network", "deployment_address", c.deployment_address...);
    visit("network", "inference_address", c.inference_address...);
    visit("network", "http_api_address", c.http_api_address...);
    visit("network", "http_api_port", c.http_api_port...);
    visit("network", "enable_tls", c.enable_tls...);
    visit("network", "cert_path", c.cert_path...);
    visit("network", "key_path", c.key_path...);
    visit("network", "ca_path", c.ca_path...);
    visit("network", "p2p_secret_file", c.p2p_secret_file...);

    visit("training", "enabled", c.training_enabled...);
    visit("training", "max_concurrent_jobs", c.max_concurrent_jobs...);

    visit("deployment", "enabled", c.deployment_enabled...);
    visit("deployment", "models_directory", c.models_directory...);

    visit("logging", "level", c.log_level...);
    visit("logging", "file", c.log_file...);
}

// Says which keys of the file do nothing: a misspelt one, or one of an older version.
void WarnAboutUnknownKeys(const YAML::Node& yaml, const std::string& path) {
    std::set<std::string> known;
    NodeConfig any;
    ForEachSetting([&](const char* section, const char* key, auto&) {
        known.insert(std::string(section) + "." + key);
    }, any);
    for (const auto& section : yaml) {
        const auto name = section.first.as<std::string>();
        if (!section.second.IsMap()) continue;
        for (const auto& entry : section.second) {
            const auto key = name + "." + entry.first.as<std::string>();
            if (known.count(key)) continue;
            if (key == "network.p2p_secret") {
                if (entry.second.IsScalar() && !entry.second.Scalar().empty()) {
                    spdlog::error("{}: network.p2p_secret is not read; put the secret in a file kept to its owner "
                                  "and set network.p2p_secret_file to it", path);
                }
            } else {
                spdlog::warn("{}: {} is not a setting of this node; it does nothing", path, key);
            }
        }
    }
}

}  // namespace

ConfigManager::ConfigManager() {
    cached_config_ = GetDefaultConfig();
    spdlog::debug("ConfigManager created");
}

NodeConfig ConfigManager::GetConfig() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cached_config_;
}

bool ConfigManager::Load(const std::string& path) {
    NodeConfig config = GetDefaultConfig();
    const bool read = LoadConfig(path, config);
    std::lock_guard<std::mutex> lock(mutex_);
    cached_config_ = config;
    path_ = path;
    return read;
}

bool ConfigManager::Update(const std::function<void(NodeConfig&)>& change) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (path_.empty()) path_ = FindConfigFile();
    NodeConfig config = GetDefaultConfig();
    // A file that cannot be read is not replaced by the defaults.
    if (!Read(path_, config, false)) return false;
    change(config);
    if (!SaveConfig(config, path_)) return false;
    cached_config_ = config;
    return true;
}

bool ConfigManager::LoadConfig(const std::string& path, NodeConfig& config) { return Read(path, config, true); }

bool ConfigManager::Read(const std::string& path, NodeConfig& config, bool first_read) {
    try {
        if (!std::filesystem::exists(path)) {
            spdlog::warn("Config file not found: {}, using defaults", path);
            config = GetDefaultConfig();
            return true;
        }

        const YAML::Node yaml = YAML::LoadFile(path);
        ForEachSetting([&](const char* section, const char* key, auto& setting) {
            const YAML::Node values = yaml[section];
            if (!values || !values.IsMap()) return;
            const YAML::Node value = values[key];
            if (value && !value.IsNull()) setting = value.as<std::decay_t<decltype(setting)>>();
        }, config);
        // A value that cannot be: said once, and the default holds
        const NodeConfig standard = GetDefaultConfig();
        if (config.max_concurrent_jobs < 1) {
            if (first_read) {
                spdlog::warn("training.max_concurrent_jobs: {} is not 1 or more; using {}", config.max_concurrent_jobs,
                             standard.max_concurrent_jobs);
            }
            config.max_concurrent_jobs = standard.max_concurrent_jobs;
        }
        if (!IsLogLevel(config.log_level)) {
            if (first_read) {
                spdlog::warn("logging.level: \"{}\" is not trace, debug, info, warn, error or off; using {}",
                             config.log_level, standard.log_level);
            }
            config.log_level = standard.log_level;
        }
        if (first_read) WarnAboutUnknownKeys(yaml, path);

        // Every connection to the server verifies it with this CA from now on
        cyxwiz::protocol::SetServerCaFile(config.server_ca_file);
        if (const std::string ca_error = cyxwiz::protocol::ServerCaError(); !ca_error.empty()) {
            spdlog::warn("network.server_ca_file: {}; connections to an https:// server will fail until it is fixed",
                         ca_error);
        }

        spdlog::info("Config loaded from: {}", path);
        return true;

    } catch (const YAML::Exception& e) {
        spdlog::error("Failed to parse config file: {}", e.what());
        config = GetDefaultConfig();
        return false;
    } catch (const std::exception& e) {
        spdlog::error("Failed to load config: {}", e.what());
        config = GetDefaultConfig();
        return false;
    }
}

bool ConfigManager::SaveConfig(const NodeConfig& config, const std::string& path) {
    try {
        // Create parent directories if needed
        std::filesystem::path file_path(path);
        if (file_path.has_parent_path()) {
            std::filesystem::create_directories(file_path.parent_path());
        }

        YAML::Emitter out;
        out << YAML::BeginMap;
        std::string open;
        NodeConfig saved = config;
        ForEachSetting([&](const char* section, const char* key, const auto& setting) {
            if (open != section) {
                if (!open.empty()) out << YAML::EndMap;
                out << YAML::Key << section << YAML::Value << YAML::BeginMap;
                open = section;
            }
            out << YAML::Key << key << YAML::Value << setting;
        }, saved);
        out << YAML::EndMap << YAML::EndMap;

        std::ofstream file(path);
        file << out.c_str() << '\n';
        file.close();
        if (!file) {
            spdlog::error("Failed to save config: {} could not be written", path);
            return false;
        }

        spdlog::info("Config saved to: {}", path);
        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to save config: {}", e.what());
        return false;
    }
}

void ConfigManager::CopyChanges(const NodeConfig& before, const NodeConfig& after, NodeConfig& into) {
    ForEachSetting([](const char*, const char*, const auto& was, const auto& is, auto& setting) {
        if (was != is) setting = is;
    }, before, after, into);
}

NodeConfig ConfigManager::GetDefaultConfig() {
    return NodeConfig{};
}

std::string ConfigManager::FindConfigFile() {
    // Check in order of priority
    std::vector<std::string> paths = {
        "./config/server_config.yaml",
        "./server_config.yaml",
        "../config/server_config.yaml",
#ifdef _WIN32
        std::string(getenv("APPDATA") ? getenv("APPDATA") : "") + "/CyxWiz/server_config.yaml",
#else
        std::string(getenv("HOME") ? getenv("HOME") : "") + "/.config/cyxwiz/server_config.yaml",
#endif
    };

    for (const auto& path : paths) {
        if (!path.empty() && std::filesystem::exists(path)) {
            return path;
        }
    }

    return "./config/server_config.yaml";  // Default location
}

} // namespace cyxwiz::servernode::core

namespace cyxwiz::servernode::core {

std::string NodeConfig::CentralAddress() const {
    if (!cyxwiz_server.empty()) {
        const auto e = cyxwiz::protocol::ResolveServerAddress(cyxwiz_server);
        if (e.error.empty()) return e.central;
    }
    return central_server;
}

std::string NodeConfig::AuthApiUrl() const {
    if (!cyxwiz_server.empty()) {
        const auto e = cyxwiz::protocol::ResolveServerAddress(cyxwiz_server);
        if (e.error.empty()) return e.api_base_url;
    }
    return auth_api_url;
}

}  // namespace cyxwiz::servernode::core
