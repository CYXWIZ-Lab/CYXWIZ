// config_manager.cpp - YAML configuration implementation
#include "core/config_manager.h"
#include "core/cloud_gateway_address.h"
#include "core/log_level.h"
#include "core/secret_file.h"
#include "common/server_address.h"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <set>
#include <type_traits>
#include <spdlog/fmt/std.h>
#include <spdlog/spdlog.h>

namespace cyxwiz::servernode::core {

namespace {

// Every key of server_config.yaml, once: what is read is what is saved, and a key
// that is not here does nothing, which the log then says. `visit` gets the
// section, the key and the setting, section by section.
template <class Visit, class Config>
void ForEachSetting(Visit&& visit, Config& c) {
    visit("node", "name", c.node_name);
    visit("node", "region", c.region);

    visit("network", "cyxwiz_server", c.cyxwiz_server);
    visit("network", "server_ca_file", c.server_ca_file);
    visit("network", "central_server", c.central_server);
    visit("network", "auth_api_url", c.auth_api_url);
    visit("network", "cloud_gateway", c.cloud_gateway);
    visit("network", "ipc_address", c.ipc_address);
    visit("network", "p2p_address", c.p2p_address);
    visit("network", "deployment_address", c.deployment_address);
    visit("network", "inference_address", c.inference_address);
    visit("network", "http_api_address", c.http_api_address);
    visit("network", "http_api_port", c.http_api_port);

    visit("training", "enabled", c.training_enabled);
    visit("training", "max_concurrent_jobs", c.max_concurrent_jobs);
    visit("training", "offered_while_in_use", c.offered_while_in_use);

    visit("jobs", "closed_in", c.jobs_closed_in);
    visit("jobs", "memory_mb", c.jobs_memory_mb);
    visit("jobs", "disk_gb", c.jobs_disk_gb);

    visit("deployment", "enabled", c.deployment_enabled);
    visit("deployment", "memory_for_models_mb", c.memory_for_models_mb);
    visit("deployment", "again_after_restart", c.serve_models_again);

    visit("logging", "level", c.log_level);
    visit("logging", "file", c.log_file);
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
            if (key == "network.p2p_secret" || key == "network.p2p_secret_file") {
                spdlog::warn("{}: {} is no longer used; take it out, and delete the secret. The node gets what it "
                             "checks tickets with from the central server", path, key);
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

bool ConfigManager::LoadConfig(const std::string& path, NodeConfig& config, std::string* why) {
    return Read(path, config, true, why);
}

bool ConfigManager::Read(const std::string& path, NodeConfig& config, bool first_read, std::string* why) {
    const auto unreadable = [&](const char* what, const std::exception& e) {
        if (why) *why = e.what();
        else spdlog::error("{}: {}", what, e.what());
        config = GetDefaultConfig();
        return false;
    };
    try {
        if (!std::filesystem::exists(path)) {
            spdlog::warn("Config file not found: {}, using defaults", std::filesystem::path(path));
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
        // The libraries of a graphics card alone take 700 MB
        constexpr int kLeastMemoryMb = 1024;
        if (config.jobs_memory_mb != 0 && config.jobs_memory_mb < kLeastMemoryMb) {
            if (first_read) {
                spdlog::warn("jobs.memory_mb: {} is not {} or more, or 0 for half of this computer's memory; using {}",
                             config.jobs_memory_mb, kLeastMemoryMb, standard.jobs_memory_mb);
            }
            config.jobs_memory_mb = standard.jobs_memory_mb;
        }
        if (config.jobs_disk_gb < 1) {
            if (first_read) {
                spdlog::warn("jobs.disk_gb: {} is not 1 or more; using {}", config.jobs_disk_gb, standard.jobs_disk_gb);
            }
            config.jobs_disk_gb = standard.jobs_disk_gb;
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

        spdlog::info("Config loaded from: {}", std::filesystem::path(path));
        return true;

    } catch (const YAML::Exception& e) {
        return unreadable("Failed to parse config file", e);
    } catch (const std::exception& e) {
        return unreadable("Failed to load config", e);
    }
}

bool ConfigManager::SaveConfig(const NodeConfig& config, const std::string& path) {
    try {
        YAML::Emitter out;
        out << YAML::BeginMap;
        std::string open;
        ForEachSetting([&](const char* section, const char* key, const auto& setting) {
            if (open != section) {
                if (!open.empty()) out << YAML::EndMap;
                out << YAML::Key << section << YAML::Value << YAML::BeginMap;
                open = section;
            }
            out << YAML::Key << key << YAML::Value << setting;
        }, config);
        out << YAML::EndMap << YAML::EndMap;

        if (const auto error = RewriteFile(path, std::string(out.c_str()) + '\n'); !error.empty()) {
            spdlog::error("Failed to save config: {} could not be written: {}", std::filesystem::path(path), error);
            return false;
        }

        spdlog::info("Config saved to: {}", std::filesystem::path(path));
        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to save config: {}", e.what());
        return false;
    }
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

std::string NodeConfig::CloudGatewayAddress() const {
    return cyxwiz::core::ResolveCloudGatewayAddress(cloud_gateway, CentralAddress());
}

std::string NodeConfig::AuthApiUrl() const {
    if (!cyxwiz_server.empty()) {
        const auto e = cyxwiz::protocol::ResolveServerAddress(cyxwiz_server);
        if (e.error.empty()) return e.api_base_url;
    }
    return auth_api_url;
}

}  // namespace cyxwiz::servernode::core
