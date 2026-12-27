// backend_manager.h - Singleton service container for server node
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <mutex>

// Forward declarations
namespace cyxwiz::servernode::api {
    class APIKeyManager;
}

namespace cyxwiz::servernode::core {

class MetricsCollector;
class StateManager;
class ConfigManager;

struct NodeConfig {
    // Node identity. The central server gives the id; it is kept in
    // node_registration.json, not in the settings file.
    std::string node_id;
    std::string node_name;  // empty: "CyxWiz-Node-" and the start of the id
    std::string region;     // empty: listed as "unknown"

    // Network - Server addresses. `cyxwiz_server` is the one server address
    // (TOFIX168: https://HOST front door with TLS, http://HOST:PORT without,
    // a bare HOST the three services on their own ports); when set it
    // decides central and sign-in, and the two keys below apply only when it
    // is empty. Read them through CentralAddress() and AuthApiUrl().
    std::string cyxwiz_server;
    // The server's private CA (a PEM file, a test server's ca.crt) for an
    // https:// server whose certificate no public authority signed; empty =
    // the system's trusted roots (TOFIX192 T1c).
    std::string server_ca_file;
    std::string central_server = "localhost:50051";
    std::string auth_api_url = "http://127.0.0.1:3002/api";
    std::string CentralAddress() const;
    std::string AuthApiUrl() const;
    std::string ipc_address = "localhost:50054";
    std::string p2p_address = "0.0.0.0:50052";
    std::string node_service_address = "0.0.0.0:50055";
    // These answer anyone who reaches them, so by default only this machine.
    std::string deployment_address = "127.0.0.1:50056";
    std::string inference_address = "127.0.0.1:50057";
    std::string http_api_address = "127.0.0.1";
    int http_api_port = 8082;
    bool enable_tls = false;
    std::string cert_path;
    std::string key_path;
    std::string ca_path;

    // P2P Authentication
    // File holding the secret that validates the Engine's P2P tokens; it must
    // match Central Server's jwt.p2p_secret. A relative path is relative to
    // the config file's folder. The secret itself never sits in the config.
    std::string p2p_secret_file;

    // Training
    bool training_enabled = true;
    int max_concurrent_jobs = 2;

    // Deployment: off opens none of the model services (deployment, inference,
    // HTTP API)
    bool deployment_enabled = true;
    std::string models_directory = "./models";

    // Logging
    std::string log_level = "info";
    std::string log_file;  // empty: server-node.log in the node's own folder (core/node_log.h)
};

class BackendManager {
public:
    static BackendManager& Instance();

    // Delete copy/move
    BackendManager(const BackendManager&) = delete;
    BackendManager& operator=(const BackendManager&) = delete;
    BackendManager(BackendManager&&) = delete;
    BackendManager& operator=(BackendManager&&) = delete;

    // Lifecycle
    bool Initialize(const NodeConfig& config);
    void Shutdown();
    bool IsInitialized() const { return initialized_; }

    // Service access
    MetricsCollector* GetMetricsCollector();
    StateManager* GetStateManager();
    ConfigManager* GetConfigManager();
    api::APIKeyManager* GetAPIKeyManager();

    // Configuration
    const NodeConfig& GetConfig() const { return config_; }
    // Applies `change` to the settings and to their file. False when the file
    // could not be read or written: the change then holds for this run only.
    bool UpdateConfig(const std::function<void(NodeConfig&)>& change);

private:
    BackendManager() = default;
    ~BackendManager();

    bool initialized_ = false;
    NodeConfig config_;

    // Services
    std::shared_ptr<MetricsCollector> metrics_collector_;
    std::shared_ptr<StateManager> state_manager_;
    std::shared_ptr<ConfigManager> config_manager_;
    std::shared_ptr<api::APIKeyManager> api_key_manager_;

    mutable std::mutex mutex_;
};

} // namespace cyxwiz::servernode::core
