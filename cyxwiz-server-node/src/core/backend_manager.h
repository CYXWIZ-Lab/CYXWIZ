// backend_manager.h - Singleton service container for server node
#pragma once

#include <memory>
#include <string>
#include <mutex>

namespace cyxwiz::servernode::core {

class MetricsCollector;
class ConfigManager;

struct NodeConfig {
    // Node identity. The central server gives the id; the node keeps it in its
    // own file (node_memory.h), not in the settings file.
    std::string node_id;
    std::string node_name;  // empty: the central server makes one of the id it gives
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
    // The CyxCloud gateway that jobs' data comes from; empty: beside the central server
    std::string cloud_gateway;
    std::string CentralAddress() const;
    std::string CloudGatewayAddress() const;
    std::string AuthApiUrl() const;
    std::string ipc_address = "localhost:50054";
    std::string p2p_address = "0.0.0.0:50052";
    // These answer anyone who reaches them, so by default only this machine.
    std::string deployment_address = "127.0.0.1:50056";
    std::string inference_address = "127.0.0.1:50057";
    std::string http_api_address = "127.0.0.1";
    int http_api_port = 8082;

    // Training
    bool training_enabled = true;
    int max_concurrent_jobs = 2;
    bool offered_while_in_use = false;  // also while the owner's own programs keep the lent card busy

    // What the program of a job may do here, on Windows and Linux (core/closed_in.h)
    bool jobs_closed_in = true;
    int jobs_memory_mb = 0;  // that it may take; 0: half of this computer's
    int jobs_disk_gb = 50;   // that it may write

    // Models for the owner's own programs: off opens none of the model services
    // (deployment, inference, HTTP API)
    bool deployment_enabled = true;
    int memory_for_models_mb = 0;  // that they may take together; 0: a quarter of what is lent
    bool serve_models_again = true;  // after a restart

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
    ConfigManager* GetConfigManager();

    // The settings that this program runs with
    const NodeConfig& GetConfig() const { return config_; }

private:
    BackendManager() = default;
    ~BackendManager();

    bool initialized_ = false;
    NodeConfig config_;

    // Services
    std::shared_ptr<MetricsCollector> metrics_collector_;
    std::shared_ptr<ConfigManager> config_manager_;

    mutable std::mutex mutex_;
};

} // namespace cyxwiz::servernode::core
