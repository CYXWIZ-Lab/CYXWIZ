// daemon_client.h - Client for connecting GUI/TUI to daemon via gRPC
#pragma once

#include "core/node_jobs.h"
#include "core/node_status.h"

#include <grpcpp/grpcpp.h>
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <atomic>
#include <thread>
#include <mutex>

namespace cyxwiz::servernode::ipc {

// Per-GPU metrics matching GPUMetrics proto message
struct GPUInfo {
    int device_id = 0;
    std::string name;
    std::string vendor;  // "NVIDIA", "Intel", "AMD"
    float usage_3d = 0.0f;
    float usage_copy = 0.0f;
    float usage_video_decode = 0.0f;
    float usage_video_encode = 0.0f;
    float memory_usage = 0.0f;
    uint64_t vram_used = 0;
    uint64_t vram_total = 0;
    float temperature = 0.0f;
    float power_watts = 0.0f;
    bool is_nvidia = false;
};

// Data structures matching daemon.proto (avoids exposing protobuf in headers)
struct SystemMetrics {
    float cpu_usage = 0.0f;
    float gpu_usage = 0.0f;
    float ram_usage = 0.0f;
    float vram_usage = 0.0f;
    uint64_t ram_total = 0;
    uint64_t ram_used = 0;
    uint64_t vram_total = 0;
    uint64_t vram_used = 0;
    float network_rx_mbps = 0.0f;
    float network_tx_mbps = 0.0f;
    std::vector<GPUInfo> gpus;  // Per-GPU metrics
    int gpu_count = 0;
};

struct DaemonStatus {
    std::string node_id;
    std::string version;
    bool connected_to_central = false;  // it answered last time
    bool takes_part = false;            // the owner lends, also while it does not answer
    std::string central_server;         // the address the node uses
    bool auth_required = false;  // Token invalid/revoked - user needs to re-login
    int64_t uptime_seconds = 0;
    int active_jobs = 0;
    int active_deployments = 0;
    SystemMetrics metrics;
    std::string gpu_name;
    int gpu_count = 0;
    core::NodeStatus node;  // how the node is doing, in words; no title: it did not say
    bool machine_known = false;   // the owner's account lists this machine
    std::string machine_problem;  // why it does not yet
};

struct NodeConfig {
    std::string node_name;
    std::string central_server_address;
    std::string region;
    bool training_enabled = true;
    int max_concurrent_jobs = 2;
    std::string log_level = "info";
};

struct LogEntry {
    int64_t timestamp = 0;
    std::string level;
    std::string message;
    std::string source;
};

// Device Allocation for Central Server connection
enum class AllocDeviceType {
    Gpu = 0,
    Cpu = 1
};

enum class AllocPriority {
    Low = 0,
    Medium = 1,
    High = 2
};

struct DeviceAllocationInfo {
    AllocDeviceType device_type = AllocDeviceType::Gpu;
    int device_id = 0;
    std::string device_name;         // Device name (e.g., "NVIDIA GeForce GTX 1050 Ti")
    bool is_enabled = true;
    int vram_total_mb = 0;           // Total VRAM in MB (for GPU)
    int vram_allocation_mb = 0;      // Allocated VRAM in MB (for GPU)
    int cpu_cores_total = 0;         // For CPU
    int cpu_cores_allocation = 0;
    AllocPriority priority = AllocPriority::Medium;
};

struct SetAllocationsResult {
    bool success = false;
    std::string message;
    bool connected_to_central = false;
    std::string node_id;
};

struct DisconnectResult {
    bool success = false;
    std::string message;
};

// Callbacks for streaming updates
using MetricsCallback = std::function<void(const SystemMetrics&)>;
using JobUpdateCallback = std::function<void(const core::NodeJob& job)>;
using LogCallback = std::function<void(const LogEntry&)>;

// TLS connection settings for remote daemon connections
struct TLSConnectionSettings {
    bool enabled = false;              // Enable TLS encryption
    std::string ca_cert_path;          // Path to CA certificate (required for TLS)
    std::string client_cert_path;      // Path to client certificate (optional, for mTLS)
    std::string client_key_path;       // Path to client private key (optional, for mTLS)
    std::string target_name_override;  // Override server name for verification (optional)
    bool skip_verification = false;    // Skip server cert verification (development only!)
};

class DaemonClient {
public:
    DaemonClient();
    ~DaemonClient();

    // Connection management
    bool Connect(const std::string& address);

    // Connect with TLS settings (for remote secure connections)
    bool Connect(const std::string& address, const TLSConnectionSettings& tls_settings);

    void Disconnect();
    bool IsConnected() const { return connected_.load(); }
    bool IsTLSEnabled() const { return tls_enabled_.load(); }
    std::string GetAddress() const { return address_; }
    void SetTargetAddress(const std::string& address) { address_ = address; }

    // Async connection - returns immediately, connects in background
    void ConnectAsync(const std::string& address);
    
    // Test connection without fully connecting (for settings validation)
    static bool TestConnection(const std::string& address,
                               const TLSConnectionSettings& tls_settings,
                               std::string& error_message,
                               int timeout_seconds = 5);

    // Status & Metrics
    bool GetStatus(DaemonStatus& status);
    bool GetMetrics(SystemMetrics& metrics,
                    std::vector<float>& cpu_history,
                    std::vector<float>& gpu_history,
                    std::vector<float>& ram_history,
                    std::vector<float>& vram_history);
    void StartMetricsStream(MetricsCallback callback, int interval_ms = 1000);
    void StopMetricsStream();

    // Jobs
    bool ListJobs(std::vector<core::NodeJob>& jobs, bool include_completed = false);
    bool GetJob(const std::string& job_id, core::NodeJob& job);
    bool CancelJob(const std::string& job_id, std::string& error);
    void StartJobUpdatesStream(JobUpdateCallback callback);
    void StopJobUpdatesStream();

    // Configuration
    bool GetConfig(NodeConfig& config);
    bool SetConfig(const NodeConfig& config, bool& restart_required, std::string& error);

    // Logs
    bool GetLogs(std::vector<LogEntry>& entries, int limit = 100,
                 const std::string& level_filter = "");
    void StartLogStream(LogCallback callback, const std::string& level_filter = "");
    void StopLogStream();

    // Daemon Control
    bool Shutdown(bool graceful, std::string& error);
    bool Restart(std::string& error);

    // Resource Allocation & Central Server Connection
    // Hand the owner's new sign-in to the node, so a running node goes on under it.
    // refusal: the node's own words when it answered and said no; else unchanged
    bool SignIn(const std::string& jwt_token, std::string* refusal = nullptr);
    SetAllocationsResult SetAllocations(const std::vector<DeviceAllocationInfo>& allocations,
                                         const std::string& jwt_token);
    DisconnectResult DisconnectFromCentral();

    // Every device of the node's machine, with what is lent of it, or would be
    bool GetDevices(std::vector<DeviceAllocationInfo>& devices);

    // The node leaves the central server and forgets the sign-in
    bool SignOut();

private:
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<class DaemonServiceStub> stub_;
    std::string address_;
    std::atomic<bool> connected_{false};
    std::atomic<bool> tls_enabled_{false};
    TLSConnectionSettings tls_settings_;

    // Streaming threads
    std::thread metrics_stream_thread_;
    std::thread job_updates_thread_;
    std::shared_ptr<grpc::ClientContext> job_updates_context_;  // ends the reading
    std::thread log_stream_thread_;
    std::atomic<bool> metrics_streaming_{false};
    std::atomic<bool> job_updates_streaming_{false};
    std::atomic<bool> log_streaming_{false};

    std::mutex stream_mutex_;

    // Brings the connection back: a call that finds the daemon unreachable
    // marks the client disconnected, and while it is, this thread waits on the
    // same channel and marks it connected again once the daemon answers (a
    // restarted daemon, or one started after the GUI). The channel and stub
    // are kept, so no call can use a stub that was freed.
    void StartWatch();
    void StopWatch();
    std::thread watch_thread_;
    std::atomic<bool> watch_stop_{false};
};

} // namespace cyxwiz::servernode::ipc
