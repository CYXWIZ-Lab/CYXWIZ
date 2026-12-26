// state_manager.h - Observable state with observer pattern for reactive UI
#pragma once

#include <vector>
#include <string>
#include <mutex>
#include <chrono>
#include <atomic>
#include <unordered_map>

namespace cyxwiz::servernode::core {

// Forward declarations
struct SystemMetrics;

// Deployment state for UI display
struct DeploymentState {
    std::string id;
    std::string model_id;
    std::string model_name;
    std::string format;  // "GGUF", "ONNX", "PyTorch"
    std::string status;  // "Loading", "Running", "Stopped", "Failed"
    std::string endpoint;
    int port = 0;
    uint64_t request_count = 0;
    double avg_latency_ms = 0.0;
    size_t memory_usage = 0;
    std::chrono::system_clock::time_point started_at;
};

// Per-GPU metrics
struct GPUMetrics {
    int device_id = 0;
    std::string name;
    std::string vendor;  // "NVIDIA", "Intel", "AMD"
    float usage_3d = 0.0f;      // 3D/Compute engine utilization (0-1)
    float usage_copy = 0.0f;    // Copy engine utilization (0-1)
    float usage_video_decode = 0.0f;  // Video decode engine (0-1)
    float usage_video_encode = 0.0f;  // Video encode engine (0-1)
    float memory_usage = 0.0f;  // VRAM usage (0-1)
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
    float temperature_celsius = 0.0f;
    float power_watts = 0.0f;
    bool is_nvidia = false;  // NVML available
};

// System metrics for UI display
struct SystemMetrics {
    float cpu_usage = 0.0f;
    float gpu_usage = 0.0f;         // Primary GPU usage (for backward compat)
    float ram_usage = 0.0f;
    float vram_usage = 0.0f;        // Primary GPU VRAM (for backward compat)
    float network_in_mbps = 0.0f;
    float network_out_mbps = 0.0f;
    float temperature_celsius = 0.0f;  // Primary GPU temp
    float power_watts = 0.0f;          // Primary GPU power
    size_t ram_used_bytes = 0;
    size_t ram_total_bytes = 0;
    size_t vram_used_bytes = 0;        // Primary GPU VRAM
    size_t vram_total_bytes = 0;       // Primary GPU VRAM

    // Per-GPU metrics
    std::vector<GPUMetrics> gpus;
    int gpu_count = 0;
};

// Earnings info
struct EarningsInfo {
    double training_earnings = 0.0;
    double inference_earnings = 0.0;
    double total_earnings = 0.0;
    double usd_equivalent = 0.0;
};

// Connection status
enum class ConnectionStatus {
    Disconnected,
    Connecting,
    Connected,
    Reconnecting,
    Error
};

// Observer interface
class StateObserver {
public:
    virtual ~StateObserver() = default;
    virtual void OnDeploymentsChanged() {}
    virtual void OnMetricsUpdated() {}
    virtual void OnConnectionStatusChanged() {}
    virtual void OnEarningsChanged() {}
};

// State manager singleton
class StateManager {
public:
    StateManager();
    ~StateManager() = default;

    // Observer management
    void AddObserver(StateObserver* observer);
    void RemoveObserver(StateObserver* observer);

    // State getters (thread-safe, returns copies)
    std::vector<DeploymentState> GetDeployments() const;
    SystemMetrics GetMetrics() const;
    EarningsInfo GetEarningsToday() const;
    EarningsInfo GetEarningsThisWeek() const;
    EarningsInfo GetEarningsThisMonth() const;
    ConnectionStatus GetConnectionStatus() const;

    // State setters (trigger observer notifications)
    void UpdateDeployments(const std::vector<DeploymentState>& deployments);
    void UpdateDeployment(const DeploymentState& deployment);
    void RemoveDeployment(const std::string& deployment_id);

    void UpdateMetrics(const SystemMetrics& metrics);
    void UpdateConnectionStatus(ConnectionStatus status);
    void UpdateEarnings(const EarningsInfo& today, const EarningsInfo& week, const EarningsInfo& month);

private:
    void NotifyDeploymentsChanged();
    void NotifyMetricsUpdated();
    void NotifyConnectionStatusChanged();
    void NotifyEarningsChanged();

    // Thread safety
    mutable std::mutex mutex_;
    std::vector<StateObserver*> observers_;

    // Cached state
    std::vector<DeploymentState> deployments_;
    SystemMetrics metrics_;
    EarningsInfo earnings_today_;
    EarningsInfo earnings_week_;
    EarningsInfo earnings_month_;
    ConnectionStatus connection_status_ = ConnectionStatus::Disconnected;
};

} // namespace cyxwiz::servernode::core
