// metrics_collector.h - System metrics collection (CPU, GPU, RAM, Network)
#pragma once

#include "core/system_metrics.h"
#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>

namespace cyxwiz::servernode::core {

class MetricsCollector {
public:
    MetricsCollector();
    ~MetricsCollector();

    // Start/stop background collection
    void StartCollection(int interval_ms = 1000);
    void StopCollection();
    bool IsCollecting() const { return running_.load(); }

    // Get current snapshot
    SystemMetrics GetCurrentMetrics() const;

    // Set collection interval
    void SetInterval(int interval_ms);

    // Multi-GPU support
    int GetGPUCount() const { return nvml_device_count_; }
    std::vector<GPUMetrics> GetPerGPUMetrics();

private:
    void CollectionLoop();
    void CollectAllGPUMetrics(SystemMetrics& metrics);

    // Platform-specific collection
    float CollectCPUUsage();
    float CollectGPUUsage();
    size_t CollectRAMUsed();
    size_t CollectRAMTotal();
    size_t CollectVRAMUsed();
    size_t CollectVRAMTotal();
    float CollectNetworkIn();
    float CollectNetworkOut();
    float CollectTemperature();
    float CollectPowerUsage();

    // macOS GPU utilization monitoring
#ifdef __APPLE__
    float GetMacOSGPUUtilization(int device_id);
#endif

    std::thread collection_thread_;
    std::atomic<bool> running_{false};
    std::atomic<int> interval_ms_{1000};

    mutable std::mutex mutex_;
    SystemMetrics current_metrics_;

    // For calculating rates
    std::chrono::steady_clock::time_point last_sample_time_;
    uint64_t last_net_bytes_in_ = 0;
    uint64_t last_net_bytes_out_ = 0;

#ifdef _WIN32
    // Windows-specific handles
    void* cpu_query_ = nullptr;
    void* cpu_counter_ = nullptr;
#else
    // Linux-specific state
    long last_cpu_idle_ = 0;
    long last_cpu_total_ = 0;
#endif

    // NVML for GPU metrics (NVIDIA only)
    bool nvml_initialized_ = false;
    std::vector<void*> nvml_devices_;  // nvmlDevice_t handles for all NVIDIA GPUs
    std::vector<std::string> nvml_device_names_;  // Device names
    int nvml_device_count_ = 0;
    int nvidia_gpu_count_ = 0;  // Number of NVIDIA GPUs

    // ADL for GPU metrics (AMD only)
    bool adl_initialized_ = false;
    int amd_gpu_count_ = 0;  // Number of AMD GPUs
};

} // namespace cyxwiz::servernode::core
