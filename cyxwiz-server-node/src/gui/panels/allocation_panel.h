// allocation_panel.h - Resource allocation panel for compute sharing
#pragma once

#include "gui/server_panel.h"
#include <vector>
#include <string>
#include <chrono>
#include <functional>
#include <future>

namespace cyxwiz::servernode::gui {

// Resource allocation for a single device
struct ResourceAllocation {
    enum class DeviceType { Cpu, Gpu };

    DeviceType device_type = DeviceType::Gpu;
    int device_id = 0;
    std::string device_name;

    bool is_enabled = false;          // Share this device?

    // GPU-specific (in MB)
    size_t vram_total_mb = 0;
    size_t vram_allocated_mb = 0;
    size_t vram_reserved_mb = 2048;   // Keep 2GB for system by default

    // CPU-specific
    int cores_total = 0;
    int cores_allocated = 0;
    int cores_reserved = 2;           // Keep 2 cores for system

    // Common settings
    int priority = 1;                 // 0=low, 1=normal, 2=high
    int max_power_percent = 100;
};

class AllocationPanel : public ServerPanel {
public:
    AllocationPanel();
    void Render() override;
    void Update() override;

    // Get current allocations for registration
    const std::vector<ResourceAllocation>& GetAllocations() const { return allocations_; }

    // Check if any resources are allocated
    bool HasAllocations() const;

    // Get total allocated resources for summary
    size_t GetTotalAllocatedVramMb() const;
    int GetTotalAllocatedCores() const;
    int GetEnabledGpuCount() const;

private:
    // Main sections
    void RenderHeader();
    void RenderGpuAllocations();
    void RenderCpuAllocation();
    void RenderSummary();
    void RenderActionButtons();

    // Individual device allocation
    void RenderGpuAllocationCard(int index, ResourceAllocation& alloc);
    void RenderCpuAllocationCard(ResourceAllocation& alloc);

    // Helpers
    void RefreshDeviceList();
    bool LoadAllocations();  // false: the node did not say
    void ApplyAllocations();
    void DisconnectFromCentral();
    std::string FormatMB(size_t mb) const;

    // Apply and Disconnect wait on the daemon, which waits on Central
    // Server and the web API: they run off the UI thread so the window keeps
    // drawing, and the status line shows the call in progress.
    struct CentralCallOutcome {
        enum class Kind { Apply, Disconnect };
        Kind kind = Kind::Apply;
        bool success = false;
        bool connected = false;
        std::string node_id;
        std::string message;
    };
    void StartCentralCall(std::string label, std::function<CentralCallOutcome()> call);
    void FinishCentralCallIfDone();
    bool IsCentralCallRunning() const { return central_call_.valid(); }

    // Allocation data
    std::vector<ResourceAllocation> allocations_;
    bool allocations_dirty_ = false;

    // UI state
    bool show_advanced_ = false;
    std::string status_message_;
    std::future<CentralCallOutcome> central_call_;
    std::string central_call_label_;
    bool show_retry_button_ = false;
    bool connection_failed_ = false;
    bool is_connected_to_central_ = false;

    // Update timing
    std::chrono::steady_clock::time_point last_refresh_;
    bool devices_initialized_ = false;
    bool node_answered_ = false;  // at the last Update

    // Rate limiting for daemon status checks
    std::chrono::steady_clock::time_point last_status_check_;
    static constexpr int kStatusCheckIntervalMs = 2000;  // Check every 2 seconds
};

} // namespace cyxwiz::servernode::gui
