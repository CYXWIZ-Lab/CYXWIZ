// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "api_export.h"
#include "device_type.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <optional>

namespace cyxwiz {

enum class DeviceMetadataStatus {
    NotQueried = 0,
    Available = 1,
    Unsupported = 2,
    Failed = 3
};

enum class DeviceKind {
    Unknown = 0,
    CPU = 1,
    GPU = 2,
    Accelerator = 3
};

enum class DeviceIdentityConfidence {
    Unknown = 0,
    BackendLocal = 1,
    ProviderReported = 2,
    StableHardware = 3
};

enum class DeviceActivationStage {
    NotStarted = 0,
    BackendSelection = 1,
    DeviceSelection = 2,
    ExecutionValidation = 3,
    EffectiveStateQuery = 4,
    Complete = 5
};

struct DeviceActivationResult {
    DeviceType requested_type = DeviceType::CPU;
    int requested_device_id = 0;
    DeviceType effective_type = DeviceType::CPU;
    int effective_device_id = 0;
    DeviceActivationStage stage = DeviceActivationStage::NotStarted;
    bool success = false;
    bool execution_validated = false;
    int error_code = 0;
    std::string message;
};

// A device name as people read it: ArrayFire reports CUDA and OpenCL names
// like "NVIDIA_GeForce_GTX_1050_Ti"; DeviceInfo::name carries them with
// spaces, trimmed. Inline so tools that do not link the backend (the
// Installer) word saved names the same way.
inline std::string DeviceDisplayName(std::string name) {
    std::replace(name.begin(), name.end(), '_', ' ');
    const auto first = name.find_first_not_of(' ');
    if (first == std::string::npos) return {};
    const auto last = name.find_last_not_of(' ');
    return name.substr(first, last - first + 1);
}

struct DeviceInfo {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
    std::string name;
    size_t memory_total = 0;
    size_t memory_available = 0;
    int compute_units = 0;
    bool supports_fp64 = false;
    bool supports_fp16 = false;

    bool backend_available = false;
    bool device_selectable = false;
    bool execution_validated = false;
    DeviceKind kind = DeviceKind::Unknown;
    DeviceIdentityConfidence identity_confidence =
        DeviceIdentityConfidence::Unknown;
    std::string provider;
    std::string driver_version;
    uint32_t hardware_vendor_id = 0;
    uint32_t hardware_device_id = 0;
    int pci_domain = 0;
    int pci_bus = 0;
    int pci_device = 0;
    int pci_function = 0;
    std::string hardware_uuid;
    std::string hardware_luid;
    std::string physical_fingerprint;
    bool provider_known = false;
    bool driver_version_known = false;
    bool hardware_vendor_id_known = false;
    bool hardware_device_id_known = false;
    bool pci_location_known = false;
    bool hardware_uuid_known = false;
    bool hardware_luid_known = false;
    bool physical_fingerprint_known = false;
    DeviceMetadataStatus metadata_status = DeviceMetadataStatus::NotQueried;
    int metadata_error_code = 0;
    std::string metadata_message;
    bool name_known = false;
    bool name_is_fallback = false;
    bool memory_total_known = false;
    bool memory_available_known = false;
    bool compute_units_known = false;
    bool supports_fp64_known = false;
    bool supports_fp16_known = false;
    // The device computes in the computer's own RAM (a processor, a graphics
    // chip without memory of its own) instead of a graphics card's memory, so
    // memory_total is not on top of the RAM. The driver's own answer (OpenCL,
    // CUDA); not known for a oneAPI GPU, whose answer ArrayFire does not give.
    bool shares_host_memory = false;
    bool shares_host_memory_known = false;
};

enum class DeviceRouteResolutionStatus {
    Resolved,
    FingerprintMissing,
    NotFound,
    Ambiguous
};

struct DeviceRouteResolution {
    DeviceRouteResolutionStatus status =
        DeviceRouteResolutionStatus::FingerprintMissing;
    DeviceType type = DeviceType::CPU;
    int device_id = -1;
};

CYXWIZ_API const char* DeviceMetadataStatusName(DeviceMetadataStatus status);
CYXWIZ_API const char* DeviceKindName(DeviceKind kind);
CYXWIZ_API const char* DeviceIdentityConfidenceName(
    DeviceIdentityConfidence confidence);
CYXWIZ_API const char* DeviceActivationStageName(DeviceActivationStage stage);
CYXWIZ_API DeviceRouteResolution ResolvePhysicalDeviceRoute(
    const std::vector<DeviceInfo>& inventory,
    DeviceType type,
    const std::string& physical_fingerprint);
CYXWIZ_API bool IsUncertifiedOneAPITrainingEnabled();

// The CUDA compute capability of CUDA device `device_id`, as major * 10 +
// minor (61 = 6.1, 75 = 7.5), the way ArrayFire reported it when this
// process last enumerated or queried that device (Device::GetAvailableDevices,
// Device::GetInfo). 0 when it is not known: the device was not enumerated in
// this process, or ArrayFire gave no capability. It reads that record only and
// never activates CUDA. CUDA 12 deprecates GPUs below 7.5.
CYXWIZ_API int CudaComputeCapability(int device_id);

// The device the process selected on its controlling thread: startup
// activation, an explicit SetActive(), or a committed Devices-tab selection.
// ArrayFire's active backend is thread-local, so a freshly created worker
// thread sees ArrayFire's default backend (CUDA, else oneAPI, else ...), not
// the selected one; anything deriving "the process device" on another thread
// must read this record instead of Device::GetCurrentDevice().
struct ProcessDeviceSelection {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
};

class CYXWIZ_API Device {
public:
    Device(DeviceType type, int device_id = 0);
    ~Device();

    DeviceType GetType() const { return type_; }
    int GetDeviceId() const { return device_id_; }
    DeviceInfo GetInfo() const;

    DeviceActivationResult ActivateExact(bool validate_execution) const;
    void SetActive();
    bool IsActive() const;

    static std::vector<DeviceInfo> GetAvailableDevices();
    // Thread-local runtime truth (ArrayFire's active backend on the calling
    // thread). See ProcessDeviceSelection for cross-thread use.
    static Device* GetCurrentDevice();
    // Process-wide selected device, recorded by successful activations on
    // the controlling thread; empty until the process selected one.
    static std::optional<ProcessDeviceSelection> GetProcessDevice();
    static void RecordProcessDevice(DeviceType type, int device_id);
    // ArrayFire's backend and device are per thread: a worker thread calls this
    // first so its compute runs on the process device, not ArrayFire's default.
    static void ActivateProcessDeviceOnThisThread();

private:
    DeviceType type_;
    int device_id_;
};

} // namespace cyxwiz
