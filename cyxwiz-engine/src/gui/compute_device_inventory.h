#pragma once

#include "../core/execution_device_preferences.h"

#include <limits>

namespace cyxwiz {

// Only for displaying the device list. Startup, selection and verification
// already publish an inventory. Refresh and execution preflight still perform
// live probes, even when the current selection has a cached resolution.
inline std::vector<DeviceInfo> DeviceInventoryForDisplay(bool refresh) {
    if (refresh) return ResolveExecutionRoute(Device::GetAvailableDevices()).inventory;
    return EnsureExecutionRouteResolution().inventory;
}

// A list index is valid only until the next inventory. Do not silently switch
// an uncommitted candidate to another device after a refresh or Verify.
template <typename Cards>
int RefreshedDeviceCandidate(const Cards& previous, int selected, const std::vector<DeviceInfo>& devices) {
    if (selected < 0 || static_cast<size_t>(selected) >= previous.size()) return -1;
    const auto& old = previous[static_cast<size_t>(selected)];
    if (!old.physical_fingerprint_known || old.physical_fingerprint.empty()) return -1;
    for (size_t i = 0; i < devices.size(); ++i) {
        const auto& device = devices[i];
        if (device.type == static_cast<DeviceType>(old.type) && device.device_id == old.device_id &&
            device.physical_fingerprint_known && device.physical_fingerprint == old.physical_fingerprint &&
            i <= static_cast<size_t>((std::numeric_limits<int>::max)()))
            return static_cast<int>(i);
    }
    return -1;
}

}  // namespace cyxwiz
