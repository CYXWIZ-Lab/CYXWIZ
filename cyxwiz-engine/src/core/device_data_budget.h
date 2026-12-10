#pragma once

// What one batcher may keep on the device for a whole run (TOFIX178 S0-b,
// 1.3b): a quarter of the active device's memory (the model, its gradients
// and the optimizer keep the rest); on ArrayFire's CPU backend a quarter of
// the data budget. Unknown device memory: nothing. ActiveDeviceMemoryBytes is
// the whole device, for refusing what can never fit before ArrayFire is asked.

#include "data_budget.h"

#include <arrayfire.h>
#include <cyxwiz/device.h>

#include <cstdint>

namespace cyxwiz {

// The calling thread's ArrayFire GPU device: its whole memory in bytes. 0 on
// ArrayFire's CPU backend (host memory) and when the device does not say.
inline uint64_t ActiveDeviceMemoryBytes() {
    if (af::getActiveBackend() == AF_BACKEND_CPU) return 0;
    const Device* device = Device::GetCurrentDevice();
    if (!device) return 0;
    const DeviceInfo info = device->GetInfo();
    return info.memory_total_known ? static_cast<uint64_t>(info.memory_total) : 0;
}

inline uint64_t ResidentDataBudgetBytes() {
    if (af::getActiveBackend() == AF_BACKEND_CPU) return DataBudgetBytes() / 4;
    return ActiveDeviceMemoryBytes() / 4;
}

}  // namespace cyxwiz
