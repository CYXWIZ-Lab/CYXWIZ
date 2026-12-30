#pragma once

// A compute device in words, for the lines that say where a job runs.

#include <cyxwiz/device.h>

#include <string>

namespace cyxwiz {

inline const char* DeviceTypeLabel(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "CPU";
        case DeviceType::CUDA: return "CUDA";
        case DeviceType::OPENCL: return "OpenCL";
        case DeviceType::ONEAPI: return "oneAPI";
        case DeviceType::METAL: return "Metal";
        default: return "Device";
    }
}

// "OpenCL · GeForce GTX 1050 Ti": the calling thread's device; "" when it has none.
inline std::string CurrentDeviceLabel() {
    const Device* current = Device::GetCurrentDevice();
    if (!current) return {};
    const auto info = current->GetInfo();
    return std::string(DeviceTypeLabel(info.type)) + (info.name.empty() ? "" : " \xC2\xB7 " + info.name);
}

}  // namespace cyxwiz
