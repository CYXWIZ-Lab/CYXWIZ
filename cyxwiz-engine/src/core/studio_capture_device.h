#pragma once

#include <cyxwiz/device.h>
#include <optional>

namespace cyxwiz {

// `device` on this thread, and the one before it when this goes. What lives on a
// device is read and let go there: ArrayFire's default on another thread can be
// another one, and releases an array with that one's library.
class DeviceOnThread {
public:
    explicit DeviceOnThread(const std::optional<ProcessDeviceSelection>& device) {
        if (!device) return;
        const auto* active = Device::GetCurrentDevice();
        if (active && active->GetType() == device->type && active->GetDeviceId() == device->device_id)
            return;
        if (active) restore_ = ProcessDeviceSelection{active->GetType(), active->GetDeviceId()};
        ready_ = Device(device->type, device->device_id).ActivateExact(false).success;
    }
    DeviceOnThread(const DeviceOnThread&) = delete;
    DeviceOnThread& operator=(const DeviceOnThread&) = delete;
    ~DeviceOnThread() {
        if (restore_) Device(restore_->type, restore_->device_id).ActivateExact(false);
    }
    bool Ready() const { return ready_; }

private:
    bool ready_ = true;
    std::optional<ProcessDeviceSelection> restore_;
};

// Local Debug creates device-backed tensors on a worker. Use the same route for
// capture reads without changing the process selection.
class StudioCaptureDevice : public DeviceOnThread {
public:
    explicit StudioCaptureDevice(bool reading = true)
        : DeviceOnThread(reading ? Device::GetProcessDevice() : std::nullopt) {}
};

} // namespace cyxwiz
