#pragma once

#include <cyxwiz/device.h>
#include <optional>

namespace cyxwiz {

// Local Debug creates device-backed tensors on a worker. ArrayFire's default
// on the UI or snapshot reader thread can differ from that selected device.
// Use the same route for capture reads without changing the process selection.
class StudioCaptureDevice {
public:
    explicit StudioCaptureDevice(bool reading = true) {
        if (!reading) return;
        const auto selected = Device::GetProcessDevice();
        if (!selected) return;
        const auto* active = Device::GetCurrentDevice();
        if (active && active->GetType() == selected->type && active->GetDeviceId() == selected->device_id)
            return;
        if (active) restore_ = ProcessDeviceSelection{active->GetType(), active->GetDeviceId()};
        ready_ = Device(selected->type, selected->device_id).ActivateExact(false).success;
    }
    StudioCaptureDevice(const StudioCaptureDevice&) = delete;
    StudioCaptureDevice& operator=(const StudioCaptureDevice&) = delete;
    ~StudioCaptureDevice() {
        if (restore_) Device(restore_->type, restore_->device_id).ActivateExact(false);
    }
    bool Ready() const { return ready_; }

private:
    bool ready_ = true;
    std::optional<ProcessDeviceSelection> restore_;
};

} // namespace cyxwiz
