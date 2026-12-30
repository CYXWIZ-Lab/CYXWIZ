#include <cyxwiz/cyxwiz.h>
#include "support/test_device_switch.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <thread>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckExactActivation() {
    using namespace cyxwiz;
    test::TestDeviceRequest request;
    std::string error;
    Check(test::ReadTestDeviceSwitch(request, error), "read the requested device");
    if (request.is_default) return;
    const Device target(request.type, request.id);
    const auto verified = target.ActivateExact(true);
    Check(verified.success && verified.execution_validated && verified.effective_type == request.type &&
              verified.effective_device_id == request.id && target.IsActive(),
          "the probe must execute on the requested backend and index");
    const Device invalid(request.type, (std::numeric_limits<int>::max)());
    const auto refused = invalid.ActivateExact(true);
    Check(!refused.success && !refused.execution_validated && target.IsActive(),
          "invalid index must leave the selected device active");
    bool worker_ok = false;
    std::thread worker([&] {
        const auto activation = target.ActivateExact(true);
        worker_ok = activation.success && activation.execution_validated &&
                    activation.effective_type == request.type && activation.effective_device_id == request.id &&
                    target.IsActive();
    });
    worker.join();
    Check(worker_ok && target.IsActive(), "worker probe must select the exact device without changing the caller");
    std::cout << "Verified device: " << request.name << " " << request.id << " on caller and worker\n";
}

// Parse only. Even a CPU-only machine must catch accidental selection of
// device zero on multi-GPU systems. Run last, after the runtime shuts down.
void CheckDeviceIndices() {
    auto set = [](const char* key, const char* value) {
#ifdef _WIN32
        Check(_putenv_s(key, value) == 0, "set test environment");
#else
        Check(setenv(key, value, 1) == 0, "set test environment");
#endif
    };
    auto check_backend = [&](const char* backend, const char* key) {
        set("CYXWIZ_TEST_ARRAYFIRE_BACKEND", backend);
        cyxwiz::test::TestDeviceRequest request;
        std::string error;
        set(key, "2");
        Check(cyxwiz::test::ReadTestDeviceSwitch(request, error) && request.id == 2,
              std::string(key) + " should select device 2");
        for (const char* bad : {"-1", "1x", " 2", "2147483648"}) {
            set(key, bad);
            Check(!cyxwiz::test::ReadTestDeviceSwitch(request, error) && error.find(key) != std::string::npos,
                  std::string(key) + " should reject " + bad);
        }
        set(key, "");
        Check(cyxwiz::test::ReadTestDeviceSwitch(request, error) && request.id == 0,
              std::string(key) + " should default to zero");
    };
    check_backend("cuda", "CYXWIZ_CUDA_TEST_DEVICE");
    check_backend("oneapi", "CYXWIZ_ONEAPI_TEST_DEVICE");
    check_backend("opencl", "CYXWIZ_OPENCL_TEST_DEVICE");
}

}  // namespace

int main() {
    try {
        const bool initialized_here = !cyxwiz::IsInitialized();
        if (initialized_here) {
            Check(cyxwiz::Initialize(), "backend initialization should succeed");
        }

        auto* initialized_device = cyxwiz::Device::GetCurrentDevice();
        Check(initialized_device != nullptr,
              "initialized ArrayFire runtime should expose an active device");

        const auto available = cyxwiz::Device::GetAvailableDevices();
        bool active_is_available = false;
        for (const auto& device : available) {
            if (device.type == initialized_device->GetType() &&
                device.device_id == initialized_device->GetDeviceId()) {
                active_is_available = true;
                break;
            }
        }
        Check(active_is_available,
              "active runtime device should appear in device discovery");

        {
            cyxwiz::Device temporary_cpu(cyxwiz::DeviceType::CPU, 0);
            temporary_cpu.SetActive();
            Check(temporary_cpu.IsActive(),
                  "value-equivalent CPU device should report active");
        }

        auto* active_after_temporary = cyxwiz::Device::GetCurrentDevice();
        Check(active_after_temporary != nullptr,
              "destroying the selection object must not erase runtime truth");
        Check(active_after_temporary->GetType() == cyxwiz::DeviceType::CPU &&
                  active_after_temporary->GetDeviceId() == 0,
              "active runtime should remain CPU after temporary object destruction");

        cyxwiz::Device equivalent_cpu(cyxwiz::DeviceType::CPU, 0);
        Check(equivalent_cpu.IsActive(),
              "IsActive should compare backend/device identity, not object address");

        // The process device is visible from a worker thread even though
        // ArrayFire's active backend is thread-local there (the training
        // executor resolves its route on such a thread).
        const auto process_device = cyxwiz::Device::GetProcessDevice();
        Check(process_device.has_value() &&
                  process_device->type == cyxwiz::DeviceType::CPU &&
                  process_device->device_id == 0,
              "SetActive must record the process device");
        bool worker_sees_process_device = false;
        std::thread worker([&] {
            const auto seen = cyxwiz::Device::GetProcessDevice();
            worker_sees_process_device = seen.has_value() &&
                seen->type == cyxwiz::DeviceType::CPU && seen->device_id == 0;
        });
        worker.join();
        Check(worker_sees_process_device,
              "a worker thread must see the process device selected on the main thread");

        CheckExactActivation();
        if (initialized_here) {
            cyxwiz::Shutdown();
        }
        CheckDeviceIndices();
        std::cout << "Device runtime truth contract passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << "\n";
        return 1;
    }
}
