#include <cyxwiz/cyxwiz.h>
#include "support/test_device_switch.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckMetadataQueries(const cyxwiz::Device& active, const std::vector<cyxwiz::DeviceInfo>& inventory) {
    using namespace cyxwiz;
    Check(active.IsActive(), "metadata test starts on the selected device");
    bool checked_active = false;
    for (const auto& expected : inventory) {
        // Include alternate indices and the CPU backend when a GPU is selected.
        if (expected.type != active.GetType() && expected.type != DeviceType::CPU) continue;
        const auto info = Device(expected.type, expected.device_id).GetInfo();
        Check(active.IsActive(), "metadata queries must preserve the caller's backend and index");
        // Free memory is live telemetry and may have changed since discovery.
        Check(info.backend_available && info.device_selectable &&
                  info.type == expected.type && info.device_id == expected.device_id &&
                  info.metadata_status == expected.metadata_status &&
                  info.kind == expected.kind && info.name == expected.name && info.provider == expected.provider &&
                  info.physical_fingerprint_known == expected.physical_fingerprint_known &&
                  info.physical_fingerprint == expected.physical_fingerprint &&
                  info.supports_fp64_known == expected.supports_fp64_known &&
                  info.supports_fp64 == expected.supports_fp64 &&
                  info.supports_fp16_known == expected.supports_fp16_known &&
                  info.supports_fp16 == expected.supports_fp16,
              "metadata must match discovery for " + expected.name);
        if (info.type == active.GetType() && info.device_id == active.GetDeviceId()) checked_active = true;
    }
    Check(checked_active, "the active device must be queried");
    const auto invalid = Device(active.GetType(), (std::numeric_limits<int>::max)()).GetInfo();
    Check(invalid.backend_available && !invalid.device_selectable &&
              invalid.metadata_status == DeviceMetadataStatus::NotQueried && active.IsActive(),
          "an invalid index must not borrow active device metadata or change the selection");
}

void CheckExactActivation(const std::vector<cyxwiz::DeviceInfo>& inventory) {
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
    CheckMetadataQueries(target, inventory);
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

        // GetCurrentDevice returns a thread-local object refreshed by IsActive.
        // Keep an independent snapshot so an unexpected device switch fails.
        const cyxwiz::Device initial(initialized_device->GetType(), initialized_device->GetDeviceId());
        const auto available = cyxwiz::Device::GetAvailableDevices();
        CheckMetadataQueries(initial, available);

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

        CheckExactActivation(available);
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
