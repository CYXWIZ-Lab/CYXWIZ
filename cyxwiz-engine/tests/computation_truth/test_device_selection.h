#pragma once

// Device selection for the computation-truth tools and the oracle tests. The
// switch itself is the one every test obeys (../support/test_device_switch.h):
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu|cuda|opencl|oneapi|default picks the
// ArrayFire backend (unset: cpu), CYXWIZ_OPENCL_TEST_DEVICE=N picks the OpenCL
// device (0 = the NVIDIA card, 1 = the Intel UHD 630 on the dev box). The
// switch's device is active before main(); these helpers activate it again on
// the calling thread and print the oracle's `device:` line.
//
// The device is not the compute path: a CUDA run without the NVIDIA provider
// computes on ArrayFire alone, and a test that only compares results passes
// on either. CYXWIZ_EXPECT_PATH=nvidia|opencl|oneapi|<provider id> says which
// provider every RL op must have run on, and makes test_ppo_trainer,
// test_fused_ppo and cyxwiz-rl-stability-gate FAIL (naming the op and the
// reason) instead of skipping or passing when one did not. Unset = as before.
// It is read by expected_compute_path.h, in this folder.
//
// The analysis algorithms compute in float64 where the device has it and in
// float32 otherwise (cyxwiz-backend arrayfire_host_values.h), so a check names
// both tolerances: DeviceTolerance(float64, float32) (TOFIX145 item 7).

#include "../support/test_device_switch.h"

#include <cyxwiz/device.h>
#include <cyxwiz/neural_provider.h>

#include <arrayfire.h>
// <windows.h> (through ArrayFire) defines LoadImage as LoadImageA, which would
// rename ImageUtils::LoadImage in the tests that include this (as
// core/materialization_memory_guard.h does), and `small` as char
// (rpcndr.h), which breaks a variable of that name.
#ifdef LoadImage
#undef LoadImage
#endif
#ifdef small
#undef small
#endif

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

namespace cyxwiz::test {

// The device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for (nullopt: `default`,
// ArrayFire's own choice).
struct RequestedTestDevice {
    DeviceType type = DeviceType::CPU;
    int id = 0;
    std::string name;  // the switch's value: cpu, cuda, opencl, oneapi
};

// False (with the reason on stderr) when the variable names no backend.
inline bool ReadRequestedTestDevice(std::optional<RequestedTestDevice>& out) {
    out.reset();
    TestDeviceRequest request;
    std::string error;
    if (!ReadTestDeviceSwitch(request, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    if (request.is_default) return true;
    out = RequestedTestDevice{request.type, request.id, request.name};
    return true;
}

// Whether the active device computes in float64. Read once, after the device is
// selected.
inline bool DeviceComputesInDouble() {
    static const bool has_double = af::isDoubleAvailable(af::getDevice());
    return has_double;
}

// A check's tolerance on the active device.
inline double DeviceTolerance(double float64_tolerance, double float32_tolerance) {
    return DeviceComputesInDouble() ? float64_tolerance : float32_tolerance;
}

// Activates exactly `device` (ActivateExact fails when ArrayFire makes another
// backend or device active) and prints the device that runs. It is also
// recorded as the process device: ArrayFire's active backend is per thread,
// and a run started on another thread (a training worker) resolves to the
// process device, not to ArrayFire's default backend (CUDA on a GPU machine).
inline bool ActivateTestDevice(const RequestedTestDevice& device) {
    const auto result = Device(device.type, device.id).ActivateExact(true);
    if (!result.success) {
        std::fprintf(stderr, "could not activate %s device %d: %s\n", device.name.c_str(), device.id,
                     result.message.c_str());
        return false;
    }
    Device::RecordProcessDevice(device.type, device.id);
    std::printf("device: %s %d (%s)\n", NeuralDevicePlatformName(CaptureCurrentNeuralDeviceTarget().platform),
                result.effective_device_id, af::isDoubleAvailable(af::getDevice()) ? "float64" : "float32");
    std::fflush(stdout);
    return true;
}

// The requested device, activated exactly. `default`: ArrayFire's own
// device, said so. Returns false when the request is unknown or could not be
// activated.
inline bool SelectTestDeviceFromEnvironment() {
    std::optional<RequestedTestDevice> request;
    if (!ReadRequestedTestDevice(request)) return false;
    if (!request) {
        std::printf("device: the default (CYXWIZ_TEST_ARRAYFIRE_BACKEND=default)\n");
        std::fflush(stdout);
        return true;
    }
    return ActivateTestDevice(*request);
}

}  // namespace cyxwiz::test
