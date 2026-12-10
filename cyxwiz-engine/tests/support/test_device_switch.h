#pragma once

// The one device switch every test obeys. cmake/CyxWizTestDeviceSwitch.cmake
// adds test_device_switch.cpp to every test, benchmark and tool executable
// that links ArrayFire, so a new test gets it without asking; before main()
// it reads
//
//   CYXWIZ_TEST_ARRAYFIRE_BACKEND = cpu | cuda | opencl | oneapi | default
//
// Unset or empty means cpu: CI has no GPU, and a machine with one must not
// compute on it by accident. CYXWIZ_OPENCL_TEST_DEVICE=N picks the OpenCL
// device (0 by default). `default` selects nothing: ArrayFire's own choice.
//
// Before ArrayFire loads, the GPU stacks the switch does not name are hidden
// from this process and its children (cpu hides them all), so a thread or a
// child that never selects a device still computes on the switch's device,
// and asking ArrayFire for a hidden backend fails instead of running on it.
// Then the device is activated, recorded as the process device (worker
// threads follow it) and named on stderr:
//
//   test device: cpu Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz (float64)
//
// A switch that names a GPU (or `default`) also takes a machine-wide GPU lock,
// so two GPU tests never run at the same time, whoever starts them; ctest
// also runs them one at a time (RESOURCE_LOCK gpu). A test that needs a GPU
// backend or provider the switch does not allow calls SkipTest or
// SkipUnlessTestDeviceAllows: ctest reports it skipped (kTestSkipReturnCode).

#include <cyxwiz/device_type.h>

#include <string>

namespace cyxwiz::test {

// The exit code ctest reports as a skip (SKIP_RETURN_CODE of every test).
inline constexpr int kTestSkipReturnCode = 77;

struct TestDeviceRequest {
    std::string name = "cpu";  // cpu, cuda, opencl, oneapi or default
    bool is_default = false;   // `default`: nothing selected, ArrayFire's own choice
    DeviceType type = DeviceType::CPU;
    int id = 0;
};

// Reads CYXWIZ_TEST_ARRAYFIRE_BACKEND (unset or empty: cpu). False, with the
// reason in `error`, when it names no backend.
bool ReadTestDeviceSwitch(TestDeviceRequest& out, std::string& error);

// The switch this process started with (read before main()).
const TestDeviceRequest& ProcessTestDevice();

// Whether this run may use `type`: the CPU always; a GPU backend only when
// the switch names it, or is `default`.
bool TestDeviceAllows(DeviceType type);

// Ends the test as skipped: prints "skipped: <why>" and exits with
// kTestSkipReturnCode.
[[noreturn]] void SkipTest(const std::string& why);

// Skips the test unless the switch allows `type` (see TestDeviceAllows).
void SkipUnlessTestDeviceAllows(DeviceType type, const std::string& why);

// Whether the device the calling thread computes on has float64. GPUs such as
// Intel Iris Xe do not: a check that needs float64 (a Float64 tensor, an
// integer matmul computed in float64) checks the refusal there or leaves that
// part out. True when no device is active or the precision is unknown.
bool ActiveDeviceHasFloat64();

// Puts the switch's device back on the calling thread: ArrayFire's backend
// and device as they were when the switch activated them before main(), and
// the process device record. Returns what was there instead ("opencl device
// 0", "process device cpu 0"), or an empty string when nothing had changed.
// A suite of many cases calls it around each one (tests/unit/test_main.cpp),
// so a case that activates another device cannot run the cases after it
// there.
std::string RestoreTestDevice();

}  // namespace cyxwiz::test
