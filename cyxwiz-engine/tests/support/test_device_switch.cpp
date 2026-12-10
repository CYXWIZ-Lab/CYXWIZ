// The test device switch (test_device_switch.h): every test, benchmark and
// tool executable that links ArrayFire gets this file
// (cmake/CyxWizTestDeviceSwitch.cmake), and before main() it hides the GPU
// stacks the switch does not name, takes the GPU lock when the switch names a
// GPU, activates the switch's device and names it.

#include "test_device_switch.h"

#include <cyxwiz/device.h>

#include <arrayfire.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace cyxwiz::test {

namespace {

// How a GPU stack is hidden from this process (and its children) before
// ArrayFire loads: its devices are not listed, so ArrayFire drops the backend.
// scripts/checks/check_test_device_switch.py keeps the Python tests'
// copy (cyxwiz-backend/python/tests/pycyxwiz_test_env.py) the same.
struct HiddenStack {
    const char* variable;
    const char* value;
    af::Backend backend;
};
constexpr HiddenStack kHideCuda{"CUDA_VISIBLE_DEVICES", "-1", AF_BACKEND_CUDA};
constexpr HiddenStack kHideOpenCL{"AF_OPENCL_DEVICE_TYPE", "ACC", AF_BACKEND_OPENCL};
constexpr HiddenStack kHideOneAPI{"ONEAPI_DEVICE_SELECTOR", "!*:*", AF_BACKEND_ONEAPI};

// Set while a process holds the GPU lock: its child processes (a test run by
// a test) are part of the same test and must not wait for it.
constexpr const char* kGpuLockHeldVariable = "CYXWIZ_TEST_GPU_LOCK_HELD";

void SetEnvironmentVariableForProcess(const char* name, const char* value) {
#if defined(_WIN32)
    ::_putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

// The stacks hidden for `request`. NVIDIA's OpenCL lists the CUDA driver's
// devices, so an opencl run keeps CUDA visible.
std::vector<HiddenStack> HiddenStacksFor(const TestDeviceRequest& request) {
    if (request.is_default) return {};
    switch (request.type) {
        case DeviceType::CUDA: return {kHideOpenCL, kHideOneAPI};
        case DeviceType::OPENCL: return {kHideOneAPI};
        case DeviceType::ONEAPI: return {kHideCuda, kHideOpenCL};
        case DeviceType::CPU:
        default: return {kHideCuda, kHideOpenCL, kHideOneAPI};
    }
}

[[noreturn]] void FailBeforeMain(const std::string& message) {
    std::fprintf(stderr, "test device: %s\n", message.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

// One GPU test at a time on this computer, whoever starts it, whatever its
// backend (two backends can drive one card). The lock is made the way a
// training run's GpuRunLease is (cyxwiz-engine/src/core/run_execution_device.cpp),
// but for the whole test process: held until it exits (the system releases it,
// also after a crash). Children of the holder skip it (kGpuLockHeldVariable).
void AcquireGpuLock() {
    if (const char* held = std::getenv(kGpuLockHeldVariable); held != nullptr && held[0] != '\0') return;
    const auto say_waiting = [] {
        std::fprintf(stderr, "test device: waiting for the GPU test that runs now to finish\n");
        std::fflush(stderr);
    };
#if defined(_WIN32)
    // Every session of the computer where the system allows it, else this one
    HANDLE mutex = ::CreateMutexW(nullptr, FALSE, L"Global\\CyxWiz.TestGpu");
    if (mutex == nullptr) mutex = ::CreateMutexW(nullptr, FALSE, L"Local\\CyxWiz.TestGpu");
    if (mutex == nullptr) FailBeforeMain("the GPU lock could not be created (error " + std::to_string(::GetLastError()) + ")");
    DWORD waited = ::WaitForSingleObject(mutex, 0);
    if (waited == WAIT_TIMEOUT) {
        say_waiting();
        waited = ::WaitForSingleObject(mutex, INFINITE);
    }
    // Abandoned: the last holder's process died; the lock is ours now.
    if (waited != WAIT_OBJECT_0 && waited != WAIT_ABANDONED) FailBeforeMain("the GPU lock could not be taken");
    // The handle stays open: the lock is held until the process exits.
#else
    // One file for every user of the computer; not inherited by the processes the test starts
    const std::string path = "/tmp/CyxWiz.TestGpu.lock";
    int fd = ::open(path.c_str(), O_RDONLY | O_CREAT | O_CLOEXEC, 0644);
    // Another user's file: some systems refuse O_CREAT on it in a shared folder
    if (fd < 0) fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) FailBeforeMain("the GPU lock file could not be opened: " + path);
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        say_waiting();
        while (::flock(fd, LOCK_EX) != 0) {
            if (errno != EINTR) FailBeforeMain("the GPU lock file could not be locked: " + path);
        }
    }
    // The descriptor stays open: the lock is held until the process exits.
#endif
    SetEnvironmentVariableForProcess(kGpuLockHeldVariable, "1");
}

const char* BackendName(af::Backend backend) {
    switch (backend) {
        case AF_BACKEND_CUDA: return "cuda";
        case AF_BACKEND_OPENCL: return "opencl";
        case AF_BACKEND_ONEAPI: return "oneapi";
        case AF_BACKEND_CPU: return "cpu";
        default: return "unknown";
    }
}

// The precision the device computes in, as DeviceInfo reports it (ArrayFire's
// own answer, the one the analysis code reads).
const char* PrecisionName(const DeviceInfo& info) {
    if (!info.supports_fp64_known) return "precision unknown";
    return info.supports_fp64 ? "float64" : "float32";
}

// Why the switch's GPU cannot be used here, in the words that are true: the
// build leaves the backend out, ArrayFire cannot load it on this machine (no
// driver or runtime, such as the CUDA backend without an NVIDIA GPU), or the
// device number is not there.
std::string UnavailableReason(const TestDeviceRequest& request, const DeviceActivationResult& activation) {
    const af::Backend backend = request.type == DeviceType::CUDA     ? AF_BACKEND_CUDA
                                : request.type == DeviceType::OPENCL ? AF_BACKEND_OPENCL
                                                                     : AF_BACKEND_ONEAPI;
    int available = 0;
    try {
        available = af::getAvailableBackends();
    } catch (const af::exception&) {
        available = 0;  // nothing loads: said below
    }
    std::string reason;
    // Refused before ArrayFire was asked: the build has no such backend.
    if (activation.stage == DeviceActivationStage::BackendSelection && activation.error_code == 0) {
        reason = "this build has no " + request.name + " backend";
    }
    if ((available & backend) == 0) {
        reason += reason.empty() ? "" : ", and ";
        reason += "ArrayFire's " + request.name + " backend does not load on this machine (no " +
                  (request.type == DeviceType::CUDA ? std::string("NVIDIA GPU or driver")
                                                    : request.name + " device or runtime") +
                  ")";
    } else if (reason.empty() && activation.stage == DeviceActivationStage::DeviceSelection) {
        reason = "no " + request.name + " device " + std::to_string(request.id) + " here";
    }
    return reason.empty() ? activation.message : reason;
}

// ArrayFire's backend and device on the controlling thread and the process
// device record, as the switch left them before main().
struct ActiveDevice {
    af::Backend backend = AF_BACKEND_CPU;
    int device = 0;
    std::optional<ProcessDeviceSelection> process;
};

ActiveDevice ReadActiveDevice() {
    ActiveDevice active;
    active.backend = af::getActiveBackend();
    active.device = af::getDevice();
    active.process = Device::GetProcessDevice();
    return active;
}

std::optional<ActiveDevice>& SwitchDevice() {
    static std::optional<ActiveDevice> device;
    return device;
}

const char* DeviceTypeName(DeviceType type) {
    switch (type) {
        case DeviceType::CUDA: return "cuda";
        case DeviceType::OPENCL: return "opencl";
        case DeviceType::ONEAPI: return "oneapi";
        case DeviceType::CPU: return "cpu";
        default: return "unknown";
    }
}

class TestDeviceStartup {
public:
    TestDeviceStartup() {
        const TestDeviceRequest& request = ProcessTestDevice();
        const auto hidden = HiddenStacksFor(request);
        for (const HiddenStack& stack : hidden) SetEnvironmentVariableForProcess(stack.variable, stack.value);
        if (request.is_default || request.type != DeviceType::CPU) AcquireGpuLock();

        if (request.is_default) {
            const Device* current = Device::GetCurrentDevice();
            const DeviceInfo info = current ? current->GetInfo() : DeviceInfo{};
            std::fprintf(stderr, "test device: default (%s) %s (%s)\n",
                         current ? BackendName(af::getActiveBackend()) : "unknown", info.name.c_str(),
                         PrecisionName(info));
            std::fflush(stderr);
            if (current) SwitchDevice() = ReadActiveDevice();
            return;
        }

        const DeviceActivationResult activation = Device(request.type, request.id).ActivateExact(true);
        if (!activation.success) {
            if (request.type == DeviceType::CPU) FailBeforeMain("cpu could not be activated: " + activation.message);
            std::fprintf(stderr, "skipped: test device %s %d is not available here: %s\n", request.name.c_str(),
                         request.id, UnavailableReason(request, activation).c_str());
            std::fflush(stderr);
            std::_Exit(kTestSkipReturnCode);
        }
        // ArrayFire loaded before this ran (a library's static initialiser):
        // the hidden stacks were listed already, so the switch is not kept.
        int available = 0;
        try {
            available = af::getAvailableBackends();
        } catch (const af::exception& error) {
            FailBeforeMain(std::string("ArrayFire backends could not be listed: ") + error.what());
        }
        for (const HiddenStack& stack : hidden) {
            if ((available & stack.backend) != 0) {
                FailBeforeMain(request.name + " asked, but ArrayFire loaded its " + BackendName(stack.backend) +
                               " backend before the switch could hide it");
            }
        }
        Device::RecordProcessDevice(request.type, request.id);
        SwitchDevice() = ReadActiveDevice();
        const DeviceInfo info = Device(request.type, request.id).GetInfo();
        std::fprintf(stderr, "test device: %s %s (%s)\n", request.name.c_str(), info.name.c_str(),
                     PrecisionName(info));
        std::fflush(stderr);
    }

    TestDeviceStartup(const TestDeviceStartup&) = delete;
    TestDeviceStartup& operator=(const TestDeviceStartup&) = delete;
};

}  // namespace

bool ReadTestDeviceSwitch(TestDeviceRequest& out, std::string& error) {
    out = TestDeviceRequest{};
    const char* value = std::getenv("CYXWIZ_TEST_ARRAYFIRE_BACKEND");
    const std::string name = value != nullptr ? value : "";
    if (name.empty() || name == "cpu") return true;
    out.name = name;
    if (name == "default") {
        out.is_default = true;
    } else if (name == "cuda") {
        out.type = DeviceType::CUDA;
    } else if (name == "opencl") {
        out.type = DeviceType::OPENCL;
        if (const char* index = std::getenv("CYXWIZ_OPENCL_TEST_DEVICE")) out.id = std::atoi(index);
    } else if (name == "oneapi") {
        out.type = DeviceType::ONEAPI;
    } else {
        error = "unknown CYXWIZ_TEST_ARRAYFIRE_BACKEND '" + name + "' (cpu, cuda, opencl, oneapi or default)";
        out = TestDeviceRequest{};
        return false;
    }
    return true;
}

const TestDeviceRequest& ProcessTestDevice() {
    static const TestDeviceRequest request = [] {
        TestDeviceRequest read;
        std::string error;
        if (!ReadTestDeviceSwitch(read, error)) FailBeforeMain(error);
        return read;
    }();
    return request;
}

bool TestDeviceAllows(DeviceType type) {
    const TestDeviceRequest& request = ProcessTestDevice();
    return type == DeviceType::CPU || request.is_default || type == request.type;
}

void SkipTest(const std::string& why) {
    std::fflush(stdout);
    std::fprintf(stderr, "skipped: %s\n", why.c_str());
    std::fflush(stderr);
    std::exit(kTestSkipReturnCode);
}

void SkipUnlessTestDeviceAllows(DeviceType type, const std::string& why) {
    if (!TestDeviceAllows(type)) SkipTest(why + " (CYXWIZ_TEST_ARRAYFIRE_BACKEND=" + ProcessTestDevice().name + ")");
}

bool ActiveDeviceHasFloat64() {
    const Device* device = Device::GetCurrentDevice();
    if (device == nullptr) return true;
    const DeviceInfo info = device->GetInfo();
    return !info.supports_fp64_known || info.supports_fp64;
}

std::string RestoreTestDevice() {
    const std::optional<ActiveDevice>& wanted = SwitchDevice();
    if (!wanted) return {};
    std::string changed;
    const auto add = [&changed](const std::string& part) {
        changed += (changed.empty() ? "" : ", ") + part;
    };
    try {
        const ActiveDevice now = ReadActiveDevice();
        if (now.backend != wanted->backend || now.device != wanted->device) {
            add(std::string(BackendName(now.backend)) + " device " + std::to_string(now.device));
            af::setBackend(wanted->backend);
            af::setDevice(wanted->device);
        }
        // `default` records no process device, and a record cannot be taken
        // back: only a different one is put back.
        if (wanted->process && (!now.process || now.process->type != wanted->process->type ||
                                now.process->device_id != wanted->process->device_id)) {
            add(now.process ? std::string("process device ") + DeviceTypeName(now.process->type) + " " +
                                  std::to_string(now.process->device_id)
                            : std::string("no process device"));
            Device::RecordProcessDevice(wanted->process->type, wanted->process->device_id);
        }
    } catch (const af::exception& error) {
        add(std::string("and the switch's device could not be put back: ") + error.what());
    }
    return changed;
}

}  // namespace cyxwiz::test

// Before the executable's own static objects, so none of them computes before
// the device is chosen.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4073)  // initializers put in library initialization area: intended
#pragma init_seg(lib)
#pragma warning(pop)
static cyxwiz::test::TestDeviceStartup test_device_startup;
#elif defined(__GNUC__) && !defined(__APPLE__)
static cyxwiz::test::TestDeviceStartup test_device_startup __attribute__((init_priority(102)));
#else
static cyxwiz::test::TestDeviceStartup test_device_startup;
#endif
