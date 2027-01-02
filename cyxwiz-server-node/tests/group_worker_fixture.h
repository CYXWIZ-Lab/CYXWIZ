#pragma once

// What the tests of a group worker share: the compute device its workers
// train on and how they are started.

#include "group_worker.h"

#include "core/execution_device_preferences.h"
#include "core/sha256_digest.h"
#include "../../cyxwiz-engine/tests/route_qualification_test_fixture.h"

#include <cyxwiz/device.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cyxwiz::servernode::test {

inline std::string Sha256Of(const std::string& bytes) {
    Sha256Hasher hasher;
    std::string digest, error;
    hasher.Update(bytes, error);
    hasher.Finish(digest, error);
    return digest;
}

// This machine's ArrayFire CPU route, for the run that follows. A run takes the
// pending choice with it; the saved one is there for the other workers of a
// test, which start at the same time.
inline void SelectArrayFireCpu() {
    static const auto devices = Device::GetAvailableDevices();
    const auto cpu = std::find_if(devices.begin(), devices.end(), [](const DeviceInfo& device) { return device.type == DeviceType::CPU; });
    if (cpu == devices.end()) throw std::runtime_error("there is no ArrayFire CPU route on this machine");
    cyxwiz::test::InstallQualifiedRouteSnapshot(devices);
    CommitExecutionDeviceSelectionState({DeviceType::CPU, cpu->device_id, {}});
    SetSessionExecutionPolicy(ExecutionPolicy::Strict);
}

inline GroupWorkerOptions Options(int port, const std::string& ticket) {
    GroupWorkerOptions options;
    options.coordinator_address = "127.0.0.1:" + std::to_string(port);
    options.ticket = ticket;
    options.node_version = "test";
    options.select_device = SelectArrayFireCpu;
    options.retry_seconds_max = 1.0;
    return options;
}

}  // namespace cyxwiz::servernode::test
