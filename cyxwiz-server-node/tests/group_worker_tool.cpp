// A group worker on its own, without the rest of the daemon: for running a
// whole group on one machine (several of these against one coordinator), in
// rounds or as the stages of a pipeline job.
//
//   group_worker_tool --coordinator=127.0.0.1:50061 --ticket-file=PATH [--cpu | --opencl[=N]] [--memory-cap-mb=N]
//
// --cpu trains on the ArrayFire CPU route and --opencl on an OpenCL device
// (N: its number, 0 by default), both with test route evidence, so the tool
// needs no verified device. Without either the machine's saved compute
// preference is used, as the daemon does.
// --memory-cap-mb: the most memory a pipeline stage may hold on this node
// (GroupWorkerOptions::memory_cap_bytes).
// Exit code: 0 the job ended, 2 this node was removed, 1 anything else.

#include <grpcpp/grpcpp.h>

#include "group_worker.h"

#include "core/execution_device_preferences.h"
#include "core/machine_compute_preference.h"
#include "core/route_qualification_snapshot.h"
#include "core/compute_runtime_paths.h"
#include "core/secret_file.h"
#include "../../cyxwiz-engine/tests/route_qualification_test_fixture.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/device.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    std::string coordinator;
    std::string ticket_file;
    bool device_named = false;
    cyxwiz::DeviceType device_type = cyxwiz::DeviceType::CPU;
    int device_number = 0;
    uint64_t memory_cap_bytes = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--coordinator=", 14) == 0) coordinator = argv[i] + 14;
        else if (std::strncmp(argv[i], "--ticket-file=", 14) == 0) ticket_file = argv[i] + 14;
        else if (std::strcmp(argv[i], "--cpu") == 0) device_named = true;
        else if (std::strcmp(argv[i], "--opencl") == 0 || std::strncmp(argv[i], "--opencl=", 9) == 0) {
            device_named = true;
            device_type = cyxwiz::DeviceType::OPENCL;
            if (argv[i][8] == '=') device_number = std::atoi(argv[i] + 9);
        } else if (std::strncmp(argv[i], "--memory-cap-mb=", 16) == 0) {
            if (!cyxwiz::servernode::ParseMemoryCapMb(argv[i] + 16, memory_cap_bytes)) {
                std::cerr << "--memory-cap-mb takes a whole number of megabytes above 0\n";
                return 1;
            }
        } else {
            std::cerr << "unknown option: " << argv[i] << "\n";
            return 1;
        }
    }
    if (coordinator.empty() || ticket_file.empty()) {
        std::cerr << "usage: group_worker_tool --coordinator=HOST:PORT --ticket-file=PATH [--cpu | --opencl[=N]] [--memory-cap-mb=N]\n";
        return 1;
    }
    const auto ticket = cyxwiz::servernode::core::ReadSecretFile(ticket_file);
    if (!ticket.error.empty()) {
        std::cerr << "ticket: " << ticket.error << "\n";
        return 1;
    }

    cyxwiz::Initialize();
    cyxwiz::servernode::GroupWorkerOptions options;
    options.coordinator_address = coordinator;
    options.ticket = ticket.secret;
    options.node_version = cyxwiz::GetVersionString();
    options.memory_cap_bytes = memory_cap_bytes;
    if (device_named) {
        options.select_device = [device_type, device_number] {
            const auto devices = cyxwiz::Device::GetAvailableDevices();
            const auto found = std::find_if(devices.begin(), devices.end(), [&](const cyxwiz::DeviceInfo& device) {
                return device.type == device_type && (device_type == cyxwiz::DeviceType::CPU || device.device_id == device_number);
            });
            if (found == devices.end()) {
                std::string there;
                for (const auto& device : devices) {
                    if (device.type == device_type) there += "; " + std::to_string(device.device_id) + ": " + device.name;
                }
                throw std::runtime_error(device_type == cyxwiz::DeviceType::CPU
                                             ? "no ArrayFire CPU route on this machine"
                                             : "no OpenCL device " + std::to_string(device_number) +
                                                   " in this build on this machine" + (there.empty() ? "; there is none" : there));
            }
            cyxwiz::test::InstallQualifiedRouteSnapshot(devices);
            cyxwiz::ClearPendingExecutionDeviceSelection();
            cyxwiz::SetPendingExecutionDeviceSelection(found->type, found->device_id);
            cyxwiz::ClearSessionExecutionPolicy();
            cyxwiz::SetSessionExecutionPolicy(cyxwiz::ExecutionPolicy::Strict);
        };
    } else {
        // As the daemon does at start-up: this machine's route evidence and preference.
        cyxwiz::LoadAndInstallRouteQualificationSnapshot(cyxwiz::GetRouteQualificationCachePath());
        cyxwiz::ApplyMachineComputePreference();
    }

    cyxwiz::servernode::GroupWorker worker(std::move(options));
    worker.Run();
    const auto status = worker.Status();
    std::cout << cyxwiz::servernode::GroupWorkerStateName(status.state) << ": " << status.text;
    if (status.stages > 0) {
        std::cout << " (stage " << status.stage + 1 << " of " << status.stages << ", " << status.stage_steps << " steps; memory held at most "
                  << (status.stage_memory_peak >> 20) << " MB";
        if (status.stage_memory_estimate > 0) std::cout << ", estimated " << (status.stage_memory_estimate >> 20) << " MB";
        std::cout << ")";
    } else {
        std::cout << " (rounds joined " << status.rounds_joined << ", updates refused " << status.updates_refused << ")";
    }
    std::cout << std::endl;
    cyxwiz::Shutdown();
    if (status.state == cyxwiz::servernode::GroupWorkerState::Finished) return 0;
    return status.state == cyxwiz::servernode::GroupWorkerState::Removed ? 2 : 1;
}
