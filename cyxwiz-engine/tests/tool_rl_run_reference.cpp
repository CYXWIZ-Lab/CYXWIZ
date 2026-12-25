// The training run the Engine makes of a graph file, as numbers for
// test_python_rl_training.py: pycyxwiz.rl must give the same. It also writes,
// in the compute folder of the user profile <home>, the device verification
// and the choice of the CPU that Preferences would leave.
//
// Usage: tool_rl_run_reference <graph.cyxgraph> <home>
// Prints one JSON object per update, then {"state": ...}.
#include "../src/core/compute_runtime_config.h"
#include "../src/core/compute_runtime_paths.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/machine_compute_preference.h"
#include "../src/core/rl/registry_environment_lookup.h"
#include "../src/core/rl/rl_training_run.h"
#include "../src/core/user_folders.h"
#include "../src/gui/graph_file.h"
#include "route_qualification_test_fixture.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>

namespace {

int Fail(const std::string& why) {
    std::fprintf(stderr, "tool_rl_run_reference: %s\n", why.c_str());
    return 1;
}

nlohmann::json Number(float value) { return std::isnan(value) ? nlohmann::json() : nlohmann::json(value); }

}  // namespace

int main(int argc, char** argv) {
    using namespace cyxwiz;
    if (argc != 3) return Fail("give a graph file and a user profile folder");
    const ScopedUserFoldersOverrideForTesting home(argv[2]);
    std::string error;

    const auto devices = Device::GetAvailableDevices();
    const auto snapshot = test::MakeQualifiedRouteSnapshot(devices);
    if (!SaveRouteQualificationSnapshotAtomic(GetRouteQualificationCachePath(), snapshot, error)) return Fail(error);
    InstallRouteQualificationSnapshot(snapshot);
    ComputeRuntimeConfig config;
    for (const auto& device : devices) {
        if (device.type != DeviceType::CPU) continue;
        PreferredComputeRoute route;
        route.type = device.type;
        route.last_device_id = device.device_id;
        if (device.physical_fingerprint_known) route.physical_fingerprint = device.physical_fingerprint;
        config.preferred_route = route;
    }
    if (!SaveComputeRuntimeConfigAtomic(GetComputeRuntimeConfigPath(), config, error)) return Fail(error);
    if (const auto applied = ApplyMachineComputePreference(); !applied.loaded) return Fail(applied.message);

    rl::UseRegistryEnvironments();
    GraphDocument graph;
    if (!gui::ReadGraphFile(argv[1], graph, error)) return Fail(error);
    const auto compiled = GraphCompiler().Compile(graph.nodes, graph.links, true);
    if (!compiled.is_valid || !compiled.rl) return Fail(compiled.error_message);
    rl::RLTrainingRun run;
    if (!run.Start(compiled.rl, gui::GraphFileText(graph), error)) return Fail(error);
    while (run.Active()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (const auto& m : run.TakeUpdates()) {
        const nlohmann::json line = {{"update", m.update},          {"steps", m.timesteps},
                                     {"episodes", m.episodes},      {"mean_return", Number(m.mean_episode_return)},
                                     {"policy_loss", m.policy_loss}, {"value_loss", m.value_loss},
                                     {"approx_kl", m.approx_kl}};
        std::printf("%s\n", line.dump().c_str());
    }
    const bool finished = run.GetState() == rl::RLTrainingRun::State::Finished;
    std::printf("%s\n", nlohmann::json{{"state", finished ? "finished" : "other"}, {"message", run.Message()}}.dump().c_str());
    return finished ? 0 : 1;
}
