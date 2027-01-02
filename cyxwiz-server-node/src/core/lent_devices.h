// lent_devices.h - what this node's owner lends, as the paths jobs train on.
//
// The owner chooses devices (a graphics card, the processor); a job trains on a
// compute path (arrayfire_cuda:0). A card can have several paths, and only one
// that passed this machine's check is used.
#pragma once

#include "core/machine_capability.h"
#include "core/path_trial.h"
#include "core/route_qualification_snapshot.h"

#include <cyxwiz/device_type.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

// Allocation device types, as DeviceAllocation::device_type carries them to the
// central server, which routes jobs by them.
constexpr int kAllocCpu = 0;
constexpr int kAllocCuda = 1;
constexpr int kAllocOpenCl = 2;
constexpr int kAllocMetal = 3;
constexpr int kAllocNone = -1;

// oneAPI devices are registered as OpenCL until the protocol carries oneAPI;
// Vulkan is not a training runtime here.
int AllocationTypeOf(cyxwiz::DeviceType type);

// A device of this machine as the owner sees it, in the order of the window.
struct OfferedDevice {
    bool gpu = false;
    std::string name;
    bool lent = false;
    std::uint64_t memory_total_mb = 0;  // a card's; 0: not given
    std::uint64_t memory_lent_mb = 0;
    bool not_closed_in = false;  // its owner lends it also where jobs on it cannot be closed in
};

// A path on a lent device that passed this machine's check.
struct LentPath {
    cyxwiz::DeviceType type = cyxwiz::DeviceType::CPU;
    int device_id = 0;
    bool gpu = false;
    std::uint64_t memory_mb = 0;  // what its owner lends of a card's; 0: no limit
    std::size_t device = 0;       // its place in the owner's choice
    bool open = false;            // jobs on it are not closed in, by its owner's word
};

struct LentChoice {
    std::vector<LentPath> paths;                // on lent devices, the best for training first
    std::vector<std::optional<LentPath>> best;  // for each offered device; empty: not lent
    std::string refusal;                        // why the choice cannot be taken over; empty: it can
    std::string next_step;                      // and what its owner can do
    // For each offered device: it passed its check, and none of its paths works closed in. So it
    // is lent only by its owner's word.
    std::vector<bool> only_open;
};

// One name for one device: ArrayFire writes "NVIDIA_GeForce_GTX_1050_Ti", the
// system "NVIDIA GeForce GTX 1050 Ti".
std::string NameKey(const std::string& name);

// This machine's paths as jobs may use them: one that fails the training
// benchmark, or stops it, is not certified for jobs, though its check passed.
std::vector<cyxwiz::RouteQualificationRecord> PathsForJobs(const cyxwiz::MachineCapability& machine);

// What was tried of this machine as it is now, out of `remembered`
PathTrials TrialsOf(const cyxwiz::MachineCapability& machine, const PathTrials& remembered);
const PathTrial* TrialOf(const PathTrials& trials, cyxwiz::DeviceType type, int device_id);  // null: nobody tried
// Takes over what came of trying a path; `why` empty: it trains closed in.
void Remember(PathTrials& trials, const cyxwiz::MachineCapability& machine, const cyxwiz::RouteQualificationRecord& route,
              const std::string& why);
void Forget(PathTrials& trials, cyxwiz::DeviceType type, int device_id);

// The offered device behind each path, by its place in `offered`; -1: not known.
std::vector<int> DevicesBehind(const std::vector<OfferedDevice>& offered,
                               const std::vector<cyxwiz::RouteQualificationRecord>& routes);

// Which paths a choice of devices opens. A device is known by its name; of
// several with one name the first is the first path of each backend, and so on.
// A path that failed its trial opens only where the owner said so and no path of the device
// works as well closed in; jobs on it are then not. `trials` empty: this node closes no job in,
// or tried nothing.
LentChoice ResolveLentDevices(const std::vector<OfferedDevice>& offered,
                              const std::vector<cyxwiz::RouteQualificationRecord>& routes, const PathTrials& trials = {});

// The choice this process works with, for every thread: at least one path, or
// nothing while the owner has not chosen since the daemon started.
void SetLentPaths(std::vector<LentPath> paths);
std::optional<std::vector<LentPath>> GetLentPaths();
// Whether jobs on this path start without being closed in, by its owner's word
bool LentOpen(cyxwiz::DeviceType type, int device_id);
// That word is over, at once: others can get the machine after this, and who has it still may not
// gain by it. A job on such a path cannot begin then.
void EndLentOpen();

// Why what the owner lent before cannot be lent now. No job gets in meanwhile:
// it would train on a device its owner did not lend. Empty: nothing is in the
// way. SetLentPaths clears it.
void SetLentProblem(std::string problem);
std::string LentProblem();

// The program that trains jobs, by its full path. Without it (a virus scanner can take it
// away at any time) every job would fail, so no job gets in and nobody is offered this node.
// `not_closed_in`: why it does not start closed in here, which is as bad.
void SetJobProgram(std::filesystem::path program, std::string not_closed_in = {});
struct JobProgramTrouble {
    std::string why;        // empty: there is none
    std::string next_step;  // what its owner can do
};
JobProgramTrouble JobProgramProblem();

// The memory of this machine's devices, read once at start: reading it again
// could switch the backend under a running job.
struct NodeDeviceMemory {
    cyxwiz::DeviceType type = cyxwiz::DeviceType::CPU;
    int device_id = 0;
    std::uint64_t bytes = 0;
    std::string name;
    bool gpu = false;
};
void SetNodeDeviceMemory(std::vector<NodeDeviceMemory> devices);
std::vector<NodeDeviceMemory> GetNodeDeviceMemory();
std::uint64_t NodeDeviceBytes(cyxwiz::DeviceType type, int device_id);  // 0: not known
std::string NodeDeviceName(cyxwiz::DeviceType type, int device_id);     // empty: not known

// What the owner lends of that memory; all of it while nothing is chosen.
std::uint64_t LentDeviceBytes(cyxwiz::DeviceType type, int device_id);

}  // namespace cyxwiz::servernode::core
