// node_devices.h - this machine's devices as its owner sees them: which passed
// their check, how fast each trains, and what is lent of it. One list for the
// window, the terminal and the commands.
#pragma once

#include "core/lent_devices.h"
#include "core/machine_capability.h"
#include "core/node_memory.h"
#include "core/system_metrics.h"

#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

struct NodeDevice {
    // Its name, and what the owner chose; of one never chosen what the node
    // would lend: all but a quarter, at most 2 GB, of a card's memory, or of the
    // processor's threads all but a quarter, at most 2 (all where a part cannot
    // be lent).
    ChosenDevice choice;
    int threads_total = 0;  // the processor's
    // What a job gets of a lent card: the memory chosen above, and never more than
    // the path that jobs use has. A driver can count more than that path can use.
    std::uint64_t memory_for_jobs_mb = 0;

    enum class Check { NotChecked, Passed, Failed };
    Check check = Check::NotChecked;
    std::string problem;                 // why the check, or the speed test after it, failed
    std::string path;                    // what jobs use it through: "OpenCL"; empty: nothing yet
    double tokens_per_second = 0.0;      // through that path; 0: not measured
    // Where the node closes jobs in: what they use it through then; empty: nothing works that way
    std::string closed_in_path;
    bool closed_in_tried = false;  // a small training ran that way; else nobody has tried it yet
    // A better path, or the only one, that does not work closed in. Jobs use it only by the owner's word
    std::string open_path;
    std::string open_because;  // why it does not
};

// The cards among what the compute libraries know, each once: CUDA and OpenCL both
// list a card, and one library lists two cards of one name twice.
std::vector<ChosenDevice> CardsOf(const std::vector<NodeDeviceMemory>& known);

// The card that jobs train on through `path`, as the counters of Windows call it
// (GPUMetrics::counted_as); empty: it is the processor, or not known. `cards`: those of this
// machine. By name, as below: of several with one name the first is taken for the first.
std::string LentCard(const LentPath& path, const std::vector<ChosenDevice>& chosen, const std::vector<GPUMetrics>& cards);

// `found`: the machine's devices, cards first; only name, kind, number and
// memory count. `chosen`: the owner's last choice, matched by name. `trials`: of its paths
// closed in; null: this node closes no job in.
std::vector<NodeDevice> DescribeDevices(const std::vector<ChosenDevice>& found, int processor_threads,
                                        const std::vector<ChosenDevice>& chosen,
                                        const cyxwiz::MachineCapability& machine, const PathTrials* trials = nullptr);

}  // namespace cyxwiz::servernode::core
