#pragma once

// One part of a run's compute path as it ran: a learner's networks, its Adam
// step, a PPO op, or the layers of one operation family of a model graph.
// The reinforcement learning trainers build theirs from their dispatch tally
// (rl/rl_common.h); a model graph's run builds one per family from its tally
// (compute_path_record.h). GUI-free, no ArrayFire.

#include <cstdint>
#include <string>

namespace cyxwiz {

struct ComputePathPart {
    std::string what;                     // "networks", "Adam", "PPO sample"; a graph: the layer kinds ("LSTM")
    std::string provider_id;              // the provider that runs it; empty: ArrayFire
    bool mixed = false;                   // the provider runs it, and some calls ran on ArrayFire
    std::string reason;                   // why ArrayFire (BackendFallbackReasonName), where a code exists
    std::string detail;                   // why ArrayFire, in words
    std::string arrayfire = "ArrayFire";  // how it runs there ("ArrayFire, per tensor")
    // For the run's record (compute_path_record.h): the operation family of
    // the registry of record this part belongs to (GpuOperationFamilyName),
    // and what the provider dispatch counted for it. not_served counts
    // reports, not calls: the dispatch reports it once per op and run.
    std::string family;
    uint64_t ran = 0;
    uint64_t declined = 0;
    uint64_t failed = 0;
    uint64_t not_served = 0;
    // The part did no work in this run (a learner that ended before its first
    // optimizer step): neither its provider nor ArrayFire ran it, so the
    // record does not judge it. `detail` says why in words.
    bool idle = false;
};

}  // namespace cyxwiz
