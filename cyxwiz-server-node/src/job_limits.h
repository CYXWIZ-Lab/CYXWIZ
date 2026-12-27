// job_limits.h - what the node's owner allows, asked by every service that takes
// a job (the Engine's connection, the central server's assignment). Set from the
// training settings at start and again whenever they change; a pause and a check
// of the devices come from the owner's commands.
#pragma once

#include <atomic>
#include <cstdint>

namespace cyxwiz::servernode {

struct NodeJobLimits {
    std::atomic<bool> takes_jobs{true};      // training.enabled
    std::atomic<int> max_concurrent_jobs{2};  // training.max_concurrent_jobs
    // Paused by its owner at this time (Unix); 0: not. Whoever had it reserved
    // before goes on to the end of the reservation; nobody else gets in.
    std::atomic<std::int64_t> paused_since{0};
    std::atomic<bool> checking_devices{false};  // the check needs the devices for itself
};

inline NodeJobLimits& JobLimits() {
    static NodeJobLimits limits;
    return limits;
}

inline void SetJobLimits(bool takes_jobs, int max_concurrent_jobs) {
    JobLimits().takes_jobs = takes_jobs;
    JobLimits().max_concurrent_jobs = max_concurrent_jobs > 0 ? max_concurrent_jobs : 1;
}

inline const char* kNodeStopsRefusal = "This node is stopping.";
inline const char* kNodeTakesNoJobsRefusal = "This node's owner has turned training jobs off (training.enabled)";
inline const char* kNodePausedRefusal = "This node's owner has paused it. It takes no new job until they resume";
inline const char* kNodeChecksDevicesRefusal =
    "This node is checking its devices and takes no job until that is done. Try again in some minutes";

}  // namespace cyxwiz::servernode
