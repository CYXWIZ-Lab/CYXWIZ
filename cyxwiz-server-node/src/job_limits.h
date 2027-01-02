// job_limits.h - what the node's owner allows, asked by every service that takes
// a job (the Engine's connection, the central server's assignment). Set from the
// training settings at start and again whenever they change; whether the node is
// offline and a check of the devices come from the owner's commands.
#pragma once

#include <atomic>
#include <cstdint>

namespace cyxwiz::servernode {

struct NodeJobLimits {
    std::atomic<bool> takes_jobs{true};      // training.enabled
    std::atomic<int> max_concurrent_jobs{2};  // training.max_concurrent_jobs
    // Offline by its owner's choice since this time (Unix); 0: not. Whoever had it reserved
    // before goes on to the end of the reservation; nobody else gets in.
    std::atomic<std::int64_t> offline_since{0};
    std::atomic<bool> checking_devices{false};  // the check needs the devices for itself
    // The owner's own programs keep the lent card busy since this time (Unix); 0: they do not.
    // Nobody new is offered the machine then, unless its owner wants that. Who has it stays.
    std::atomic<std::int64_t> own_work_since{0};
    std::atomic<bool> offered_while_in_use{false};  // training.offered_while_in_use
    std::atomic<bool> jobs_are_open{false};  // where they could be closed in, and jobs.closed_in says no

    bool BusyWithOwnWork() const { return own_work_since > 0 && !offered_while_in_use; }
};

inline NodeJobLimits& JobLimits() {
    static NodeJobLimits limits;
    return limits;
}

inline void SetJobLimits(bool takes_jobs, int max_concurrent_jobs, bool offered_while_in_use = false) {
    JobLimits().takes_jobs = takes_jobs;
    JobLimits().max_concurrent_jobs = max_concurrent_jobs > 0 ? max_concurrent_jobs : 1;
    JobLimits().offered_while_in_use = offered_while_in_use;
}

inline const char* kNodeStopsRefusal = "This node is stopping.";
inline const char* kNodeTakesNoJobsRefusal = "This node's owner has turned training jobs off (training.enabled)";
inline const char* kNodeOfflineRefusal = "This node is offline by its owner's choice. It takes no new job until they go online again";
inline const char* kNodeChecksDevicesRefusal =
    "This node is checking its devices and takes no job until that is done. Try again in some minutes";

}  // namespace cyxwiz::servernode
