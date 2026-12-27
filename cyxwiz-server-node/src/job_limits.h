// job_limits.h - what the node's owner allows, asked by every service that takes
// a job (the Engine's connection, the central server's assignment). Set from the
// training settings at start and again whenever they change.
#pragma once

#include <atomic>

namespace cyxwiz::servernode {

struct NodeJobLimits {
    std::atomic<bool> takes_jobs{true};      // training.enabled
    std::atomic<int> max_concurrent_jobs{2};  // training.max_concurrent_jobs
};

inline NodeJobLimits& JobLimits() {
    static NodeJobLimits limits;
    return limits;
}

inline void SetJobLimits(bool takes_jobs, int max_concurrent_jobs) {
    JobLimits().takes_jobs = takes_jobs;
    JobLimits().max_concurrent_jobs = max_concurrent_jobs > 0 ? max_concurrent_jobs : 1;
}

inline const char* kNodeTakesNoJobsRefusal = "This node's owner has turned training jobs off (training.enabled)";

}  // namespace cyxwiz::servernode
