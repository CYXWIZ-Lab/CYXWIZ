#pragma once

// The run a thread is working for, so every log line the thread writes
// carries the run, its task and its device (the Logs tab groups rows by
// run and shows these in the details). Thread-local: a training run sets
// it on its own thread for as long as Train runs; lines from other threads
// stay unattributed.

#include <cstdint>
#include <string>

namespace cyxwiz {

struct ExecutionDeviceContext;

struct RuntimeLogRunContext {
    std::string run_id;
    uint64_t task_id = 0;
    std::string backend;
    int device_id = -1;
    std::string device_name;
};

// The calling thread's context, or nullptr when no run is set.
const RuntimeLogRunContext* CurrentRuntimeLogRunContext();

// The task the calling thread is executing (AsyncTaskManager sets it around
// a task body), 0 off a task thread. Every log line from the thread carries
// it, run or not.
uint64_t CurrentRuntimeLogTaskId();
class ScopedRuntimeLogTaskId {
public:
    explicit ScopedRuntimeLogTaskId(uint64_t task_id);
    ~ScopedRuntimeLogTaskId();
    ScopedRuntimeLogTaskId(const ScopedRuntimeLogTaskId&) = delete;
    ScopedRuntimeLogTaskId& operator=(const ScopedRuntimeLogTaskId&) = delete;

private:
    uint64_t previous_ = 0;
};

// Sets the calling thread's context for its lifetime and restores the
// previous one after. A run opens one scope as soon as it has an id and
// fills the device in when the device is bound.
class ScopedRuntimeLogRunContext {
public:
    explicit ScopedRuntimeLogRunContext(std::string run_id, uint64_t task_id = 0);
    ~ScopedRuntimeLogRunContext();
    ScopedRuntimeLogRunContext(const ScopedRuntimeLogRunContext&) = delete;
    ScopedRuntimeLogRunContext& operator=(const ScopedRuntimeLogRunContext&) = delete;

    void SetDevice(const ExecutionDeviceContext& device);
    void SetDevice(std::string backend, int device_id, std::string device_name);

private:
    RuntimeLogRunContext* previous_ = nullptr;
    RuntimeLogRunContext context_;
};

}  // namespace cyxwiz
