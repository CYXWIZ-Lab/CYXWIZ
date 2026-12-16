#include "runtime_log_run_context.h"

#include "execution_device_context.h"

#include <utility>

namespace cyxwiz {

namespace {
thread_local RuntimeLogRunContext* g_current_run_context = nullptr;
thread_local uint64_t g_current_task_id = 0;
}

const RuntimeLogRunContext* CurrentRuntimeLogRunContext() { return g_current_run_context; }

uint64_t CurrentRuntimeLogTaskId() { return g_current_task_id; }

ScopedRuntimeLogTaskId::ScopedRuntimeLogTaskId(uint64_t task_id) : previous_(g_current_task_id) {
    g_current_task_id = task_id;
}

ScopedRuntimeLogTaskId::~ScopedRuntimeLogTaskId() { g_current_task_id = previous_; }

ScopedRuntimeLogRunContext::ScopedRuntimeLogRunContext(std::string run_id, uint64_t task_id)
    : previous_(g_current_run_context) {
    context_.run_id = std::move(run_id);
    context_.task_id = task_id;
    g_current_run_context = &context_;
}

ScopedRuntimeLogRunContext::~ScopedRuntimeLogRunContext() { g_current_run_context = previous_; }

void ScopedRuntimeLogRunContext::SetDevice(const ExecutionDeviceContext& device) {
    SetDevice(device.effective_backend, device.effective_device_id, device.device_name);
}

void ScopedRuntimeLogRunContext::SetDevice(std::string backend, int device_id, std::string device_name) {
    context_.backend = std::move(backend);
    context_.device_id = device_id;
    context_.device_name = std::move(device_name);
}

}  // namespace cyxwiz
