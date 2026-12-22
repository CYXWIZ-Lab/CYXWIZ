#include "graph_job_memory_probe.h"

#include "probe_diagnostics.h"
#include "training_activity.h"
#include "training_scratch_directory.h"

#include <arrayfire.h>

#include <atomic>
#include <filesystem>

namespace cyxwiz {
namespace {

std::uint64_t AllocatedDeviceBytes() {
    size_t alloc_bytes = 0, alloc_buffers = 0, lock_bytes = 0, lock_buffers = 0;
    af::deviceMemInfo(&alloc_bytes, &alloc_buffers, &lock_bytes, &lock_buffers);
    return alloc_bytes;
}

}  // namespace

GraphJobMemoryProbe ProbeGraphJobMemory(GraphTrainingJobRequest request) {
    GraphJobMemoryProbe probe;
    TrainingActivity activity(TrainingActivity::Kind::Probe);
    if (!activity) {
        probe.busy = true;
        probe.error = "Waiting for local training to finish";
        return probe;
    }
    TrainingScratchDirectory scratch;
    if (scratch.path().empty()) {
        probe.error = "cannot create a private job memory probe directory";
        probe.failure = TrainingFailureKind::Internal;
        return probe;
    }
    ScopedProbeDiagnostics diagnostics(scratch.path());
    request.epochs_override = 1;
    request.checkpoint_dir_override = scratch.path().string();
    request.resume_checkpoint_root.clear();
    request.resume_from.clear();
    request.resume_checkpoint_every_steps = 0;

    af::Backend backend = AF_BACKEND_DEFAULT;
    int device_id = -1;
    bool route_changed = false;
    std::uint64_t before = 0;
    std::uint64_t after = 0;
    std::atomic<int> steps{0};
    GraphTrainingJobCallbacks callbacks;
    // The model and optimizer are built when training starts, so the
    // baseline is taken after a device garbage collection at on_start and
    // the peak after the first step (the memory manager keeps its buffers).
    callbacks.on_start = [&](int, int) {
        backend = af::getActiveBackend();
        device_id = af::getDevice();
        af::deviceGC();
        before = AllocatedDeviceBytes();
    };
    callbacks.on_batch = [&](int, int, int, float, float) {
        if (steps.fetch_add(1) == 0) {
            route_changed = backend != af::getActiveBackend() || device_id != af::getDevice();
            if (route_changed) return;
            af::sync();
            after = AllocatedDeviceBytes();
        }
    };
    callbacks.should_cancel = [&] { return steps.load() >= 1; };

    const auto run = RunGraphTrainingJob(request, callbacks);
    if (!run.ok && !run.cancelled) {
        probe.error = run.error;
        probe.failure = run.failure;
        return probe;
    }
    if (route_changed) {
        probe.error = "the device changed during the memory measurement";
        probe.failure = TrainingFailureKind::DeviceError;
        return probe;
    }
    if (steps.load() == 0) {
        probe.error = "the job trained no step to measure";
        probe.failure = TrainingFailureKind::DataError;
        return probe;
    }
    probe.training_bytes = after > before ? after - before : 0;
    auto trace = TrainingTraceCollector::LatestDeviceTrace();
    probe.backend = std::move(trace.effective_backend);
    probe.device_name = std::move(trace.effective_device_name);
    probe.ok = true;
    return probe;
}

}  // namespace cyxwiz
