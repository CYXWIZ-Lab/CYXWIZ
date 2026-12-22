#include "pipeline_execution_task.h"

#include "async_task_manager.h"
#include "pipeline_executor.h"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

void PipelineExecutionTracker::Record(
    int node_id,
    PipelineNodeExecutionEvent event,
    const std::string& status) {
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_.node_states[node_id] = event;
    snapshot_.node_status[node_id] = status;
    editor_dirty_ = true;
}

PipelineExecutionSnapshot PipelineExecutionTracker::GetSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_;
}

bool PipelineExecutionTracker::ReadEditorSnapshot(PipelineExecutionSnapshot& out, bool force) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!force && !editor_dirty_) return false;
    out = snapshot_;
    editor_dirty_ = false;
    return true;
}

void PipelineExecutionTracker::RecordFigures(const OperatorFigures& figures) {
    std::lock_guard<std::mutex> lock(mutex_);
    figures_.push_back(figures);
}

std::vector<OperatorFigures> PipelineExecutionTracker::GetFigures(size_t from) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (from >= figures_.size()) return {};
    return std::vector<OperatorFigures>(figures_.begin() + static_cast<std::ptrdiff_t>(from), figures_.end());
}

PipelineExecutionSubmission SubmitPipelineExecutionTask(
    const std::string& task_name,
    std::string pipeline_json,
    std::shared_ptr<PipelineExecutor> executor,
    std::shared_ptr<const void> owner) {
    if (!executor) {
        executor = std::make_shared<PipelineExecutor>();
    }

    auto tracker = std::make_shared<PipelineExecutionTracker>();
    auto task = std::make_shared<LambdaTask>(
        task_name,
        [pipeline_json = std::move(pipeline_json), executor,
         weak_tracker = std::weak_ptr<PipelineExecutionTracker>(tracker)](LambdaTask& task) {
            if (task.ShouldStop()) return;

            bool success;
            {
                // The caller can reuse this executor. Detach all observations
                // before publishing a terminal state, also on exceptional exit.
                struct RunCallbacks {
                    PipelineExecutor& executor;
                    ~RunCallbacks() {
                        executor.SetProgressCallback({});
                        executor.SetNodeExecutionCallback({});
                        executor.SetOperatorFiguresCallback({});
                    }
                } callbacks{*executor};
                executor->SetNodeExecutionCallback(
                    [weak_tracker](int id, PipelineNodeExecutionEvent event, const std::string& status) {
                        if (auto current = weak_tracker.lock()) current->Record(id, event, status);
                    });
                executor->SetOperatorFiguresCallback([weak_tracker](const OperatorFigures& figures) {
                    if (auto current = weak_tracker.lock()) current->RecordFigures(figures);
                });
                executor->SetProgressCallback(
                    [&task, weak_executor = std::weak_ptr<PipelineExecutor>(executor)](
                        float progress, const std::string& status) {
                        task.ReportProgress(progress, status);
                        if (task.ShouldStop()) {
                            if (auto current = weak_executor.lock()) current->RequestCancel();
                        }
                    });
                success = executor->ExecutePipeline(pipeline_json);
            }
            if (task.ShouldStop() || executor->IsCancelled()) {
                task.MarkCancelled();
                return;
            }
            if (!success) {
                const std::string error = executor->GetLastError().empty()
                    ? "Pipeline execution failed"
                    : executor->GetLastError();
                throw std::runtime_error(error);
            }
            task.MarkCompleted("Pipeline execution completed");
        });

    task->SetCancellationCallback(
        [weak_executor = std::weak_ptr<PipelineExecutor>(executor)]() {
            if (auto current = weak_executor.lock()) {
                current->RequestCancel();
            }
        });

    if (owner) {
        task->BindOwner(owner);
    }

    PipelineExecutionSubmission submission;
    submission.executor = std::move(executor);
    submission.tracker = std::move(tracker);
    submission.task_id = AsyncTaskManager::Instance().Submit(task);
    submission.task = std::move(task);
    return submission;
}

bool IsPipelineExecutionTaskActive(uint64_t task_id) {
    if (task_id == 0) {
        return false;
    }
    const auto task = AsyncTaskManager::Instance().GetTask(task_id);
    if (!task) {
        return false;
    }
    const auto state = task->GetState();
    return state == TaskState::Pending || state == TaskState::Running;
}

} // namespace cyxwiz
