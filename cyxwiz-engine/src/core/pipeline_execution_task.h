#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "operator_figures.h"

namespace cyxwiz {

class AsyncTask;
class PipelineExecutor;
enum class PipelineNodeExecutionEvent : uint8_t;

struct PipelineExecutionSnapshot {
    std::map<int, PipelineNodeExecutionEvent> node_states;
    std::map<int, std::string> node_status;
};

class PipelineExecutionTracker {
public:
    void Record(int node_id,
                PipelineNodeExecutionEvent event,
                const std::string& status);
    PipelineExecutionSnapshot GetSnapshot() const;
    // One editor consumes changes. Other readers can still inspect GetSnapshot.
    bool ReadEditorSnapshot(PipelineExecutionSnapshot& out, bool force);
    // Figures steps reported about their own runs, in order; `from` skips
    // the ones already read.
    void RecordFigures(const OperatorFigures& figures);
    std::vector<OperatorFigures> GetFigures(size_t from) const;

private:
    mutable std::mutex mutex_;
    PipelineExecutionSnapshot snapshot_;
    bool editor_dirty_ = false;
    std::vector<OperatorFigures> figures_;
};

struct PipelineExecutionSubmission {
    uint64_t task_id = 0;
    std::shared_ptr<PipelineExecutor> executor;
    std::shared_ptr<PipelineExecutionTracker> tracker;
    // Keep the result observable even after the 100-entry task history rolls over.
    std::shared_ptr<AsyncTask> task;
};

// Submit one pipeline snapshot to the shared background task system. The
// returned executor owns runtime/deployment state while AsyncTaskManager owns
// execution progress, cancellation, and recent-task visibility.
// `owner` (optional) scopes the task's lifetime to the submitting editor or
// session: AsyncTaskManager::CancelOwnedBy(owner) cancels it and discards
// its queued main-thread delivery when that owner closes.
PipelineExecutionSubmission SubmitPipelineExecutionTask(
    const std::string& task_name,
    std::string pipeline_json,
    std::shared_ptr<PipelineExecutor> executor = nullptr,
    std::shared_ptr<const void> owner = nullptr);

bool IsPipelineExecutionTaskActive(uint64_t task_id);

} // namespace cyxwiz
