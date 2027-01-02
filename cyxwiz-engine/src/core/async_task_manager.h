#pragma once

#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <unordered_map>

namespace cyxwiz {

// Forward declarations
class AsyncTask;

// Task priority levels
enum class TaskPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3
};

// Task state
enum class TaskState {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled
};

// Progress callback type
using ProgressCallback = std::function<void(float progress, const std::string& message)>;
using CompletionCallback = std::function<void(bool success, const std::string& error)>;

// Task info for UI display
struct TaskInfo {
    uint64_t id = 0;
    std::string name;
    std::string description;
    TaskState state = TaskState::Pending;
    float progress = 0.0f;
    std::string status_message;
    std::string error_message;
    bool cancellable = true;
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point end_time;
};

// Base class for async tasks
class AsyncTask {
public:
    AsyncTask(const std::string& name, bool cancellable = true);
    virtual ~AsyncTask() = default;

    // Execute the task (called on worker thread)
    virtual void Execute() = 0;

    // Task identification
    uint64_t GetId() const { return id_; }
    const std::string& GetName() const { return name_; }

    // State management
    TaskState GetState() const { return state_.load(); }
    float GetProgress() const { return progress_.load(); }
    // Callers can keep a message while a worker updates the task.
    std::string GetStatusMessage() const;
    std::string GetErrorMessage() const;
    bool IsCancellable() const { return cancellable_; }

    // Cancel request
    void RequestCancel();
    bool IsCancelRequested() const { return cancel_requested_.load(); }
    void SetCancellationCallback(std::function<void()> callback);

    // Callbacks
    void SetProgressCallback(ProgressCallback callback);
    void SetCompletionCallback(CompletionCallback callback);

    // Lifetime scope for main-thread delivery. A bound completion is delivered
    // only while the owner token (a panel, editor or project session) is still
    // alive; once the owner is gone the completion is discarded on the UI
    // thread instead of reaching destroyed state. Unbound tasks keep the
    // previous always-deliver behaviour.
    void BindOwner(std::weak_ptr<const void> owner);
    bool HasOwner() const { return owned_; }

    // Get task info for UI
    virtual TaskInfo GetInfo() const;

    // A graph preparation task starts its trace after checking the source.
    // Other tasks keep the trace identity captured at submission.
    void BeginTrainingTrace(const std::string& run_id);
    // Bind before submission. Concurrent UI jobs can be observed, but cannot own training status.
    void AttachTrainingTrace(long long start) { training_owner_.store(start); }
    long long TraceStart() const { return trace_start_.load(); }

protected:
    // Call from Execute() with overall task progress in [0, 1]. Values are
    // clamped, non-finite values are ignored, and displayed progress is
    // monotonic across nested phases.
    void ReportProgress(float progress, const std::string& message = "");

    // Call from Execute() to check if should stop
    bool ShouldStop() const { return cancel_requested_.load(); }

    // Mark task as complete or failed
    void MarkCompleted(
        const std::string& message = "Completed",
        const std::string& status = "completed");
    void MarkCancelled(const std::string& message = "Cancelled");
    void MarkFailed(const std::string& error);

private:
    friend class AsyncTaskManager;
    void Trace(const char* stage, float progress, const std::string& message,
               const std::string& status, bool unsuccessful = false) const;
    std::atomic<long long> trace_start_{0};
    std::atomic<long long> training_owner_{0};
    bool owns_preparation_ = false;  // only read on worker failure/cancellation

    // Runs after execution, skipped dispatch or rejection, outside manager locks.
    virtual void ReleaseWork() {}

    uint64_t id_;
    std::string name_;
    bool cancellable_;

    std::atomic<TaskState> state_{TaskState::Pending};
    std::atomic<float> progress_{0.0f};
    std::atomic<bool> cancel_requested_{false};

    mutable std::mutex message_mutex_;
    std::string status_message_;
    std::string error_message_;

    std::shared_ptr<const ProgressCallback> progress_callback_;
    CompletionCallback completion_callback_;
    std::function<void()> cancellation_callback_;
    bool cancellation_delivered_ = false;
    std::weak_ptr<const void> owner_;
    bool owned_ = false;

    std::chrono::steady_clock::time_point start_time_;
    std::chrono::steady_clock::time_point end_time_;

    static std::atomic<uint64_t> next_id_;
};

class LambdaTask;

// Thread pool for executing async tasks
class AsyncTaskManager {
public:
    // Singleton access
    static AsyncTaskManager& Instance();

    // Initialize with number of worker threads (0 = auto)
    void Initialize(size_t num_threads = 0);

    struct ShutdownReport {
        size_t queued_cancelled = 0;          // retired without running
        size_t running_cancel_requested = 0;  // cooperative; may still finish
        size_t callbacks_discarded = 0;       // main-thread deliveries dropped
        bool drained = true;                  // every worker retired in time
        std::vector<std::string> unfinished_tasks;  // still running at return
    };

    // Orderly stop, in this order: reject new work, retire queued tasks as
    // Cancelled without running them, request cancellation of running tasks,
    // wait up to drain_timeout for the workers to retire, then discard every
    // main-thread callback (their UI owners are about to go away). A task
    // that ignores cancellation cannot block process exit: its worker is
    // released and the task is named in the report. Shutdown ends the
    // current generation: nothing started under it is delivered afterwards.
    // It is a phase, not a terminal state: a later Submit re-initializes a
    // fresh generation, as before. Idempotent when not initialized.
    ShutdownReport Shutdown(
        std::chrono::milliseconds drain_timeout = std::chrono::seconds(5));
    // Final process teardown. Panel and plugin destructors may still submit
    // work after the pool drains. Keep rejecting it until process exit.
    ShutdownReport ShutdownForExit(std::chrono::milliseconds drain_timeout);
    bool IsShuttingDown() const { return shutting_down_.load(); }

    // Submit a task
    uint64_t Submit(std::shared_ptr<AsyncTask> task, TaskPriority priority = TaskPriority::Normal);

    // Cancel a task
    bool Cancel(uint64_t task_id);
    void CancelAll();

    // Owner close: request cancellation of every active task bound to this
    // owner and discard its queued main-thread callbacks. Returns the number
    // of cancel requests issued. Cancellation stays cooperative for running
    // work; nothing bound to the owner is delivered afterwards.
    size_t CancelOwnedBy(const std::shared_ptr<const void>& owner);

    // Get task info
    std::shared_ptr<AsyncTask> GetTask(uint64_t task_id);
    // Running and pending tasks, oldest first (a steady order on screen).
    std::vector<TaskInfo> GetActiveTasks() const;
    uint64_t FindActiveTaskId(const std::string& name) const;
    // Capture list membership once so a task cannot appear on both sides
    // when it finishes during a frame.
    struct TaskListSnapshot {
        std::vector<TaskInfo> active;
        std::vector<TaskInfo> finished;
        size_t finished_total = 0;
    };
    TaskListSnapshot GetTaskList(size_t finished_limit) const;
    // The `count` most recently finished tasks (completed, failed or
    // cancelled), newest first; running tasks never take their places.
    std::vector<TaskInfo> GetFinishedTasks(size_t count) const;
    // How many finished tasks the history holds (it keeps the last 100).
    size_t GetFinishedTaskCount() const;

    // Check if any tasks are running
    bool HasActiveTasks() const;
    size_t GetActiveTaskCount() const;

    // Process completed task callbacks (call from main thread)
    void ProcessCompletedCallbacks();

    // Queue work that must run on the main/UI thread. The main loop drains
    // this through ProcessCompletedCallbacks(). The owned overload is skipped
    // if the owner is gone by delivery time, and dropped by CancelOwnedBy().
    // Managed tasks retain their original generation, including synchronous
    // helpers and nested RunHere calls. Other callers use the current one;
    // this task context does not propagate to separately created threads.
    void PostToMainThread(std::function<void()> callback);
    void PostToMainThread(std::weak_ptr<const void> owner,
                          std::function<void()> callback);

    // Convenience method to run a simple function async. A live `owner`
    // scopes the task like AsyncTask::BindOwner (see CancelOwnedBy).
    template<typename Func>
    uint64_t RunAsync(const std::string& name, Func&& func,
                      ProgressCallback progress_cb = nullptr,
                      CompletionCallback completion_cb = nullptr,
                      std::weak_ptr<const void> owner = {});

    // Runs `func` now on the calling thread, listed in Background Tasks like
    // any task: for work that must stay on a thread of its own (the Python
    // worker's variable reads). Returns how it ended.
    TaskState RunHere(const std::string& name, std::function<void(LambdaTask&)> func, bool cancellable = true);

private:
    // Runs a task on this thread: the cancel gate, the body, its end state.
    void ExecuteTask(const std::shared_ptr<AsyncTask>& task, uint64_t generation);
    AsyncTaskManager() = default;
    ~AsyncTaskManager();

    AsyncTaskManager(const AsyncTaskManager&) = delete;
    AsyncTaskManager& operator=(const AsyncTaskManager&) = delete;

    struct MainThreadCallback {
        uint64_t generation = 0;
        bool owned = false;
        std::weak_ptr<const void> owner;
        const void* owner_key = nullptr;  // identity while the owner lives
        std::function<void()> callback;
    };

    ShutdownReport ShutdownImpl(std::chrono::milliseconds drain_timeout, bool exiting);
    void WorkerThread();
    CompletionCallback RetireTask(const std::shared_ptr<AsyncTask>& task);
    void EnqueueMainThread(MainThreadCallback callback, uint64_t generation);

    std::vector<std::thread> workers_;
    std::atomic<bool> shutdown_{false};
    std::atomic<bool> shutting_down_{false};
    // Each Initialize() is a generation; work started under an earlier one
    // (a worker released by a timed-out Shutdown) may never deliver into it.
    std::atomic<uint64_t> generation_{0};
    std::mutex worker_exit_mutex_;
    std::condition_variable worker_exit_cv_;
    size_t live_workers_ = 0;

    // Task queue with priority
    struct PrioritizedTask {
        std::shared_ptr<AsyncTask> task;
        TaskPriority priority;

        bool operator<(const PrioritizedTask& other) const {
            return priority < other.priority;
        }
    };

    mutable std::mutex queue_mutex_;
    std::priority_queue<PrioritizedTask> task_queue_;
    std::condition_variable queue_cv_;

    // Active and completed tasks
    mutable std::mutex tasks_mutex_;
    std::unordered_map<uint64_t, std::shared_ptr<AsyncTask>> active_tasks_;
    std::vector<std::shared_ptr<AsyncTask>> completed_tasks_;

    // Callbacks to process on main thread
    mutable std::mutex callback_mutex_;
    std::queue<MainThreadCallback> pending_callbacks_;

    std::atomic<bool> initialized_{false};
};

// Lambda-based task for convenience
class LambdaTask : public AsyncTask {
public:
    using TaskFunction = std::function<void(LambdaTask&)>;

    LambdaTask(const std::string& name, TaskFunction func, bool cancellable = true);
    void Execute() override;

    // Public access to progress reporting for lambdas
    using AsyncTask::ReportProgress;
    using AsyncTask::ShouldStop;
    using AsyncTask::MarkCompleted;
    using AsyncTask::MarkCancelled;
    using AsyncTask::MarkFailed;

private:
    void ReleaseWork() override { func_ = nullptr; }
    TaskFunction func_;
};

// Template implementation
template<typename Func>
uint64_t AsyncTaskManager::RunAsync(const std::string& name, Func&& func,
                                     ProgressCallback progress_cb,
                                     CompletionCallback completion_cb,
                                     std::weak_ptr<const void> owner) {
    auto task = std::make_shared<LambdaTask>(name,
        [f = std::forward<Func>(func)](LambdaTask& task) {
            try {
                f(task);
                if (!task.IsCancelRequested() &&
                    task.GetState() == TaskState::Running) {
                    task.MarkCompleted();
                }
            } catch (const std::exception& e) {
                task.MarkFailed(e.what());
            }
        });

    if (progress_cb) {
        task->SetProgressCallback(std::move(progress_cb));
    }
    if (completion_cb) {
        task->SetCompletionCallback(std::move(completion_cb));
    }
    if (owner.lock()) {
        task->BindOwner(std::move(owner));
    }

    return Submit(task);
}

} // namespace cyxwiz
