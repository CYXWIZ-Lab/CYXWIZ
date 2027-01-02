#include "async_task_manager.h"
#include "runtime_log_run_context.h"
#include "training_trace_collector.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <optional>

namespace cyxwiz {
namespace {

thread_local std::optional<uint64_t> task_generation;

// The singleton's execution context follows synchronous calls only. Restore
// it on every exit so nested RunHere and failures preserve the parent's origin.
class ScopedTaskGeneration {
public:
    explicit ScopedTaskGeneration(uint64_t generation)
        : previous_(task_generation) {
        task_generation = generation;
    }
    ~ScopedTaskGeneration() { task_generation = previous_; }
    ScopedTaskGeneration(const ScopedTaskGeneration&) = delete;
    ScopedTaskGeneration& operator=(const ScopedTaskGeneration&) = delete;

private:
    std::optional<uint64_t> previous_;
};

}  // namespace

// Static member initialization
std::atomic<uint64_t> AsyncTask::next_id_{1};

// ============================================================================
// AsyncTask Implementation
// ============================================================================

AsyncTask::AsyncTask(const std::string& name, bool cancellable)
    : id_(next_id_++), name_(name), cancellable_(cancellable) {
}

void AsyncTask::BeginTrainingTrace(const std::string& run_id) {
    trace_start_.store(TrainingTraceCollector::Instance().StartRun(run_id));
    AttachTrainingTrace(TraceStart());
    owns_preparation_ = true;
}

void AsyncTask::Trace(const char* stage, float progress, const std::string& message,
                      const std::string& status, bool unsuccessful) const {
    const auto start = TraceStart();
    if (!start || start != TrainingTraceCollector::Instance().RunStartedNs()) return;
    TrainingTraceEvent event;
    event.task_id = id_;
    event.task_name = name_;
    event.task_stage = event.stage = stage;
    event.task_progress = progress;
    event.training_task = training_owner_.load() == start;
    event.metric_scope = event.training_task ? "task" : "background";
    event.message = message;
    event.status = status;
    TrainingTraceCollector::Instance().RecordTaskEvent(
        std::move(event), start, unsuccessful && owns_preparation_);
}

std::string AsyncTask::GetStatusMessage() const {
    std::lock_guard<std::mutex> lock(message_mutex_);
    return status_message_;
}

std::string AsyncTask::GetErrorMessage() const {
    std::lock_guard<std::mutex> lock(message_mutex_);
    return error_message_;
}

void AsyncTask::RequestCancel() {
    if (cancellable_) {
        std::function<void()> interrupt;
        {
            std::lock_guard<std::mutex> lock(message_mutex_);
            if (cancel_requested_.exchange(true)) return;
            interrupt.swap(cancellation_callback_);
            cancellation_delivered_ = static_cast<bool>(interrupt);
        }
        if (interrupt) interrupt();
        Trace("TaskCancelRequested", progress_.load(), "cancel requested", "cancel_requested");
        spdlog::debug("Cancel requested for task '{}' (ID: {})", name_, id_);
    }
}

void AsyncTask::SetCancellationCallback(std::function<void()> callback) {
    // A query can install its interrupt after the UI requested cancellation.
    // Exactly one side takes the callback, and neither calls it under the lock.
    {
        std::lock_guard<std::mutex> lock(message_mutex_);
        if (!cancel_requested_.load()) {
            cancellation_callback_.swap(callback);
            return;
        }
        if (!callback || cancellation_delivered_) return;
        cancellation_delivered_ = true;
    }
    callback();
}

void AsyncTask::SetProgressCallback(ProgressCallback callback) {
    auto next = callback ? std::make_shared<const ProgressCallback>(std::move(callback)) : nullptr;
    std::lock_guard<std::mutex> lock(message_mutex_);
    progress_callback_.swap(next);
}

void AsyncTask::SetCompletionCallback(CompletionCallback callback) {
    std::lock_guard<std::mutex> lock(message_mutex_);
    completion_callback_.swap(callback);
}

void AsyncTask::BindOwner(std::weak_ptr<const void> owner) {
    owner_ = std::move(owner);
    owned_ = true;
}

TaskInfo AsyncTask::GetInfo() const {
    TaskInfo info;
    info.id = id_;
    info.name = name_;
    info.cancellable = cancellable_;

    {
        std::lock_guard<std::mutex> lock(message_mutex_);
        info.state = state_.load();
        info.progress = progress_.load();
        info.start_time = start_time_;
        info.end_time = end_time_;
        info.status_message = status_message_;
        info.error_message = error_message_;
    }

    return info;
}

void AsyncTask::ReportProgress(float progress, const std::string& message) {
    float normalized = progress_.load();
    if (std::isfinite(progress)) {
        normalized = std::clamp(progress, 0.0f, 1.0f);
    } else {
        spdlog::warn(
            "Task '{}' (ID: {}) ignored non-finite progress value",
            name_, id_);
    }

    // A task's overall progress cannot move backwards when an inner phase
    // restarts or reports a local fraction. Status text may still change.
    float current = progress_.load();
    while (normalized > current &&
           !progress_.compare_exchange_weak(current, normalized)) {
    }

    std::shared_ptr<const ProgressCallback> notify;
    {
        std::lock_guard<std::mutex> lock(message_mutex_);
        if (!message.empty()) status_message_ = message;
        notify = progress_callback_;
    }
    if (notify && *notify) (*notify)(progress_.load(), message);

    Trace("TaskProgress", progress_.load(), message, "running");
}

void AsyncTask::MarkCompleted(
    const std::string& message,
    const std::string& status) {
    {
        std::lock_guard<std::mutex> lock(message_mutex_);
        status_message_ = message;
        end_time_ = std::chrono::steady_clock::now();
        progress_.store(1.0f);
        state_.store(TaskState::Completed);
    }

    Trace("TaskCompleted", 1.0f, message, status);
    spdlog::info("Task '{}' (ID: {}) completed: {}", name_, id_, message);
}

void AsyncTask::MarkCancelled(const std::string& message) {
    {
        std::lock_guard<std::mutex> lock(message_mutex_);
        status_message_ = message;
        end_time_ = std::chrono::steady_clock::now();
        if (state_.load() == TaskState::Pending) start_time_ = end_time_;
        state_.store(TaskState::Cancelled);
    }

    Trace("TaskCancelled", progress_.load(), message, "cancelled", true);
    // A task cancelled before it ran did no work (a dashboard's superseded
    // query, a filter changed again): not worth a line in the Console.
    if (message.rfind("Cancelled before execution", 0) == 0 && message.find("shutting down") == std::string::npos)
        spdlog::debug("Task '{}' (ID: {}) cancelled: {}", name_, id_, message);
    else
        spdlog::info("Task '{}' (ID: {}) cancelled: {}", name_, id_, message);
}

void AsyncTask::MarkFailed(const std::string& error) {
    {
        std::lock_guard<std::mutex> lock(message_mutex_);
        error_message_ = error;
        status_message_ = "Failed: " + error;
        end_time_ = std::chrono::steady_clock::now();
        state_.store(TaskState::Failed);
    }

    Trace("TaskFailed", progress_.load(), error, "failed", true);
    spdlog::error("Task '{}' (ID: {}) failed: {}", name_, id_, error);
}

// ============================================================================
// LambdaTask Implementation
// ============================================================================

LambdaTask::LambdaTask(const std::string& name, TaskFunction func, bool cancellable)
    : AsyncTask(name, cancellable), func_(std::move(func)) {
}

void LambdaTask::Execute() {
    // Run once, then drop the function: what it captured (a table, a loaded
    // dataset) is not kept alive by the task history's last 100 tasks.
    TaskFunction func = std::move(func_);
    func_ = nullptr;
    if (func) {
        func(*this);
    }
}

// ============================================================================
// AsyncTaskManager Implementation
// ============================================================================

AsyncTaskManager& AsyncTaskManager::Instance() {
    // The log is made first, so it is still there when a program that never
    // called Shutdown ends and the manager's destructor logs.
    spdlog::default_logger_raw();
    static AsyncTaskManager instance;
    return instance;
}

AsyncTaskManager::~AsyncTaskManager() {
    Shutdown();
}

void AsyncTaskManager::Initialize(size_t num_threads) {
    // Serialize a lazy first submission with the shutdown admission gate.
    std::lock_guard<std::mutex> queue_lock(queue_mutex_);
    if (initialized_ || shutting_down_.load()) {
        return;
    }

    // Auto-detect thread count
    if (num_threads == 0) {
        num_threads = std::max(2u, std::thread::hardware_concurrency());
    }

    spdlog::debug("Initializing AsyncTaskManager with {} worker threads", num_threads);

    shutdown_.store(false);
    generation_.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(worker_exit_mutex_);
        live_workers_ = num_threads;
    }

    // Create worker threads
    for (size_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back(&AsyncTaskManager::WorkerThread, this);
    }

    initialized_ = true;
}

AsyncTaskManager::ShutdownReport AsyncTaskManager::Shutdown(
    std::chrono::milliseconds drain_timeout) {
    return ShutdownImpl(drain_timeout, false);
}

AsyncTaskManager::ShutdownReport AsyncTaskManager::ShutdownForExit(
    std::chrono::milliseconds drain_timeout) {
    return ShutdownImpl(drain_timeout, true);
}

AsyncTaskManager::ShutdownReport AsyncTaskManager::ShutdownImpl(
    std::chrono::milliseconds drain_timeout, bool exiting) {
    ShutdownReport report;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!initialized_ && !exiting) return report;
        shutting_down_.store(true);
    }
    spdlog::info("Shutting down AsyncTaskManager...");

    // 1. Queued work never starts: take it off the queue before any worker
    //    can dispatch it and retire it as Cancelled, like the dispatch gate.
    std::vector<std::shared_ptr<AsyncTask>> queued;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        while (!task_queue_.empty()) {
            queued.push_back(task_queue_.top().task);
            task_queue_.pop();
        }
    }
    for (const auto& task : queued) {
        task->RequestCancel();  // callbacks run outside every manager lock
        task->MarkCancelled("Cancelled before execution: task manager shutting down");
        RetireTask(task);
        ++report.queued_cancelled;
    }

    queued.clear();

    // 2. Running work is asked to stop; it stays cooperative.
    std::vector<std::shared_ptr<AsyncTask>> running;
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        running.reserve(active_tasks_.size());
        for (const auto& [id, task] : active_tasks_) running.push_back(task);
    }
    for (const auto& task : running) {
        if (task->IsCancellable()) {
            task->RequestCancel();
            ++report.running_cancel_requested;
        }
    }

    running.clear();

    // 3. Release the workers and wait, bounded, for them to retire.
    shutdown_.store(true);
    queue_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lock(worker_exit_mutex_);
        report.drained = worker_exit_cv_.wait_for(
            lock, drain_timeout, [this] { return live_workers_ == 0; });
    }
    if (report.drained) {
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    } else {
        // A task that ignores cancellation must not hold process exit
        // hostage. The worker is released; it can still retire its task but
        // can never deliver into a later generation (see EnqueueMainThread).
        {
            std::lock_guard<std::mutex> lock(tasks_mutex_);
            for (const auto& [id, task] : active_tasks_) {
                report.unfinished_tasks.push_back(task->GetName());
            }
        }
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.detach();
        }
        std::string names;
        for (const auto& name : report.unfinished_tasks) {
            names += (names.empty() ? "" : ", ") + name;
        }
        spdlog::warn(
            "AsyncTaskManager shutdown: {} task(s) still running after {} ms "
            "and released without completion: {}",
            report.unfinished_tasks.size(), drain_timeout.count(), names);
    }
    workers_.clear();

    // 4. Captured objects can call back into the manager on destruction.
    // Release them after unlocking, while posts are still rejected.
    {
        std::queue<MainThreadCallback> discarded;
        std::lock_guard<std::mutex> lock(callback_mutex_);
        report.callbacks_discarded += pending_callbacks_.size();
        discarded.swap(pending_callbacks_);
    }

    // 5. History is cleared only when every worker retired; an unfinished
    //    task stays visible as active until its released worker retires it.
    if (report.drained) {
        decltype(active_tasks_) active;
        decltype(completed_tasks_) completed;
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        active.swap(active_tasks_);
        completed.swap(completed_tasks_);
    }

    initialized_ = false;
    // Close this generation: a worker released above can still retire its
    // task, but nothing it produces is delivered into the next generation.
    generation_.fetch_add(1);
    if (!exiting) shutting_down_.store(false);
    spdlog::info(
        "AsyncTaskManager shutdown complete: queued cancelled={}, running "
        "cancel requested={}, callbacks discarded={}, drained={}",
        report.queued_cancelled, report.running_cancel_requested,
        report.callbacks_discarded, report.drained);
    return report;
}

CompletionCallback AsyncTaskManager::RetireTask(const std::shared_ptr<AsyncTask>& task) {
    // Nothing in history needs the work body or callback captures. A worker
    // takes the completion for UI delivery. Other retirement paths discard it.
    CompletionCallback completion;
    std::shared_ptr<const ProgressCallback> progress;
    std::function<void()> interrupt;
    {
        std::lock_guard<std::mutex> lock(task->message_mutex_);
        completion.swap(task->completion_callback_);
        progress.swap(task->progress_callback_);
        interrupt.swap(task->cancellation_callback_);
    }
    task->ReleaseWork();

    // Drop the last reference to the oldest task after releasing tasks_mutex_.
    std::shared_ptr<AsyncTask> evicted;
    std::lock_guard<std::mutex> lock(tasks_mutex_);
    active_tasks_.erase(task->GetId());
    completed_tasks_.push_back(task);

    // Limit completed tasks history
    if (completed_tasks_.size() > 100) {
        evicted = std::move(completed_tasks_.front());
        completed_tasks_.erase(completed_tasks_.begin());
    }
    return completion;
}

void AsyncTaskManager::EnqueueMainThread(MainThreadCallback callback,
                                         uint64_t generation) {
    if (!callback.callback) {
        return;
    }
    std::lock_guard<std::mutex> lock(callback_mutex_);
    // Validate under the same lock as shutdown's queue drain: a post cannot
    // pass validation, pause, then insert after that drain.
    if (shutting_down_.load() || generation != generation_.load()) {
        spdlog::debug("AsyncTaskManager dropped a main-thread callback from a retired generation");
        return;
    }
    callback.generation = generation;
    pending_callbacks_.push(std::move(callback));
}

uint64_t AsyncTaskManager::Submit(std::shared_ptr<AsyncTask> task, TaskPriority priority) {
    task->trace_start_.store(TrainingTraceCollector::Instance().RunStartedNs());
    uint64_t task_id = task->GetId();
    const auto reject = [this, &task, task_id] {
        // Nothing submitted while Shutdown runs is executed; the task is kept
        // in history so a caller that polls its state sees a truthful end.
        task->MarkCancelled("Rejected: task manager is shutting down");
        RetireTask(task);
        return task_id;
    };

    if (shutting_down_.load()) {
        return reject();
    }

    if (!initialized_) {
        Initialize();
    }

    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        active_tasks_[task_id] = task;
    }

    {
        // Checked again under the queue lock: Shutdown raises the flag before
        // it drains this queue, so a task either lands before the drain (and
        // is retired by it) or is rejected here; it is never stranded.
        std::unique_lock<std::mutex> lock(queue_mutex_);
        if (shutting_down_.load()) {
            lock.unlock();
            return reject();
        }
        task_queue_.push({task, priority});
    }

    queue_cv_.notify_one();

    spdlog::debug("Task '{}' (ID: {}) submitted with priority {}",
                  task->GetName(), task_id, static_cast<int>(priority));

    return task_id;
}

bool AsyncTaskManager::Cancel(uint64_t task_id) {
    std::shared_ptr<AsyncTask> task;
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        const auto it = active_tasks_.find(task_id);
        if (it == active_tasks_.end()) return false;
        task = it->second;
    }
    // Callbacks may query this manager. Retain ownership, but never call them
    // while holding its task registry lock.
    task->RequestCancel();
    return true;
}

void AsyncTaskManager::CancelAll() {
    std::vector<std::shared_ptr<AsyncTask>> tasks;
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        tasks.reserve(active_tasks_.size());
        for (const auto& [id, task] : active_tasks_) tasks.push_back(task);
    }
    // Cancel the snapshot; callbacks can safely inspect or submit other tasks.
    for (const auto& task : tasks) task->RequestCancel();
}

size_t AsyncTaskManager::CancelOwnedBy(const std::shared_ptr<const void>& owner) {
    if (!owner) {
        return 0;
    }
    const void* key = owner.get();
    std::vector<std::shared_ptr<AsyncTask>> owned;
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        for (const auto& [id, task] : active_tasks_) {
            if (task->owned_ && task->owner_.lock().get() == key) {
                owned.push_back(task);
            }
        }
    }
    size_t requested = 0;
    for (const auto& task : owned) {
        if (task->IsCancellable()) {
            task->RequestCancel();  // outside the registry lock, as Cancel()
            ++requested;
        }
    }
    // Release discarded captures outside the queue lock. A destructor may post.
    std::vector<MainThreadCallback> discarded;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        std::queue<MainThreadCallback> kept;
        while (!pending_callbacks_.empty()) {
            auto& entry = pending_callbacks_.front();
            if (entry.owned && entry.owner_key == key) {
                discarded.push_back(std::move(entry));
            } else {
                kept.push(std::move(entry));
            }
            pending_callbacks_.pop();
        }
        pending_callbacks_.swap(kept);
    }
    return requested;
}

std::shared_ptr<AsyncTask> AsyncTaskManager::GetTask(uint64_t task_id) {
    std::lock_guard<std::mutex> lock(tasks_mutex_);

    // First check active tasks
    auto it = active_tasks_.find(task_id);
    if (it != active_tasks_.end()) {
        return it->second;
    }

    // Also check completed tasks (for fast-completing tasks that get moved before UI can check)
    for (const auto& task : completed_tasks_) {
        if (task->GetId() == task_id) {
            return task;
        }
    }

    return nullptr;
}

uint64_t AsyncTaskManager::FindActiveTaskId(const std::string& name) const {
    std::lock_guard<std::mutex> lock(tasks_mutex_);
    uint64_t first = 0;
    for (const auto& [id, task] : active_tasks_) {
        if ((first == 0 || id < first) && task->GetName() == name) first = id;
    }
    return first;
}

std::vector<TaskInfo> AsyncTaskManager::GetActiveTasks() const {
    return GetTaskList(0).active;
}

AsyncTaskManager::TaskListSnapshot AsyncTaskManager::GetTaskList(size_t finished_limit) const {
    TaskListSnapshot result;
    std::vector<std::shared_ptr<AsyncTask>> tasks;
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        result.finished_total = completed_tasks_.size();
        const size_t count = std::min(finished_limit, result.finished_total);
        tasks.reserve(active_tasks_.size() + count);
        for (const auto& [id, task] : active_tasks_) tasks.push_back(task);
        for (size_t i = 0; i < count; ++i) tasks.push_back(completed_tasks_[result.finished_total - 1 - i]);
    }
    // Keep string allocation and ordering outside the registry lock.
    const size_t count = std::min(finished_limit, result.finished_total);
    const size_t active = tasks.size() - count;
    result.active.reserve(active);
    result.finished.reserve(count);
    for (size_t i = 0; i < active; ++i) result.active.push_back(tasks[i]->GetInfo());
    for (size_t i = active; i < tasks.size(); ++i) result.finished.push_back(tasks[i]->GetInfo());
    std::sort(result.active.begin(), result.active.end(),
              [](const TaskInfo& a, const TaskInfo& b) { return a.id < b.id; });
    return result;
}

std::vector<TaskInfo> AsyncTaskManager::GetFinishedTasks(size_t count) const {
    std::vector<std::shared_ptr<AsyncTask>> finished;
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        count = std::min(count, completed_tasks_.size());
        finished.assign(completed_tasks_.rbegin(), completed_tasks_.rbegin() + count);
    }
    std::vector<TaskInfo> infos;
    infos.reserve(finished.size());
    for (const auto& task : finished) infos.push_back(task->GetInfo());
    return infos;
}

size_t AsyncTaskManager::GetFinishedTaskCount() const {
    std::lock_guard<std::mutex> lock(tasks_mutex_);
    return completed_tasks_.size();
}

bool AsyncTaskManager::HasActiveTasks() const {
    std::lock_guard<std::mutex> lock(tasks_mutex_);
    return !active_tasks_.empty();
}

size_t AsyncTaskManager::GetActiveTaskCount() const {
    std::lock_guard<std::mutex> lock(tasks_mutex_);
    return active_tasks_.size();
}

void AsyncTaskManager::ProcessCompletedCallbacks() {
    std::queue<MainThreadCallback> callbacks;

    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        std::swap(callbacks, pending_callbacks_);
    }

    size_t discarded = 0;
    while (!callbacks.empty()) {
        auto& entry = callbacks.front();
        // An earlier callback can restart the manager after this queue was
        // taken. Recheck generation as well as the owner's lifetime.
        if (shutting_down_.load() || entry.generation != generation_.load() ||
            (entry.owned && entry.owner.expired())) {
            ++discarded;
        } else {
            entry.callback();
        }
        callbacks.pop();
    }
    if (discarded > 0) {
        spdlog::debug("AsyncTaskManager discarded {} main-thread callback(s) with a retired generation or owner",
                      discarded);
    }
}

void AsyncTaskManager::PostToMainThread(std::function<void()> callback) {
    MainThreadCallback entry;
    entry.callback = std::move(callback);
    EnqueueMainThread(std::move(entry), task_generation.value_or(generation_.load()));
}

void AsyncTaskManager::PostToMainThread(std::weak_ptr<const void> owner,
                                        std::function<void()> callback) {
    MainThreadCallback entry;
    entry.owned = true;
    entry.owner_key = owner.lock().get();
    entry.owner = std::move(owner);
    entry.callback = std::move(callback);
    EnqueueMainThread(std::move(entry), task_generation.value_or(generation_.load()));
}

void AsyncTaskManager::ExecuteTask(const std::shared_ptr<AsyncTask>& task,
                                   uint64_t generation) {
    const ScopedTaskGeneration task_scope(generation);
    const uint64_t task_id = task->GetId();
    const ScopedRuntimeLogTaskId log_task_scope(task_id);  // log lines carry the task

    // Dispatch time bounds the duration of a skipped task. A cancellation
    // observed here must never invoke the user body or emit TaskStarted.
    // Cancellation after this gate remains cooperative, as for running tasks.
    if (task->IsCancelRequested()) {
        task->MarkCancelled("Cancelled before execution");
        return;
    }
    {
        std::lock_guard<std::mutex> lock(task->message_mutex_);
        task->start_time_ = std::chrono::steady_clock::now();
        task->state_.store(TaskState::Running);
    }

    task->Trace("TaskStarted", task->GetProgress(), "started", "running");
    spdlog::debug("Starting task '{}' (ID: {})", task->GetName(), task_id);

    try {
        task->Execute();

        // Check if task was cancelled
        if (task->IsCancelRequested() && task->GetState() == TaskState::Running) {
            task->MarkCancelled();
        }
    } catch (const std::exception& e) {
        task->MarkFailed(e.what());
    } catch (...) {
        task->MarkFailed("Unknown error");
    }
}

TaskState AsyncTaskManager::RunHere(const std::string& name, LambdaTask::TaskFunction func, bool cancellable) {
    const uint64_t generation = task_generation.value_or(generation_.load());
    auto task = std::make_shared<LambdaTask>(name, [f = std::move(func)](LambdaTask& t) {
        f(t);
        if (!t.IsCancelRequested() && t.GetState() == TaskState::Running) t.MarkCompleted();
    }, cancellable);
    task->trace_start_.store(TrainingTraceCollector::Instance().RunStartedNs());
    if (shutting_down_.load()) {
        task->MarkCancelled("Rejected: task manager is shutting down");
        RetireTask(task);
        return task->GetState();
    }
    {
        std::lock_guard<std::mutex> lock(tasks_mutex_);
        active_tasks_[task->GetId()] = task;
    }
    ExecuteTask(task, generation);
    RetireTask(task);
    return task->GetState();
}

void AsyncTaskManager::WorkerThread() {
    const uint64_t generation = generation_.load();
    // Counts this worker out of ITS generation only: a worker released by a
    // timed-out Shutdown that exits later must not disturb the next one.
    struct ExitSignal {
        AsyncTaskManager& manager;
        uint64_t generation;
        ~ExitSignal() {
            std::lock_guard<std::mutex> lock(manager.worker_exit_mutex_);
            if (generation == manager.generation_.load()) {
                --manager.live_workers_;
                manager.worker_exit_cv_.notify_all();
            }
        }
    } exit_signal{*this, generation};
    const auto retired = [this, generation] {
        return shutdown_.load() || generation != generation_.load();
    };

    while (!retired()) {
        std::shared_ptr<AsyncTask> task;

        // Wait for a task
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this, &retired] {
                return retired() || !task_queue_.empty();
            });

            // Shutdown drains the queue itself before it releases workers,
            // so a retiring worker never takes new work.
            if (retired()) {
                return;
            }

            if (!task_queue_.empty()) {
                task = task_queue_.top().task;
                task_queue_.pop();
            }
        }

        if (!task) {
            continue;
        }

        // Cleanup can itself post work. Keep a timed-out worker's generation
        // through the release of the last local task reference.
        const ScopedTaskGeneration cleanup_scope(generation);
        ExecuteTask(task, generation);
        if (auto completion = RetireTask(task)) {
            bool success = task->GetState() == TaskState::Completed;
            std::string error = task->GetErrorMessage();

            MainThreadCallback entry;
            entry.owned = task->owned_;
            entry.owner = task->owner_;
            entry.owner_key = task->owned_ ? task->owner_.lock().get() : nullptr;
            // Only the main-thread queue needs the one-shot completion. A
            // copy in task history would retain its graph/model after delivery.
            entry.callback = [cb = std::move(completion), success, error = std::move(error)]() {
                cb(success, error);
            };
            EnqueueMainThread(std::move(entry), generation);
        }
        task.reset();
    }
}

} // namespace cyxwiz
