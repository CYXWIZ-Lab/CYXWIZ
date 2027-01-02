// TOFIX101 package A: task-manager shutdown and owner lifetime.
// Real AsyncTaskManager; deterministic gates instead of sleeps where possible.
#include "core/async_task_manager.h"
#include "core/training_trace_collector.h"
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace cyxwiz;
using namespace std::chrono_literals;

namespace {
int checks = 0;
void Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

// Occupies the single worker so later submissions stay queued.
struct Blocker {
    std::promise<void> release;
    bool released = false;
    std::shared_ptr<LambdaTask> task;
    explicit Blocker(AsyncTaskManager& manager, bool cancellable = false) {
        auto entered = std::make_shared<std::promise<void>>();
        auto ready = entered->get_future();
        auto signal = release.get_future().share();
        task = std::make_shared<LambdaTask>("worker barrier", [entered, signal](auto& self) {
            entered->set_value();
            // Cooperative: stops on cancel when cancellable, else on release.
            while (signal.wait_for(1ms) != std::future_status::ready) {
                if (self.ShouldStop()) return;
            }
            self.MarkCompleted();
        }, cancellable);
        manager.Submit(task);
        Check(ready.wait_for(5s) == std::future_status::ready, "worker entered barrier");
    }
    void Release() { if (!released) { release.set_value(); released = true; } }
    ~Blocker() { Release(); }
};

void Pump(AsyncTaskManager& manager, int rounds = 20) {
    for (int i = 0; i < rounds; ++i) {
        manager.ProcessCompletedCallbacks();
        std::this_thread::sleep_for(1ms);
    }
}

bool WaitFor(const std::function<bool()>& done, std::chrono::milliseconds limit = 5s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

// 1+2: queued work retires without running; running work is asked to stop;
// nothing is delivered to the UI after Shutdown.
void ShutdownRetiresQueuedAndStopsRunning() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    Blocker running(manager, /*cancellable=*/true);
    std::atomic<int> bodies = 0, completions = 0, cancel_callbacks = 0;
    auto token = std::make_shared<int>(0);
    std::weak_ptr<int> retained = token;
    auto queued = std::make_shared<LambdaTask>("queued at shutdown", [&, token](auto& self) {
        ++bodies; self.MarkCompleted();
    });
    queued->SetCancellationCallback([&] { ++cancel_callbacks; });
    queued->SetCompletionCallback([&, token](bool, const std::string&) { ++completions; });
    token.reset();
    running.task->SetCompletionCallback([&](bool, const std::string&) { ++completions; });
    manager.Submit(queued);

    const auto report = manager.Shutdown(2s);
    Check(report.queued_cancelled == 1, "shutdown retires the queued task");
    Check(report.running_cancel_requested == 1, "shutdown asks the running task to stop");
    Check(report.drained && report.unfinished_tasks.empty(), "cooperative task drains in time");
    Check(bodies == 0, "queued body never runs during shutdown");
    Check(retained.expired(), "shutdown releases skipped work and undeliverable completion");
    Check(queued->GetState() == TaskState::Cancelled, "queued task retires Cancelled");
    Check(queued->GetStatusMessage().find("shutting down") != std::string::npos,
          "queued cancellation names the shutdown");
    Check(cancel_callbacks == 1, "queued task cancellation callback fires once");
    Check(running.task->IsCancelRequested(), "running task observed a cancel request");
    Pump(manager);
    Check(completions == 0, "no completion reaches the UI after shutdown");
    Check(!manager.IsShuttingDown(), "shutdown is a phase, not a terminal state");
}

// 3: a completion queued before Shutdown (UI not yet pumped) is discarded.
void CompletionQueuedBeforeShutdownIsDiscarded() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    std::atomic<int> completions = 0;
    const auto id = manager.RunAsync("finished, not yet delivered", [](auto&) {}, nullptr,
        [&](bool, const std::string&) { ++completions; });
    Check(WaitFor([&] {
        auto task = manager.GetTask(id);
        return task && task->GetState() == TaskState::Completed;
    }), "task completed on the worker");
    Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "task retired");
    const auto report = manager.Shutdown(2s);
    Check(report.callbacks_discarded >= 1, "pending completion counted as discarded");
    Pump(manager);
    Check(completions == 0, "completion queued before shutdown is not delivered after it");
}

// 4: work submitted while Shutdown runs (here from a cancellation callback)
// is rejected, never executed.
void SubmitDuringShutdownIsRejected() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    Blocker running(manager, /*cancellable=*/true);
    std::atomic<int> late_bodies = 0;
    std::shared_ptr<LambdaTask> late;
    std::weak_ptr<int> rejected_data;
    running.task->SetCancellationCallback([&] {
        auto data = std::make_shared<int>(3);
        rejected_data = data;
        late = std::make_shared<LambdaTask>("submitted during shutdown",
            [&, data](auto&) { ++late_bodies; });
        late->SetCompletionCallback([data](bool, const std::string&) {});
        manager.Submit(late);
    });
    const auto report = manager.Shutdown(2s);
    Check(report.drained, "shutdown with a reentrant submit still drains");
    Check(late != nullptr, "cancellation callback ran during shutdown");
    Check(late->GetState() == TaskState::Cancelled, "late submission retires Cancelled");
    Check(late->GetStatusMessage().find("Rejected") != std::string::npos,
          "late submission states the rejection");
    Check(late_bodies == 0, "late submission never runs");
    Check(rejected_data.expired(), "rejected task releases body and completion before history eviction");
}

// 5: a task that ignores cancellation cannot hold shutdown hostage, and its
// eventual completion is not delivered into the next generation.
void UncooperativeTaskIsReleasedNotAwaited() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    std::promise<void> release;
    auto signal = release.get_future().share();
    std::promise<void> entered;
    auto ready = entered.get_future();
    std::atomic<int> completions = 0;
    auto stuck = std::make_shared<LambdaTask>("ignores cancellation", [&, signal](auto& self) {
        entered.set_value();
        signal.wait_for(10s);  // deliberately does not poll ShouldStop
        self.MarkCompleted();
    });
    stuck->SetCompletionCallback([&](bool, const std::string&) { ++completions; });
    manager.Submit(stuck);
    Check(ready.wait_for(5s) == std::future_status::ready, "stuck task started");

    const auto start = std::chrono::steady_clock::now();
    const auto report = manager.Shutdown(200ms);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    Check(!report.drained, "report says the worker did not drain");
    Check(report.unfinished_tasks.size() == 1 &&
              report.unfinished_tasks.front() == "ignores cancellation",
          "report names the unfinished task");
    Check(elapsed < 2s, "shutdown returns within its drain bound");

    release.set_value();
    Check(WaitFor([&] { return stuck->GetState() == TaskState::Completed; }),
          "released worker still retires its task");
    // A fresh generation starts; the old worker must neither deliver into it
    // nor take its work, and the new generation's accounting stays exact.
    manager.Initialize(1);
    std::atomic<int> fresh = 0;
    manager.RunAsync("fresh generation", [](auto&) {}, nullptr,
        [&](bool ok, const std::string&) { if (ok) ++fresh; });
    Check(WaitFor([&] { manager.ProcessCompletedCallbacks(); return fresh.load() == 1; }),
          "restart after a timed-out shutdown runs and delivers new work");
    Check(completions == 0, "old-generation completion is never delivered");
    const auto second = manager.Shutdown(2s);
    Check(second.drained, "next generation drains cleanly (worker accounting intact)");
}

struct PostCounts {
    std::atomic<int> owned{0};
    std::atomic<int> unowned{0};
    bool Both(int expected) const { return owned == expected && unowned == expected; }
};

void PostBoth(AsyncTaskManager& manager, const std::shared_ptr<const void>& owner,
              const std::shared_ptr<PostCounts>& counts) {
    manager.PostToMainThread(std::weak_ptr<const void>(owner), [counts] { ++counts->owned; });
    manager.PostToMainThread([counts] { ++counts->unowned; });
}

void RetiredTaskExplicitPostsAreDiscarded() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    struct State {
        std::promise<void> entered, release, posted;
        TaskState nested = TaskState::Pending;
        TaskState throwing = TaskState::Pending;
    };
    auto state = std::make_shared<State>();
    auto entered = state->entered.get_future();
    auto posted = state->posted.get_future();
    auto signal = state->release.get_future().share();
    // Release even when an assertion throws. The detached task retains all
    // signals and callback state by value, never references to this stack.
    struct ReleaseOnExit {
        std::promise<void>& promise;
        bool released = false;
        void Release() { if (!released) { promise.set_value(); released = true; } }
        ~ReleaseOnExit() { Release(); }
    } release{state->release};
    auto owner = std::make_shared<int>(7);
    auto old = std::make_shared<PostCounts>();
    auto task = std::make_shared<LambdaTask>("old explicit posts",
        [state, signal, owner, old, &manager](auto& self) {
            state->entered.set_value();
            if (signal.wait_for(10s) != std::future_status::ready) {
                throw std::runtime_error("old-post release timeout");
            }
            PostBoth(manager, owner, old);
            state->nested = manager.RunHere("old nested posts", [&](auto&) {
                PostBoth(manager, owner, old);
            });
            state->throwing = manager.RunHere("old throwing nested posts", [&](auto&) {
                PostBoth(manager, owner, old);
                throw std::runtime_error("expected nested failure");
            });
            PostBoth(manager, owner, old);
            self.MarkCompleted();
            state->posted.set_value();
        });
    auto cleaned = std::make_shared<std::promise<void>>();
    auto cleanup = cleaned->get_future();
    auto token = std::shared_ptr<int>(new int(1), [owner, old, cleaned, &manager](int* p) {
        delete p;
        PostBoth(manager, owner, old);
        cleaned->set_value();
    });
    task->SetProgressCallback([token](float, const std::string&) {});
    token.reset();
    manager.Submit(task);
    Check(entered.wait_for(5s) == std::future_status::ready, "old explicit-post task entered");
    Check(!manager.Shutdown(50ms).drained, "old explicit-post task outlives bounded shutdown");
    manager.Initialize(1);
    release.Release();
    Check(posted.wait_for(5s) == std::future_status::ready, "old task finished explicit and nested posts");
    Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "old posting task retired");
    Check(cleanup.wait_for(5s) == std::future_status::ready, "progress capture released by the retired worker");
    Check(state->nested == TaskState::Completed && state->throwing == TaskState::Failed,
          "nested old-generation tasks preserve their normal and failure outcomes");
    Pump(manager);
    Check(old->Both(0), "old owned/unowned posts and nested RunHere posts cannot reach the new generation");

    auto fresh_task = std::make_shared<PostCounts>();
    auto fresh_caller = std::make_shared<PostCounts>();
    manager.RunAsync("fresh explicit posts", [fresh_task, owner, &manager](auto&) {
        PostBoth(manager, owner, fresh_task);
    });
    PostBoth(manager, owner, fresh_caller);
    Check(WaitFor([&] {
        manager.ProcessCompletedCallbacks();
        return fresh_task->Both(1) && fresh_caller->Both(1);
    }), "fresh managed and non-task owned/unowned posts deliver once");
    Pump(manager);
    Check(old->Both(0) && fresh_task->Both(1) && fresh_caller->Both(1),
          "old posts stay rejected and fresh posts do not repeat");
    Check(manager.Shutdown(2s).drained, "explicit-post restart drains cleanly");
}

void RunHereRestoresGenerationAfterFailure() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto owner = std::make_shared<int>(8);
    auto old = std::make_shared<PostCounts>();
    TaskState nested = TaskState::Pending, throwing = TaskState::Pending;
    bool drained = false;
    const auto outer = manager.RunHere("restart inside RunHere", [&](auto&) {
        drained = manager.Shutdown(2s).drained;
        manager.Initialize(1);
        nested = manager.RunHere("nested after restart", [&](auto&) {
            PostBoth(manager, owner, old);
        });
        throwing = manager.RunHere("throwing after restart", [&](auto&) {
            PostBoth(manager, owner, old);
            throw std::runtime_error("expected nested failure");
        });
        PostBoth(manager, owner, old);
        throw std::runtime_error("expected outer failure");
    }, false);
    Check(drained && nested == TaskState::Completed && throwing == TaskState::Failed &&
              outer == TaskState::Failed,
          "top-level and nested RunHere preserve outcomes across restart");
    auto fresh_caller = std::make_shared<PostCounts>();
    auto fresh_inline = std::make_shared<PostCounts>();
    PostBoth(manager, owner, fresh_caller);
    Check(manager.RunHere("fresh RunHere", [&](auto&) {
        PostBoth(manager, owner, fresh_inline);
    }) == TaskState::Completed, "fresh top-level RunHere completes");
    Pump(manager);
    Check(old->Both(0), "nested RunHere inherits the retired outer generation");
    Check(fresh_caller->Both(1) && fresh_inline->Both(1),
          "throwing RunHere restores context for later non-task and top-level calls");
    Check(manager.Shutdown(2s).drained, "RunHere generation scenario drains cleanly");
}

void PumpRechecksGenerationAfterRestart() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto owner = std::make_shared<int>(9);
    auto old = std::make_shared<PostCounts>();
    auto fresh = std::make_shared<PostCounts>();
    bool restarted = false;
    manager.PostToMainThread([&] {
        Check(manager.Shutdown(2s).drained, "callback can shut down idle workers");
        manager.Initialize(1);
        restarted = true;
        PostBoth(manager, owner, fresh);
    });
    PostBoth(manager, owner, old);
    manager.ProcessCompletedCallbacks();
    Check(restarted && old->Both(0), "pump discards old callbacks already moved into its local queue");
    Check(fresh->Both(0), "new callbacks remain queued for the next pump");
    manager.ProcessCompletedCallbacks();
    Check(fresh->Both(1), "new callbacks deliver after restart during pumping");
    Check(manager.Shutdown(2s).drained, "pump restart scenario drains cleanly");
}

// 6+7+8: owner-scoped cancellation and delivery.
void OwnerScopedLifetime() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto editor = std::make_shared<int>(1);
    auto other = std::make_shared<int>(2);
    std::atomic<int> editor_bodies = 0, other_bodies = 0;
    std::atomic<int> editor_completions = 0, other_completions = 0;
    {
        Blocker blocker(manager);
        auto owned = std::make_shared<LambdaTask>("editor pipeline", [&](auto& self) {
            ++editor_bodies; self.MarkCompleted();
        });
        owned->BindOwner(editor);
        owned->SetCompletionCallback([&](bool, const std::string&) { ++editor_completions; });
        auto unowned = std::make_shared<LambdaTask>("other panel work", [&](auto& self) {
            ++other_bodies; self.MarkCompleted();
        });
        unowned->BindOwner(other);
        unowned->SetCompletionCallback([&](bool ok, const std::string&) { if (ok) ++other_completions; });
        manager.Submit(owned);
        manager.Submit(unowned);
        manager.PostToMainThread(std::weak_ptr<const void>(editor), [&] { ++editor_completions; });
        manager.PostToMainThread(std::weak_ptr<const void>(other), [&] { ++other_completions; });

        // Mirrors ~NodeEditor: cancel owned work, then the token dies with
        // the editor. The cancelled completion must not reach it.
        const size_t requested = manager.CancelOwnedBy(editor);
        Check(requested == 1, "owner close cancels exactly its own task");
        Check(owned->IsCancelRequested() && !unowned->IsCancelRequested(),
              "other owners' work is untouched");
        editor.reset();
        blocker.Release();
        Check(WaitFor([&] {
            manager.ProcessCompletedCallbacks();
            return other_completions.load() == 2;
        }), "other owner's work and posted callback are delivered");
        Pump(manager);
        Check(editor_bodies == 0, "cancelled owned task never ran");
        Check(editor_completions == 0, "owner close discards its queued deliveries");
        Check(other_bodies == 1, "other owner's task ran once");
    }

    // Owner destroyed after its task finished but before the UI pump.
    auto panel = std::make_shared<int>(3);
    std::atomic<int> panel_completions = 0;
    auto task = std::make_shared<LambdaTask>("finishes after panel closes", [](auto& self) {
        self.MarkCompleted();
    });
    task->BindOwner(panel);
    task->SetCompletionCallback([&](bool, const std::string&) { ++panel_completions; });
    manager.Submit(task);
    Check(WaitFor([&] { return task->GetState() == TaskState::Completed; }), "owned task done");
    Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "owned task retired");
    panel.reset();
    Pump(manager);
    Check(panel_completions == 0, "completion for a destroyed owner is discarded at the pump");

    // Posted work for an expired owner is skipped too.
    std::atomic<int> posted = 0;
    {
        auto transient = std::make_shared<int>(4);
        manager.PostToMainThread(std::weak_ptr<const void>(transient), [&] { ++posted; });
    }
    Pump(manager);
    Check(posted == 0, "owned PostToMainThread is skipped once the owner is gone");

    // Unowned behaviour is unchanged.
    std::atomic<int> unowned_posted = 0;
    manager.PostToMainThread([&] { ++unowned_posted; });
    Pump(manager);
    Check(unowned_posted == 1, "unowned PostToMainThread still delivers");
    Check(manager.Shutdown(2s).drained, "owner scenario shuts down cleanly");
}

// 8b: RunAsync's owner parameter (used for project-session and console work)
// binds exactly like BindOwner: the session end cancels queued work and the
// finished session receives nothing.
void RunAsyncOwnerParameterScopesProjectSession() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto session = std::make_shared<int>(5);
    std::atomic<int> bodies = 0, completions = 0;
    uint64_t id = 0;
    {
        Blocker blocker(manager);
        id = manager.RunAsync("project venv", [&](auto&) { ++bodies; }, nullptr,
            [&](bool, const std::string&) { ++completions; },
            std::weak_ptr<const void>(session));
        // Mirrors ProjectManager::EndProjectSession: cancel, then drop the token.
        Check(manager.CancelOwnedBy(session) == 1, "session end cancels its queued task");
        session.reset();
        blocker.Release();
        Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "session task retired");
    }
    Pump(manager);
    Check(bodies == 0, "cancelled session task never ran");
    Check(manager.GetTask(id)->GetState() == TaskState::Cancelled, "session task retires Cancelled");
    Check(completions == 0, "ended session receives no completion");

    // An expired owner passed to RunAsync leaves the task unbound (it runs
    // and delivers) instead of silently binding to nothing.
    std::weak_ptr<const void> gone;
    { auto transient = std::make_shared<int>(6); gone = transient; }
    std::atomic<int> delivered = 0;
    manager.RunAsync("expired owner at submit", [](auto&) {}, nullptr,
        [&](bool ok, const std::string&) { if (ok) ++delivered; }, gone);
    Check(WaitFor([&] { manager.ProcessCompletedCallbacks(); return delivered.load() == 1; }),
          "expired owner at submit behaves as unowned");
    Check(manager.Shutdown(2s).drained, "session scenario shuts down cleanly");
}

// 9: after Shutdown a plain Submit re-initializes, as existing callers expect.
void SubmitAfterShutdownRestarts() {
    auto& manager = AsyncTaskManager::Instance();
    std::atomic<int> delivered = 0;
    manager.RunAsync("after shutdown", [](auto&) {}, nullptr,
        [&](bool ok, const std::string&) { if (ok) ++delivered; });
    Check(WaitFor([&] { manager.ProcessCompletedCallbacks(); return delivered.load() == 1; }),
          "submit after shutdown re-initializes and delivers");
    Check(manager.Shutdown(2s).drained, "restarted generation shuts down cleanly");
    Check(manager.Shutdown(2s).drained, "a second shutdown is a no-op");
}

// 10: a finished task in the history keeps nothing its function captured
// (a table read in a task was pinned by the last 100 tasks, TOFIX160).
void FinishedTaskReleasesItsCaptures() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto data = std::make_shared<std::vector<int>>(1000, 7);
    std::weak_ptr<std::vector<int>> watch = data;
    const auto id = manager.RunAsync("reads captured data", [data](auto&) { (void)data->size(); });
    data.reset();
    Check(WaitFor([&] {
        auto task = manager.GetTask(id);
        return task && task->GetState() == TaskState::Completed;
    }), "task completed");
    Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "task retired");
    Check(watch.expired(), "the finished task released what it captured");

    auto result = std::make_shared<int>(42);
    std::weak_ptr<int> retained = result;
    bool delivered = false;
    const auto callback_id = manager.RunAsync("delivers captured data", [](auto&) {}, nullptr,
        [result, &delivered](bool ok, const std::string&) { delivered = ok && *result == 42; });
    result.reset();
    Check(WaitFor([&] { manager.ProcessCompletedCallbacks(); return delivered; }), "completion received data");
    Check(manager.GetTask(callback_id) != nullptr && retained.expired(),
          "completed task remains listed without holding the callback payload");
    Check(manager.Shutdown(2s).drained, "shutdown after the capture check");
}
// Captures can own GUI resources whose cleanup posts work or looks up history.
void CleanupCanReenterManager() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto owner = std::make_shared<int>(0);
    std::vector<int> order;
    const auto post_on_release = [&] {
        return std::shared_ptr<int>(new int(0), [&](int* p) {
            delete p;
            manager.PostToMainThread([&] { order.push_back(3); });
        });
    };
    manager.PostToMainThread([&] { order.push_back(1); });
    manager.PostToMainThread(owner, [&, token = post_on_release()] { order.push_back(0); });
    manager.PostToMainThread([&] { order.push_back(2); });
    manager.CancelOwnedBy(owner);
    manager.ProcessCompletedCallbacks();
    Check(order == std::vector<int>({1, 2, 3}), "discard cleanup posts after surviving callbacks");

    std::vector<size_t> counts;
    // A history observer must be owned by the task itself. Its handlers
    // are released on retirement, well before the history entry is evicted.
    struct Observer : LambdaTask {
        explicit Observer(std::vector<size_t>& sink)
            : LambdaTask("history observer", [](auto& self) { self.MarkCompleted(); }), counts(sink) {}
        ~Observer() override { counts.push_back(AsyncTaskManager::Instance().GetFinishedTaskCount()); }
        std::vector<size_t>& counts;
    };
    const auto add_task = [&] {
        auto observer = std::make_shared<Observer>(counts);
        manager.Submit(observer);
        Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0 && observer.use_count() == 2; }),
              "history alone keeps the observer after worker release");
    };
    add_task();
    for (int i = 0; i < 100; ++i) manager.RunHere("fill history", [](LambdaTask&) {});
    Check(counts == std::vector<size_t>({100}), "eviction cleanup reads the bounded history");
    add_task();

    manager.PostToMainThread([token = post_on_release()] {});
    const auto report = manager.Shutdown(2s);
    Check(report.drained && report.callbacks_discarded == 1, "shutdown discards pending delivery");
    Check(counts == std::vector<size_t>({100, 0}), "shutdown cleanup sees emptied task history");
    manager.ProcessCompletedCallbacks();
    Check(order.size() == 3, "shutdown rejects a cleanup post");
}

// Cancel can win between the worker dispatch gate and installation of a
// query interrupt. Neither ordering should lose the interrupt or call it twice.
void LateInterruptAndStatusCopies() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    std::atomic<int> interrupts = 0;
    std::promise<void> entered, resume;
    auto ready = entered.get_future();
    auto gate = resume.get_future().share();
    auto task = std::make_shared<LambdaTask>("install interrupt", [&](LambdaTask& self) {
        self.ReportProgress(0.25f, "installing");
        entered.set_value();
        if (gate.wait_for(5s) != std::future_status::ready) return;
        self.SetCancellationCallback([&] {
            if (self.GetStatusMessage() == "installing" && manager.GetTask(self.GetId())) ++interrupts;
        });
        self.SetCancellationCallback([&] { ++interrupts; });
    });
    manager.Submit(task);
    Check(ready.wait_for(5s) == std::future_status::ready, "worker is about to install the interrupt");
    const auto& original = task->GetStatusMessage();
    manager.Cancel(task->GetId());
    resume.set_value();
    Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "late interrupt task retired");
    Check(interrupts == 1 && task->GetState() == TaskState::Cancelled, "late interrupt delivered once outside locks");
    Check(original == "installing" && task->GetStatusMessage() != original, "status text survives worker updates");
    Check(manager.Shutdown(2s).drained, "shutdown after late registration");
}

void SkippedTasksReleasePayloads() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    Blocker running(manager);
    auto payload = std::make_shared<std::vector<char>>(1024 * 1024);
    std::weak_ptr<std::vector<char>> watch = payload;
    std::atomic<int> bodies = 0;
    int deliveries = 0;
    const auto id = manager.RunAsync("cancel before dispatch", [payload, &bodies](auto&) { ++bodies; },
        [payload](float, const std::string&) {},
        [&](bool ok, const std::string&) { if (!ok) ++deliveries; });
    payload.reset();
    Check(manager.Cancel(id) && !watch.expired(), "queue owns skipped payload until retirement");
    const auto pending = manager.GetTaskList(0);
    Check(pending.active.size() == 2 && pending.active.front().id == running.task->GetId() &&
              pending.active.back().id == id && pending.finished.empty(), "active list has stable ID order");
    running.Release();
    Check(WaitFor([&] { manager.ProcessCompletedCallbacks(); return deliveries == 1; }), "cancelled delivery arrives");
    const auto history = manager.GetTaskList(1);
    Check(history.active.empty() && history.finished_total == 2 && history.finished.size() == 1 &&
              history.finished.front().id == id, "history limit and total use one registry snapshot");
    Check(bodies == 0 && watch.expired() && manager.GetTask(id), "history keeps no skipped body or progress payload");

    auto token = std::make_shared<int>(1);
    std::weak_ptr<int> interrupt = token;
    manager.RunHere("finished query", [&](LambdaTask& self) { self.SetCancellationCallback([token] {}); });
    token.reset();
    Check(interrupt.expired(), "finished query releases unused interrupt");
    auto owner = std::make_shared<int>(0);
    std::weak_ptr<const void> expired = owner;
    owner.reset();
    auto bound = std::make_shared<LambdaTask>("explicit stale binding", [](auto& self) { self.MarkCompleted(); });
    bound->BindOwner(expired);
    bound->SetCompletionCallback([&](bool, const std::string&) { ++deliveries; });
    const auto stale = manager.Submit(bound);
    Check(WaitFor([&] { return manager.GetActiveTaskCount() == 0; }), "expired-owner task retired");
    Pump(manager);
    Check(manager.GetTask(stale)->HasOwner() && deliveries == 1, "explicit binding drops expired delivery");
    Check(manager.Shutdown(2s).drained, "shutdown after skipped captures");
}

void TaskSnapshotOwnsItsStatus() {
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    auto task = std::make_shared<LambdaTask>("plot status", [](LambdaTask& self) {
        self.ReportProgress(0.5f, "preparing plot");
        self.MarkFailed("plot unavailable");
    });
    manager.Submit(task);
    Check(WaitFor([&] { return task->GetState() == TaskState::Failed; }), "failure published");
    auto info = task->GetInfo();
    Check(info.state == TaskState::Failed && info.progress == 0.5f && info.error_message == "plot unavailable" &&
              info.status_message == "Failed: plot unavailable" && info.start_time != decltype(info.start_time){} &&
              info.end_time >= info.start_time, "failure snapshot includes times, status and error");
    Check(WaitFor([&] { return manager.GetActiveTasks().empty(); }), "failed task retired");
    for (int i = 0; i < 101; ++i) manager.RunHere("newer task", [](LambdaTask&) {});
    Check(!manager.GetTask(task->GetId()) && task->GetState() == TaskState::Failed &&
              task->GetErrorMessage() == "plot unavailable" && task->GetProgress() == 0.5f &&
              task->GetStatusMessage() == "Failed: plot unavailable",
          "a retained task still explains a failure after history eviction");
    Check(manager.Shutdown(2s).drained, "shutdown after status snapshot");
}

// 11: RunHere runs on the calling thread, is listed as active while it runs
// and in the history after (the Python worker's variable reads).
void RunHereIsListedOnTheCallingThread() {
    auto& manager = AsyncTaskManager::Instance();
    const auto caller = std::this_thread::get_id();
    bool same_thread = false, listed = false;
    const TaskState state = manager.RunHere("read df from Python", [&](LambdaTask& task) {
        same_thread = std::this_thread::get_id() == caller;
        for (const auto& info : manager.GetActiveTasks()) listed = listed || info.name == "read df from Python";
        task.ReportProgress(0.5f, "half");
    }, false);
    Check(same_thread, "RunHere runs on the calling thread");
    Check(listed, "RunHere's task is listed while it runs");
    Check(state == TaskState::Completed, "RunHere completes a body that does not mark itself");
    bool recent = false;
    for (const auto& info : manager.GetFinishedTasks(5)) recent = recent || info.name == "read df from Python";
    Check(recent, "RunHere's task is in the history after");
    const TaskState failed = manager.RunHere("fails", [](LambdaTask& task) { task.MarkFailed("no"); });
    Check(failed == TaskState::Failed, "RunHere returns a failed end state");
    Check(manager.Shutdown(2s).drained, "shutdown after RunHere");
}
}  // namespace

int main() {
    TrainingTraceSettings settings;
    settings.persist_enabled = false;
    TrainingTraceCollector::Instance().Configure(settings);
    TrainingTraceCollector::Instance().StartRun("task-lifecycle-regression");
    try {
        ShutdownRetiresQueuedAndStopsRunning();
        CompletionQueuedBeforeShutdownIsDiscarded();
        SubmitDuringShutdownIsRejected();
        UncooperativeTaskIsReleasedNotAwaited();
        RetiredTaskExplicitPostsAreDiscarded();
        RunHereRestoresGenerationAfterFailure();
        PumpRechecksGenerationAfterRestart();
        OwnerScopedLifetime();
        RunAsyncOwnerParameterScopesProjectSession();
        SubmitAfterShutdownRestarts();
        FinishedTaskReleasesItsCaptures();
        RunHereIsListedOnTheCallingThread();
        CleanupCanReenterManager();
        TaskSnapshotOwnsItsStatus();
        LateInterruptAndStatusCopies();
        SkippedTasksReleasePayloads();

        // Last by design. Process teardown must never revive the pool.
        auto& manager = AsyncTaskManager::Instance();
        manager.Initialize(1);
        int deliveries = 0;
        manager.PostToMainThread([&] { ++deliveries; });
        const auto exit = manager.ShutdownForExit(2s);
        Check(exit.drained && exit.callbacks_discarded == 1, "final stop discards queued UI callbacks");
        manager.Initialize(1);
        auto late = std::make_shared<LambdaTask>("late panel task", [](LambdaTask&) {});
        manager.Submit(late);
        Check(late->GetState() == TaskState::Cancelled, "a destructor cannot restart the worker pool");
        manager.PostToMainThread([&] { ++deliveries; });
        manager.ProcessCompletedCallbacks();
        Check(!deliveries && manager.IsShuttingDown(), "final stop rejects late UI callbacks");
        Check(manager.Shutdown(2s).drained && manager.IsShuttingDown(), "repeat shutdown stays closed");
        std::cout << "PASS: " << checks << " task lifecycle checks\n";
        return 0;
    } catch (const std::exception& e) {
        AsyncTaskManager::Instance().Shutdown(2s);
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
