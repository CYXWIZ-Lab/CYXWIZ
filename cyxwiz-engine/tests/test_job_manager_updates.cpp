// TOFIX254 B19: real JobManager stream callbacks, without sockets or a GUI.
#include "core/async_task_manager.h"
#include "network/job_manager.h"
#include "network/p2p_client.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#ifdef STATUS_IN_PROGRESS
#undef STATUS_IN_PROGRESS
#endif
#ifdef STATUS_ERROR
#undef STATUS_ERROR
#endif

namespace network {
struct JobManagerTestAccess {
    static void Add(JobManager& manager, const std::string& id = "job") {
        ActiveJob job;
        job.job_id = id;
        job.status.set_job_id(id);
        job.status.set_status(cyxwiz::protocol::STATUS_IN_PROGRESS);
        job.last_update = std::chrono::steady_clock::now();
        job.is_p2p_job = true;
        manager.active_jobs_.push_back(std::move(job));
    }
    static auto Begin(JobManager& manager, const std::string& id = "job") {
        return manager.MakeStreamCallbacks(*manager.FindJob(id));
    }
    static std::weak_ptr<const void> Owner(const JobManager& manager) {
        return manager.callback_owner_;
    }
};
}  // namespace network

namespace {
using Access = network::JobManagerTestAccess;
using Manager = network::JobManager;
using namespace std::chrono_literals;
int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void Pump() {
    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
}

template <typename Function>
void OnWorker(Function function) {
    std::packaged_task<void()> task(std::move(function));
    auto done = task.get_future();
    std::thread worker(std::move(task));
    Check(done.wait_for(5s) == std::future_status::ready, "stream callback worker finishes");
    worker.join();
    done.get();
}

const cyxwiz::protocol::JobStatus& Status(const Manager& manager) {
    const auto& jobs = manager.GetActiveJobs();
    const auto it = std::find_if(jobs.begin(), jobs.end(), [](const auto& job) {
        return job.job_id == "job";
    });
    Check(it != jobs.end(), "fixture job exists");
    return it->status;
}

template <typename Callbacks>
void OldEvents(const Callbacks& callbacks) {
    network::TrainingProgress progress;
    progress.current_epoch = 7;
    progress.progress_percentage = 67.0;
    progress.metrics["stale"] = 1.0;
    callbacks.progress(progress);
    network::TrainingComplete complete;
    complete.success = true;
    complete.final_metrics["stale"] = 2.0f;
    callbacks.complete(complete);
    callbacks.error("stale error", true);
}

void PayloadsAndOrdering() {
    Manager manager(nullptr);
    Access::Add(manager);
    const auto callbacks = Access::Begin(manager);
    OnWorker([callbacks] {
        network::TrainingProgress progress;
        progress.current_epoch = 2;
        progress.progress_percentage = 25.0;
        progress.metrics["loss"] = 0.5;
        callbacks.progress(progress);
        progress.current_epoch = 99;
        progress.metrics.clear();
    });
    Check(Status(manager).progress() == 0.0 && Status(manager).metrics().empty(),
          "worker does not publish progress into the live job");
    Pump();
    Check(Status(manager).progress() == 0.25 && Status(manager).current_epoch() == 2 &&
              Status(manager).metrics().at("loss") == 0.5,
          "main pump publishes an owned progress payload");

    OnWorker([callbacks] {
        network::TrainingProgress progress;
        progress.progress_percentage = 75.0;
        progress.metrics["loss"] = 0.25;
        callbacks.progress(progress);
        network::TrainingComplete complete;
        complete.success = true;
        complete.final_metrics["loss"] = 0.125f;
        callbacks.complete(complete);
        complete.success = false;
        complete.final_metrics.clear();
    });
    Check(Status(manager).status() == cyxwiz::protocol::STATUS_IN_PROGRESS &&
              Status(manager).progress() == 0.25, "completion also waits for the main pump");
    Pump();
    Check(Status(manager).status() == cyxwiz::protocol::STATUS_COMPLETED &&
              Status(manager).progress() == 1.0 && Status(manager).metrics().at("loss") == 0.125,
          "progress then completion retain FIFO order and owned final metrics");

    OnWorker([callbacks] { callbacks.error("nonfatal", false); });
    Pump();
    Check(Status(manager).status() == cyxwiz::protocol::STATUS_COMPLETED &&
              !Status(manager).has_error(), "nonfatal error does not change terminal status");
    OnWorker([callbacks] {
        std::string message = "owned fatal error";
        callbacks.error(message, true);
        message.clear();
    });
    Check(!Status(manager).has_error(), "fatal error waits for the main pump");
    Pump();
    Check(Status(manager).status() == cyxwiz::protocol::STATUS_ERROR &&
              Status(manager).error().message() == "owned fatal error",
          "fatal error text is copied before its source is released");

    Manager failed_manager(nullptr);
    Access::Add(failed_manager);
    const auto failed = Access::Begin(failed_manager);
    OnWorker([failed] {
        network::TrainingComplete complete;
        complete.success = false;
        failed.complete(complete);
    });
    Check(Status(failed_manager).status() == cyxwiz::protocol::STATUS_IN_PROGRESS &&
              Status(failed_manager).progress() == 0.0, "failed completion waits for the pump");
    Pump();
    Check(Status(failed_manager).status() == cyxwiz::protocol::STATUS_ERROR &&
              Status(failed_manager).progress() == 1.0, "failed completion preserves existing status semantics");
}

void VectorGrowthWhilePublishing() {
    Manager manager(nullptr);
    Access::Add(manager);
    const auto callbacks = Access::Begin(manager);
    std::promise<void> entered, release;
    auto ready = entered.get_future();
    std::packaged_task<void()> task([callbacks, &entered, go = release.get_future()] {
        entered.set_value();
        if (go.wait_for(5s) != std::future_status::ready)
            throw std::runtime_error("vector-growth release timeout");
        for (unsigned i = 1; i <= 256; ++i) {
            network::TrainingProgress progress;
            progress.current_epoch = i;
            progress.progress_percentage = i % 100;
            callbacks.progress(progress);
        }
    });
    auto done = task.get_future();
    std::thread worker(std::move(task));
    Check(ready.wait_for(5s) == std::future_status::ready, "publishing worker reaches the gate");
    release.set_value();
    for (unsigned i = 0; i < 256; ++i) Access::Add(manager, "other-" + std::to_string(i));
    Check(done.wait_for(5s) == std::future_status::ready, "publication finishes during vector growth");
    worker.join();
    done.get();
    Check(Status(manager).current_epoch() == 0, "vector growth cannot expose unpumped worker writes");
    Pump();
    Check(Status(manager).current_epoch() == 256 && Status(manager).progress() == 0.56,
          "delivery finds the current job after vector reallocation");
}

enum class Retirement { Cancel, Delete, Remove, Clear, Close, Disconnect, Retry, FailedRestart };

void RetiredAttempts() {
    for (const auto action : {Retirement::Cancel, Retirement::Delete, Retirement::Remove,
                              Retirement::Clear, Retirement::Close, Retirement::Disconnect,
                              Retirement::Retry, Retirement::FailedRestart}) {
        Manager manager(nullptr);
        Access::Add(manager);
        const auto old = Access::Begin(manager);
        // A caller may retain this snapshot. Weak expiry alone cannot identify a retry.
        const auto retained_job = manager.GetActiveJobs().front();
        OnWorker([old] { OldEvents(old); });
        switch (action) {
        case Retirement::Cancel: manager.CancelJob("job"); break;
        case Retirement::Delete:
            Check(!manager.DeleteJob("job"), "offline deletion reports failure");
            break;
        case Retirement::Remove: manager.RemoveLocalJob("job"); break;
        case Retirement::Clear: manager.ClearAllLocalJobs(); break;
        case Retirement::Close: manager.CloseAllP2PConnections(); break;
        case Retirement::Disconnect: manager.OnServerDisconnected(); break;
        case Retirement::Retry: break;
        case Retirement::FailedRestart:
            Check(!manager.StartP2PExecution("job"), "missing node address rejects restart before RPC");
            break;
        }
        if (action != Retirement::Retry)
            Check(retained_job.is_cancelled->load(), "retirement cancels before releasing the job");
        if (manager.GetActiveJobs().empty()) Access::Add(manager);
        const auto current = Access::Begin(manager);
        Check(retained_job.is_cancelled->load(), "a new attempt never revives the retired flag");
        Pump();
        Check(Status(manager).status() == cyxwiz::protocol::STATUS_IN_PROGRESS &&
                  Status(manager).progress() == 0.0 && Status(manager).metrics().empty() &&
                  !Status(manager).has_error(), "queued old attempt cannot alter a replacement");
        OnWorker([old, current] {
            OldEvents(old);
            network::TrainingProgress progress;
            progress.progress_percentage = 12.0;
            current.progress(progress);
        });
        Pump();
        Check(Status(manager).status() == cyxwiz::protocol::STATUS_IN_PROGRESS &&
                  Status(manager).progress() == 0.12 && Status(manager).metrics().empty() &&
                  !Status(manager).has_error(), "late old attempt is ignored while the current one works");
    }
}

void ManagerDestruction() {
    for (const bool destroy_during_pump : {false, true}) {
        auto manager = std::make_unique<Manager>(nullptr);
        Access::Add(*manager);
        const auto callbacks = Access::Begin(*manager);
        const auto retained_job = manager->GetActiveJobs().front();
        const auto owner = Access::Owner(*manager);
        if (destroy_during_pump) {
            // The queue is already drained into a local batch when destruction
            // runs; CancelOwnedBy alone cannot remove the following entries.
            cyxwiz::AsyncTaskManager::Instance().PostToMainThread([&] { manager.reset(); });
        }
        OnWorker([callbacks] { OldEvents(callbacks); });
        if (!destroy_during_pump) manager.reset();
        Pump();
        Check(!manager && owner.expired(), "destruction expires callback ownership before delivery");
        Check(retained_job.is_cancelled->load(), "destruction retires active stream attempts");

        auto replacement = std::make_unique<Manager>(nullptr);
        Access::Add(*replacement);
        const auto fresh = Access::Begin(*replacement);
        OnWorker([callbacks, fresh] {
            OldEvents(callbacks);
            network::TrainingProgress progress;
            progress.progress_percentage = 50.0;
            fresh.progress(progress);
        });
        Pump();
        Check(Status(*replacement).status() == cyxwiz::protocol::STATUS_IN_PROGRESS &&
                  Status(*replacement).progress() == 0.5 && Status(*replacement).metrics().empty(),
              "late destroyed-owner events cannot alter a new manager");
    }
}
}  // namespace

int main() {
    auto& async = cyxwiz::AsyncTaskManager::Instance();
    async.Initialize(1);
    try {
        PayloadsAndOrdering();
        VectorGrowthWhilePublishing();
        RetiredAttempts();
        ManagerDestruction();
        Check(async.Shutdown(2s).drained, "callback fixture shuts down cleanly");
        std::cout << "JobManager callback checks passed: " << checks << '\n';
        return 0;
    } catch (const std::exception& error) {
        async.Shutdown(2s);
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
