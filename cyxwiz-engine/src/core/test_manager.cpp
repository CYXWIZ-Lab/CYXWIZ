#include "test_manager.h"
#include <spdlog/spdlog.h>
#include <exception>

namespace cyxwiz {

// Tracking tasks may outlive a run, including during shutdown. They own
// neither the manager nor its full result, only this small progress record.
struct TestManager::RunProgress {
    std::mutex mutex;
    int current_batch = 0;
    int total_batches = 0;
    float accuracy = 0.0f;
    bool finished = false;
    std::string failure;
};

namespace {

std::string TestingTaskMetricSummary(float accuracy) {
    if (!(accuracy >= 0.0f && accuracy <= 1.0f)) return {};
    return " - Acc: " + std::to_string(static_cast<int>(accuracy * 100)) + "%";
}

} // namespace

TestManager& TestManager::Instance() {
    static TestManager instance;
    return instance;
}

TestManager::~TestManager() {
    StopTesting();
    WaitForTestingStop();
}

void TestManager::WaitForTestingStop() {
    // The worker may need mutex_ to finish. This wait is for owned shutdown only.
    if (testing_thread_ && testing_thread_->joinable()) testing_thread_->join();
}

TestingMetrics TestManager::GetCurrentMetrics() const {
    std::shared_ptr<const TestingMetrics> completed;
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        if (!completed_) {
            TestingMetrics metrics;
            if (progress_) {
                std::lock_guard<std::mutex> progress_lock(progress_->mutex);
                metrics.current_batch = progress_->current_batch;
                metrics.total_batches = progress_->total_batches;
                metrics.test_accuracy = progress_->accuracy;
                metrics.is_testing = true;
            }
            return metrics;
        }
        completed = completed_;
    }
    return *completed;
}

bool TestManager::StartTesting(
    TrainingConfiguration config,
    TestRoleBuilder test_role,
    int batch_size,
    std::shared_ptr<IExecutableModel> model,
    TestCompleteCallback on_complete,
    std::optional<ProcessDeviceSelection> model_device,
    std::optional<TrainedRun> trained,
    TestedWords tested)
{
    // Check if already testing
    if (is_testing_.load()) {
        spdlog::warn("TestManager: Cannot start testing - already testing");
        return false;
    }

    std::unique_lock<std::mutex> lock(mutex_);

    // Double-check after acquiring lock
    if (is_testing_.load()) {
        return false;
    }

    // Create executor
    auto executor = std::make_unique<TestExecutor>(std::move(config), std::move(test_role));

    // Set model if provided
    if (model) {
        executor->SetModel(model, model_device);
    }
    if (trained) executor->SetTrainedRun(std::move(*trained));

    // A previous tracker may still be asleep when the next test begins.
    // Each task follows its own run and never copies the completed rows.
    auto progress = std::make_shared<RunProgress>();
    {
        std::lock_guard<std::mutex> metrics_lock(metrics_mutex_);
        progress_ = progress;
        completed_.reset();
    }

    // Set state
    is_testing_.store(true);
    stop_requested_.store(false);

    // Create async task for visibility in Tasks panel
    std::string task_name = "Testing Model";
    current_task_id_.store(AsyncTaskManager::Instance().RunAsync(
        task_name,
        [progress](LambdaTask& task) {
            while (!task.ShouldStop()) {
                int batch, total;
                float accuracy;
                {
                    std::lock_guard<std::mutex> lock(progress->mutex);
                    if (progress->finished) {
                        if (!progress->failure.empty()) throw std::runtime_error(progress->failure);
                        break;
                    }
                    batch = progress->current_batch;
                    total = progress->total_batches;
                    accuracy = progress->accuracy;
                }
                task.ReportProgress(total > 0 ? static_cast<float>(batch) / total : 0.0f,
                    "Batch " + std::to_string(batch) + "/" + std::to_string(total) +
                    TestingTaskMetricSummary(accuracy));
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            task.MarkCompleted();
        },
        nullptr,  // progress callback
        nullptr   // completion callback
    ));

    // Notify start callback
    lock.unlock();
    if (on_testing_start_) {
        on_testing_start_("Testing Model");
    }

    // Wait for previous thread if any
    if (testing_thread_ && testing_thread_->joinable()) {
        testing_thread_->join();
    }

    // Start testing thread
    testing_thread_ = std::make_unique<std::thread>(
        &TestManager::TestingThreadFunc, this,
        std::move(executor), batch_size, on_complete, std::move(tested)
    );

    spdlog::info("TestManager: Started testing (batch_size={})", batch_size);
    return true;
}

void TestManager::StopTesting() {
    if (!is_testing_.load()) {
        return;
    }

    spdlog::info("TestManager: Stopping testing...");
    stop_requested_.store(true);

    // Stop the executor
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_executor_) {
            current_executor_->Stop();
        }
    }

    // Cancel the async task
    uint64_t task_id = current_task_id_.load();
    if (task_id != 0) {
        AsyncTaskManager::Instance().Cancel(task_id);
    }
}

void TestManager::TestingThreadFunc(
    std::unique_ptr<TestExecutor> executor,
    int batch_size,
    TestCompleteCallback on_complete,
    TestedWords tested)
{
    spdlog::info("TestManager: Testing thread started");

    // Store executor reference; apply and clear the one-shot quick-test limit
    {
        std::lock_guard<std::mutex> lock(mutex_);
        executor->SetBatchLimit(next_run_batch_limit_);
        next_run_batch_limit_ = 0;
        current_executor_ = std::move(executor);
    }

    TestingMetrics result;

    // Check if stop was requested before testing started
    if (stop_requested_.load()) {
        spdlog::info("TestManager: Testing cancelled before start");
    } else {
        // Run testing
        TestExecutor* exec = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            exec = current_executor_.get();
        }

        if (exec) {
            // Set up batch callback for progress updates
            auto batch_callback = [this, progress = progress_](int batch, int total, float accuracy) {
                {
                    std::lock_guard<std::mutex> lock(progress->mutex);
                    progress->current_batch = batch;
                    progress->total_batches = total;
                    progress->accuracy = accuracy;
                }

                if (on_progress_) {
                    on_progress_(batch, total, accuracy);
                }
            };

            std::string failure;
            try {
                exec->Test(batch_size, batch_callback);
            } catch (const std::exception& ex) {
                spdlog::error("TestManager: Testing failed: {}", ex.what());
                failure = std::string("Testing failed: ") + ex.what();
            } catch (...) {
                spdlog::error("TestManager: Testing failed with unknown error");
                failure = "Testing failed with unknown error";
            }
            // No completion callback can still be borrowing this executor.
            result = exec->TakeMetrics();
            if (!failure.empty()) {
                result.is_complete = false;
                result.status_message = std::move(failure);
            }
        }
    }

    if (stop_requested_.load() && (result.is_complete || result.status_message.empty())) {
        result.is_complete = false;
        result.status_message = "Testing stopped";
    }
    result.is_testing = false;
    result.tested_model = std::move(tested.model);
    result.tested_dataset = std::move(tested.dataset);
    const auto snapshot = std::make_shared<const TestingMetrics>(std::move(result));
    const auto& final_metrics = *snapshot;
    const bool success = final_metrics.is_complete;
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        completed_ = snapshot;
        std::lock_guard<std::mutex> progress_lock(progress_->mutex);
        progress_->finished = true;
        if (!success && final_metrics.status_message.rfind("Testing failed", 0) == 0)
            progress_->failure = final_metrics.status_message;
    }

    TestingEndCallback end_callback;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        end_callback = on_testing_end_;
        current_executor_.reset();
    }

    if (success) {
        if (final_metrics.measure)
            spdlog::info("TestManager: Testing completed! {}: {}", final_metrics.measure->name,
                         MeasureTestWords(*final_metrics.measure, final_metrics.test_measure));
        if (MeasuredInsteadOfAccuracy(final_metrics.measure)) {
            // No accuracy, MAE or RMSE.
        } else if (final_metrics.regression_mode) {
            spdlog::info(
                "TestManager: Regression testing completed! "
                "MAE: {:.4f}, RMSE: {:.4f}",
                final_metrics.test_mae, final_metrics.test_rmse);
        } else {
            spdlog::info("TestManager: Testing completed! Accuracy: {:.2f}%",
                         final_metrics.test_accuracy * 100);
        }
    } else {
        spdlog::error(
            "TestManager: {}",
            final_metrics.status_message.empty()
                ? "Testing stopped"
                : final_metrics.status_message);
    }
    current_task_id_.store(0);
    // No worker cleanup may acquire mutex_ after publishing inactive.
    is_testing_.store(false);
    AsyncTaskManager::Instance().PostToMainThread(
        [this, success, snapshot,
         end_callback = std::move(end_callback), on_complete = std::move(on_complete)] {
            if (success) {
                last_results_ = snapshot;
                ++last_results_serial_;
            }
            if (end_callback) end_callback(success, *snapshot);
            if (on_complete && success) on_complete(*snapshot);
        });

}

} // namespace cyxwiz
