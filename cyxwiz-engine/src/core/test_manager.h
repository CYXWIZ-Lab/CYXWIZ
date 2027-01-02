#pragma once

#include "test_executor.h"
#include "graph_compiler.h"
#include "async_task_manager.h"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <memory>
#include <functional>
#include <string>
#include <thread>

namespace cyxwiz {

// What a test reads, in words (TestingMetrics::tested_model and tested_dataset).
struct TestedWords {
    std::string model, dataset;
};

/**
 * TestManager - Centralized manager for model testing sessions
 *
 * This singleton ensures only one testing session runs at a time.
 * Tests the trained model on test data and computes metrics.
 * Integrates with the async task system to show testing progress.
 */
class TestManager {
public:
    // Singleton access
    static TestManager& Instance();

    // Check if testing is currently active
    bool IsTestingActive() const { return is_testing_.load(); }

    // Get the current testing task ID (0 if none)
    uint64_t GetCurrentTaskId() const { return current_task_id_.load(); }

    // Get current testing metrics (thread-safe)
    TestingMetrics GetCurrentMetrics() const;

    // Published on the main thread. Keep the snapshot, rather than the
    // borrowed reference, for work that can outlive the next publication.
    const TestingMetrics& GetLastResults() const {
        static const TestingMetrics empty;
        return last_results_ ? *last_results_ : empty;
    }
    std::shared_ptr<const TestingMetrics> GetLastResultsSnapshot() const { return last_results_; }
    uint64_t LastResultsSerial() const { return last_results_serial_; }

    // Check if we have results from a completed test
    bool HasResults() const { return static_cast<bool>(last_results_); }

    // Quick test (TOFIX129 G3): the next test stops after this many batches.
    void SetNextRunBatchLimit(int batches) { next_run_batch_limit_ = batches; }

    /**
     * Start testing a model on a run's test role, built on the testing thread
     * (Run Test: the test role of the recipe ResolveRun picks for the graph's
     * data, TrainingRecipe::make_test; a table's: ArrowTestRole).
     * @param model Optional pre-trained model (if nullptr, builds from config)
     * @param trained The run that trained the model, when it is kept
     *        (TestExecutor::SetTrainedRun); nullopt for a model loaded from a file
     * @param tested What is tested, in words, for its results (TestingMetrics)
     * @return true if testing started, false if already testing
     */
    bool StartTesting(
        TrainingConfiguration config,
        TestRoleBuilder test_role,
        int batch_size,
        std::shared_ptr<IExecutableModel> model = nullptr,
        TestCompleteCallback on_complete = nullptr,
        std::optional<ProcessDeviceSelection> model_device = std::nullopt,
        std::optional<TrainedRun> trained = std::nullopt,
        TestedWords tested = {}
    );

    /**
     * Stop the current testing session
     */
    void StopTesting();
    // Shutdown only: never wait while holding the worker cleanup mutex.
    void WaitForTestingStop();

    // Callbacks for testing events
    using TestingStartCallback = std::function<void(const std::string& description)>;
    using TestingEndCallback = std::function<void(bool success, const TestingMetrics& metrics)>;
    using ProgressCallback = std::function<void(int batch, int total, float accuracy)>;

    void SetOnTestingStart(TestingStartCallback callback) { on_testing_start_ = callback; }
    void SetOnTestingEnd(TestingEndCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_); on_testing_end_ = std::move(callback);
    }
    void SetOnProgress(ProgressCallback callback) { on_progress_ = callback; }

private:
    TestManager() = default;
    ~TestManager();

    TestManager(const TestManager&) = delete;
    TestManager& operator=(const TestManager&) = delete;

    void TestingThreadFunc(
        std::unique_ptr<TestExecutor> executor,
        int batch_size,
        TestCompleteCallback on_complete,
        TestedWords tested
    );

    std::atomic<bool> is_testing_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> current_task_id_{0};

    mutable std::mutex mutex_;
    std::unique_ptr<TestExecutor> current_executor_;
    int next_run_batch_limit_ = 0;  // consumed by the next Start*; 0 = full test
    std::unique_ptr<std::thread> testing_thread_;

    // Each tracking task holds only its own progress fields. The worker,
    // last-result cache and queued callbacks share an immutable final result.
    struct RunProgress;
    mutable std::mutex metrics_mutex_;
    std::shared_ptr<RunProgress> progress_;
    std::shared_ptr<const TestingMetrics> completed_;

    // Last completed test results
    std::shared_ptr<const TestingMetrics> last_results_;
    uint64_t last_results_serial_ = 0;

    // Callbacks
    TestingStartCallback on_testing_start_;
    TestingEndCallback on_testing_end_;
    ProgressCallback on_progress_;
};

} // namespace cyxwiz
