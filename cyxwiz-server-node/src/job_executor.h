#pragma once

#include <string>
#include <memory>
#include <functional>
#include <unordered_map>
#include <thread>
#include <condition_variable>
#include <mutex>
#include <atomic>
#include <vector>
#include <optional>

// Protocol includes
#include "job.pb.h"

// Backend includes
#include <cyxwiz/cyxwiz.h>

// Core includes
#include "core/executable_model.h"
#include "core/graph_training_job_timing.h"
#include "core/training_failure.h"

namespace cyxwiz {
namespace servernode {

// Forward declarations
class NodeClient;

/**
 * Training metrics for progress reporting
 */
struct TrainingMetrics {
    int current_epoch = 0;
    int total_epochs = 0;
    double loss = 0.0;
    double accuracy = 0.0;  // below 0: the run has none (kNoAccuracy, the Engine's run_measure.h)
    double learning_rate = 0.0;
    int64_t samples_processed = 0;
    int64_t time_elapsed_ms = 0;
    std::unordered_map<std::string, double> custom_metrics;
    // Live position within the run (TOFIX118 P4c), from the batch callback;
    // current_epoch above stays the last completed epoch.
    int running_epoch = 0;          // 1-based epoch in progress
    int current_batch = 0;          // 1-based batch within it
    int total_batches = 0;          // batches per epoch
    double fraction_complete = 0.0; // 0..1 over all epochs
    double samples_per_second = 0.0;
    double eta_seconds = -1.0;      // < 0 while still estimating
};

/**
 * Callback types for progress reporting
 */
using ProgressCallback = std::function<void(const std::string& job_id, double progress, const TrainingMetrics& metrics)>;
using CompletionCallback = std::function<void(const std::string& job_id, bool success, const std::string& error_msg)>;

/**
 * Job Executor - Executes ML training jobs using cyxwiz-backend
 *
 * Features:
 * - Asynchronous job execution in background threads
 * - Dataset loading from local files or URIs
 * - Progress reporting with metrics
 * - Job cancellation support
 * - Result saving
 */
class JobExecutor {
public:
    explicit JobExecutor(const std::string& node_id);
    ~JobExecutor();

    // Execute a job asynchronously
    bool ExecuteJobAsync(const protocol::JobConfig& job_config);

    // Cancel a running job
    bool CancelJob(const std::string& job_id);
    // Stop a running job, writing a resume checkpoint at the batch it stops
    // on; its checkpoints stay for a resume (TOFIX118 gap 6).
    bool StopJobWithCheckpoint(const std::string& job_id);
    // The same for every job, and waits until they have ended.
    void StopAllWithCheckpoint();

    // Pause a running job
    bool PauseJob(const std::string& job_id);

    // Resume a paused job
    bool ResumeJob(const std::string& job_id);

    // Stop a running job (same as cancel, for P2P API consistency)
    bool StopJob(const std::string& job_id);

    // Get current model weights (for checkpointing)
    std::vector<char> GetCurrentWeights(const std::string& job_id);

    // Load weights into a job's model
    bool LoadWeights(const std::string& job_id, const std::vector<char>& weights);

    // Check if a job is running
    bool IsJobRunning(const std::string& job_id) const;

    // Check if a job is paused
    bool IsJobPaused(const std::string& job_id) const;

    // Get active job count
    size_t GetActiveJobCount() const;

    // Each running job's id and the memory its Engine measured for it (0: not known).
    std::vector<std::pair<std::string, std::uint64_t>> ActiveJobMemory() const;

    // Set progress callback
    void SetProgressCallback(ProgressCallback callback);

    // A resume checkpoint of a running job was written (TOFIX118 P4e-3).
    using CheckpointCallback = std::function<void(const std::string& job_id, const std::string& checkpoint,
                                                  int epoch, int next_batch)>;
    void SetCheckpointCallback(CheckpointCallback callback);

    // Set completion callback
    void SetCompletionCallback(CompletionCallback callback);

    // Callbacks of one job, in place of the three above, so that jobs running
    // together do not take each other's. Clear them, with what Set returned,
    // before what they use goes away: it waits for a call that is under way, and
    // leaves alone what a later run of the job set.
    struct JobCallbacks {
        ProgressCallback progress;
        CheckpointCallback checkpoint;
        CompletionCallback completion;
    };
    struct JobCallbackSlot;
    std::shared_ptr<JobCallbackSlot> SetJobCallbacks(const std::string& job_id, JobCallbacks callbacks);
    void ClearJobCallbacks(const std::string& job_id, const std::shared_ptr<JobCallbackSlot>& slot);

    // Waits until a job that was told to stop has ended; false: it still runs.
    bool WaitUntilEnded(const std::string& job_id, std::chrono::milliseconds limit) const;

    // The job's prepare/train split once training ended; readable from the
    // completion callback (TOFIX118 P3).
    std::optional<cyxwiz::GraphTrainingJobTiming> GetJobRunTiming(const std::string& job_id);
    // Why the job's training failed (None when it did not); readable from the
    // completion callback (TOFIX118 P4a).
    cyxwiz::TrainingFailureKind GetJobFailure(const std::string& job_id);

    // Set node client for progress reporting
    void SetNodeClient(NodeClient* client);


private:
    // Job execution state
    struct JobState {
        std::thread worker_thread;
        std::atomic<bool> should_cancel{false};
        std::atomic<bool> stop_with_checkpoint{false};
        std::atomic<bool> is_running{false};
        std::atomic<bool> is_paused{false};  // Pause flag for P2P control
        protocol::JobConfig config;
        TrainingMetrics current_metrics;
        std::chrono::steady_clock::time_point start_time;

        // Model storage for weights extraction
        std::unique_ptr<cyxwiz::IExecutableModel> model;  // what RunGraphTrainingJob hands back
        std::mutex model_mutex;
        // The shared runner's time split and failure category (guarded by
        // model_mutex).
        std::optional<cyxwiz::GraphTrainingJobTiming> run_timing;
        cyxwiz::TrainingFailureKind failure = cyxwiz::TrainingFailureKind::None;

        // Pause/resume synchronization
        std::condition_variable pause_cv;
        std::mutex pause_mutex;
    };

    // Execute job in worker thread (synchronous)
    void ExecuteJob(const std::string& job_id);


    // Training loop
    bool RunTraining(const std::string& job_id, JobState* state);

    // Result saving
    bool SaveResults(const std::string& job_id, cyxwiz::Model* model, const TrainingMetrics& final_metrics);

    // Progress reporting
    void ReportProgress(const std::string& job_id, JobState* state);

    // Member variables
    std::string node_id_;

    // Job management
    std::unordered_map<std::string, std::unique_ptr<JobState>> active_jobs_;
    mutable std::mutex jobs_mutex_;

    // Callbacks
    ProgressCallback progress_callback_;
    CheckpointCallback checkpoint_callback_;
    CompletionCallback completion_callback_;
    std::unordered_map<std::string, std::shared_ptr<JobCallbackSlot>> job_callbacks_;
    std::mutex callback_mutex_;  // guards the four above; held during a call of the first three
    // Calls `member` of the job's own callbacks when it has some, else `common`.
    template <class Callback, class... Args>
    void Call(Callback JobCallbacks::*member, const Callback& common, const std::string& job_id, const Args&... args);

    // Node client for reporting
    NodeClient* node_client_ = nullptr;

    // Progress reporting interval (milliseconds)
    int progress_interval_ms_ = 1000;
};

} // namespace servernode
} // namespace cyxwiz
