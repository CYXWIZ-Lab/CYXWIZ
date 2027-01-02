#pragma once

#include <filesystem>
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

// Core includes
#include "core/job_admission.h"
#include "core/graph_training_job_timing.h"
#include "job_program.h"
#include "stop_reason.h"

#include <cyxwiz/device.h>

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
    double accuracy = -1.0;  // below 0: none yet, or the run has none (kNoAccuracy, the Engine's run_measure.h)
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
 * Job Executor - runs the node's training jobs, each in a program of its own
 * (cyxwiz-node-job, see job_program.h). One thread for each job tells that program
 * what the node wants, and passes on what it reports.
 */
class JobExecutor {
public:
    // `job_program`: cyxwiz-node-job's full path
    JobExecutor(const std::string& node_id, std::filesystem::path job_program);
    ~JobExecutor();

    // From now on the program of each job is closed in (core/closed_in.h)
    void CloseJobsIn(const core::JobBounds& bounds) { closed_in_ = bounds; }
    // Starts the program as for a job, and waits for its first word, a minute at most. Why it cannot
    // train here; empty: it can.
    std::string TryJobProgram(const std::function<bool()>& give_up = {});
    // Has the program take one step of a small training of the node's own on this path, closed in as a
    // job. Why it does not work; empty: it does; nothing: that is not known. It does not work without
    // being closed in either (another program can have the card), its time was over, memory or the disk
    // was full, or `give_up` said so.
    std::optional<std::string> TryPath(const ProcessDeviceSelection& path, const std::function<bool()>& give_up = {});
    // The path on which a job that was closed in could not begin since this was asked last
    std::optional<ProcessDeviceSelection> TakeRefusedPath();

    // Execute a job asynchronously; `reservation`: the one it came with, if any
    bool ExecuteJobAsync(const protocol::JobConfig& job_config, const std::string& reservation = {});

    // Cancel a running job
    bool CancelJob(const std::string& job_id, const StopReason& why);
    // Stop a running job, writing a resume checkpoint at the batch it stops
    // on; its checkpoints stay for a resume (TOFIX118 gap 6).
    bool StopJobWithCheckpoint(const std::string& job_id, const StopReason& why);
    // The same for every job, and waits until they have ended.
    void StopAllWithCheckpoint();

    // Pause a running job
    bool PauseJob(const std::string& job_id);

    // Resume a paused job
    bool ResumeJob(const std::string& job_id);

    // Has the job's program write its model to `file`, in a folder that is there. False
    // with the reason: there is none to use. Only from the callback `save`.
    bool SaveModel(const std::string& job_id, const std::filesystem::path& file, std::string& problem);

    // Get active job count
    size_t GetActiveJobCount() const;

    // Each running job's id and the memory its Engine measured for it (0: not known).
    std::vector<std::pair<std::string, std::uint64_t>> ActiveJobMemory() const;

    // A resume checkpoint of a running job was written (TOFIX118 P4e-3); `model_sha256`
    // of its model, empty when it is not known. The training waits for the callback.
    using CheckpointCallback = std::function<void(const std::string& job_id, const std::string& model_sha256,
                                                  int epoch, int next_batch)>;
    // The training `finished`, or was stopped and has a model so far: now that
    // model can go to disk (SaveModel). With a `problem` a finished job has
    // failed. Its checkpoints stay either way: whoever sent it removes them once
    // nobody has to go on from them.
    using SaveCallback = std::function<void(const std::string& job_id, bool finished, std::string& problem)>;

    // What one job tells whoever sent it. Clear them, with what Set returned,
    // before what they use goes away: it waits for a call that is under way, and
    // leaves alone what a later run of the job set.
    struct JobCallbacks {
        ProgressCallback progress;
        CheckpointCallback checkpoint;
        CompletionCallback completion;
        SaveCallback save;
        // What the job needs by this node's own count, before it takes it; `decision`: whether it may
        std::function<void(const std::string& job_id, std::uint64_t bytes, cyxwiz::AdmissionDecision& decision)> memory;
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

    // How long a job that was told to stop may take; for the jobs started from now on
    void SetStopLimits(const JobStopLimits& limits);
    // After that a job that was told to stop has ended, whatever its program does
    std::chrono::milliseconds LongestStop() const;

private:
    // Job execution state
    struct JobState {
        std::thread worker_thread;
        std::atomic<bool> should_cancel{false};
        std::atomic<bool> stop_with_checkpoint{false};
        std::atomic<bool> is_running{false};
        std::atomic<bool> is_paused{false};  // Pause flag for P2P control
        StopReason stop_reason;              // the first one; guarded by jobs_mutex_
        protocol::JobConfig config;
        std::string reservation;
        TrainingMetrics current_metrics;
        std::chrono::steady_clock::time_point start_time;

        std::unique_ptr<JobProgram> program;  // only for the worker thread

        // How the run ended: its time split and failure category
        std::mutex end_mutex;
        std::optional<cyxwiz::GraphTrainingJobTiming> run_timing;
        cyxwiz::TrainingFailureKind failure = cyxwiz::TrainingFailureKind::None;
    };

    // Execute job in worker thread (synchronous)
    void ExecuteJob(const std::string& job_id);

    // How the job ended, for the node's list of jobs
    void NoteEnd(const std::string& job_id, JobState* state, bool success, const std::string& error);

    // What a training that did not fail came to
    enum class Trained {
        Finished,
        Stopped,  // as it was told: its program has a model so far
        Ended     // it did not stop in its time, and its program was ended
    };
    Trained RunTraining(const std::string& job_id, JobState* state);
    static void SetFailure(JobState& state, cyxwiz::TrainingFailureKind kind);

    // How the program of a job on `path` starts, with what this node allows
    JobProgramStart StartOn(const std::optional<ProcessDeviceSelection>& path, const cyxwiz::DeviceInfo& device) const;
    struct Tried {
        std::string why;            // it does not work; empty: it does
        bool says_nothing = false;  // of the device: it did not start, had no room, or its time was over
    };
    Tried TryOut(const JobProgramStart& start, const std::function<bool()>& give_up,
                 const nodejob::TrainingJob* trial = nullptr);

    // Progress reporting
    void ReportProgress(const std::string& job_id, JobState* state);

    // Member variables
    std::string node_id_;
    std::filesystem::path job_program_;
    std::optional<core::JobBounds> closed_in_;  // set before the first job
    std::filesystem::path failed_check_log_;
    JobStopLimits stop_limits_;  // guarded by jobs_mutex_
    std::optional<ProcessDeviceSelection> refused_path_;  // the same

    // Job management
    std::unordered_map<std::string, std::shared_ptr<JobState>> active_jobs_;
    mutable std::mutex jobs_mutex_;

    // Callbacks
    std::unordered_map<std::string, std::shared_ptr<JobCallbackSlot>> job_callbacks_;
    std::mutex callback_mutex_;
    template <class Callback, class... Args>
    void Call(Callback JobCallbacks::*member, const std::string& job_id, Args&&... args);

    // Node client for reporting
    NodeClient* node_client_ = nullptr;
};

} // namespace servernode
} // namespace cyxwiz
