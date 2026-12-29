#pragma once

#include "graph_compiler.h"
#include "run_measure.h"
#include "training_run_scores.h"
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz {

enum class TrainingTraceStage {
    Start,
    GetNextBatch,
    Forward,
    ComputeLoss,
    // The batch's accuracy / metric counts and the report interval's reads
    // (timing only, no event).
    Metrics,
    Backward,
    // Weighting and summing gradients over accumulation steps (timing only).
    AccumulateGradients,
    UpdateParameters,
    BatchCallback,
    UIPlotUpdate,
    EpochComplete,
    Complete,
    EarlyStopped,
    Failed,
    Cancelled
};

struct CrashRunSummary {
    bool available = false;
    bool suspected_crash = false;
    std::string run_id;
    std::string status;
    std::string dataset_name;
    std::string backend;
    std::string last_stage;
    std::string last_event_time;
    int epoch = 0;
    int last_executed_epoch = 0;
    int batch = 0;
    int total_batches = 0;
    int epochs = 0;
    int batch_size = 0;
    size_t sample_count = 0;
    float loss = 0.0f;
    float accuracy = kNoAccuracy;
    RunMetric metric = RunMetric::Unknown;
    RunScore last_train;
    std::string file_path;
    std::string warning;
    std::string terminal_reason;
    std::string failure_reason;
    std::string checkpoint_used;
    int restored_checkpoint_epoch = 0;
    int restored_checkpoint_step = 0;
    std::string active_model_provenance;
    std::vector<std::string> panel_events;
    bool windows_crash_available = false;
    std::string windows_fault_module;
    std::string windows_exception_code;
    std::string windows_crash_time;
    std::string windows_report_id;
    std::string windows_report_path;
};

class CrashRunRecorder {
public:
    static CrashRunRecorder& Instance();

    void StartTrainingRun(const TrainingConfiguration& config,
                          int epochs,
                          int batch_size,
                          size_t sample_count);
    void UpdateSampleCount(size_t sample_count);
    void UpdateLastExecutedEpoch(int epoch, RunMetric kind = RunMetric::Unknown, const RunScore& train = {});

    void MarkStage(TrainingTraceStage stage,
                   int epoch,
                   int batch,
                   int total_batches,
                   float loss = 0.0f,
                   float accuracy = kNoAccuracy);
    void MarkPanelEvent(const std::string& action,
                        const std::string& detail = "");
    void MarkBackendEvent(const std::string& source,
                          const std::string& detail = "");
    void MarkActiveModelCheckpoint(const std::string& checkpoint_path,
                                   int checkpoint_epoch,
                                   int checkpoint_step,
                                   const std::string& provenance);

    void MarkCompleted(const std::string& reason = "completed_all_epochs");
    void MarkEarlyStopped(const std::string& reason);
    void MarkCancelled();
    void MarkFailed(const std::string& reason);

    static std::optional<CrashRunSummary> LoadLastRun();
    // A new training run's id: "train-<milliseconds since the epoch>".
    static std::string NewTrainingRunId();
    static const char* StageName(TrainingTraceStage stage);

private:
    friend class ScopedProbeDiagnostics;
    CrashRunRecorder() = default;

    void WriteLocked();
    // The per-batch marks (a stage, a panel or backend event, the sample
    // count): the file at most every kRoutineWriteInterval, so a batch does
    // not wait for several atomic file replaces (TOFIX178 0.6: 4 per batch
    // took 7 of an epoch's 9 s). The run's start, end, failure and
    // checkpoints write at once, with the latest state. After a native
    // crash the last stage can be that much older.
    void WriteRoutineLocked();
    static constexpr std::chrono::milliseconds kRoutineWriteInterval{200};
    std::chrono::steady_clock::time_point last_write_{};
    // The latest stage mark, kept raw (TOFIX242 2.2b, TRN-07): its time and
    // thread are formatted when the file is written or a later event lands,
    // not on every batch.
    void ApplyStageMarkLocked();
    const char* marked_stage_ = nullptr;
    std::chrono::system_clock::time_point marked_at_{};
    std::thread::id marked_thread_{};
    static std::string DomainName(PreprocessingDomain domain);
    static std::string BackendName();

    mutable std::mutex mutex_;
    bool active_ = false;
    std::string run_id_;
    std::string status_;
    std::string dataset_name_;
    std::string backend_;
    std::string last_stage_;
    std::string last_event_time_;
    std::string last_thread_id_;
    std::string failure_reason_;
    std::string terminal_reason_;
    std::string checkpoint_used_;
    int restored_checkpoint_epoch_ = 0;
    int restored_checkpoint_step_ = 0;
    std::string active_model_provenance_;
    int epoch_ = 0;
    int last_executed_epoch_ = 0;
    int batch_ = 0;
    int total_batches_ = 0;
    int epochs_ = 0;
    int batch_size_ = 0;
    size_t sample_count_ = 0;
    float loss_ = 0.0f;
    float accuracy_ = kNoAccuracy;
    RunMetric metric_ = RunMetric::Unknown;
    RunScore last_train_;
    std::string domain_;
    std::string file_path_;
    std::vector<std::string> panel_events_;
};

} // namespace cyxwiz
