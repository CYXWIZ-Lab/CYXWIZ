#pragma once
#include "loader_sample.h"

#include "crash_run_recorder.h"
#include "run_measure.h"
#include "training_randomness.h"
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

inline bool IsTrainingTaskAttentionStatus(std::string_view status) {
    return status == "warning" ||
        status == "error" ||
        status == "failed" ||
        status == "cancel_requested" ||
        status == "cancelled";
}

struct PinMemoryTransferStatus;
struct ArrayFireHostSyncEvent;
struct NeuralDispatchEvent;
struct ExecutionDeviceContext;

// The canvas needs just the most recent node in the active run. Own the
// displayed text so a writer can evict the event immediately after the read.
struct TrainingNodeProgress {
    int node_id;
    std::string task_name;
    std::string stage;
    std::string message;
    float task_progress;
    uint64_t processed_items;
    uint64_t total_items;
    uint64_t estimated_memory_bytes;
};

struct TrainingTraceEvent {
    uint64_t sequence = 0;
    std::optional<LoaderSample> loader;
    std::string timestamp;
    std::string run_id;
    std::string stage;
    std::string thread_id;
    int epoch = 0;
    int batch = 0;
    int total_batches = 0;
    float loss = 0.0f;
    // None: the run has no accuracy, or the event gives none; the file then
    // holds none.
    float accuracy = kNoAccuracy;
    float validation_loss = 0.0f;
    float validation_accuracy = kNoAccuracy;
    float duration_ms = 0.0f;
    // Milliseconds from the run's start to this event's end, for the Runtime
    // Timeline's time axis. -1: a run recorded before events carried it.
    double run_ms = -1.0;
    uint64_t cpu_allocated_bytes = 0;
    uint64_t cpu_peak_bytes = 0;
    uint64_t af_allocated_bytes = 0;
    uint64_t af_locked_bytes = 0;
    uint64_t af_alloc_buffers = 0;
    uint64_t af_lock_buffers = 0;
    std::string status = "ok";
    std::string message;
    std::string metric_scope;
    std::string checkpoint_path;
    bool is_best_checkpoint = false;
    std::string terminal_reason;
    uint64_t task_id = 0;
    std::string task_name;
    std::string task_stage;
    float task_progress = 0.0f;
    int node_id = -1;
    std::string node_name;
    uint64_t estimated_memory_bytes = 0;
    uint64_t available_memory_bytes = 0;
    uint64_t safe_memory_budget_bytes = 0;
    std::string memory_risk_level;
    bool process_memory_detected = false;
    uint64_t process_resident_memory_bytes = 0;
    uint64_t process_private_memory_bytes = 0;
    uint64_t process_resident_growth_bytes = 0;
    std::string process_private_memory_name;
    std::string process_memory_source;
    uint64_t processed_items = 0;
    uint64_t total_items = 0;
    bool pin_memory_requested = false;
    std::string transfer_mode;
    std::string transfer_reason;
    std::string transfer_backend;
    int transfer_batch_size = 0;
    std::string compute_backend;
    std::string stage_backend;
    int stage_device_id = 0;
    std::string stage_device_name;
    std::string requested_backend;
    int requested_device_id = 0;
    std::string effective_backend;
    int effective_device_id = 0;
    std::string effective_device_name;
    std::string execution_platform;
    std::string execution_context_id;
    std::string physical_fingerprint;
    std::string identity_confidence;
    bool requested_qualification_evidence_available = false;
    bool requested_route_qualified = false;
    std::string requested_qualification_matrix_id;
    std::string requested_qualification_message;
    bool effective_qualification_evidence_available = false;
    bool effective_route_qualified = false;
    std::string effective_qualification_matrix_id;
    std::string effective_qualification_message;
    uint64_t capability_generation = 0;
    bool activation_succeeded = false;
    bool execution_validated = false;
    bool selection_fallback_applied = false;
    std::string preflight_stage;
    int preflight_error_code = 0;
    std::string execution_policy;
    uint64_t arrayfire_host_sync_bytes = 0;
    std::string arrayfire_host_sync_reason;
    std::string arrayfire_host_sync_category;
    std::string arrayfire_host_sync_operation;
    std::vector<size_t> arrayfire_host_sync_shape;
    std::string arrayfire_host_sync_dtype;
    std::string arrayfire_host_sync_layout;
    std::string placement_fingerprint;
    uint64_t placement_entry_count = 0;
    std::string placement_summary;
};

// Time spent per training stage over the run (TOFIX118 P8). Without the
// profiling fence (CYXWIZ_PROFILE_STAGE_SYNC=1) GPU stages measure dispatch;
// device time then shows up at the next host sync (loss/metric readback).
struct TrainingTraceStageTiming {
    std::string stage;
    uint64_t count = 0;
    double total_ms = 0.0;
    double max_ms = 0.0;
};

struct TrainingTraceHostSyncGroup {
    std::string category;
    std::string reason;
    std::string operation;
    std::vector<size_t> shape;
    std::string dtype;
    std::string layout;
    uint64_t event_count = 0;
    uint64_t bytes = 0;
};

// Device/status widgets do not need the event history or grouped diagnostics.
struct TrainingDeviceTrace {
    bool available = false;
    std::string run_id;
    std::string status;
    std::string latest_timestamp;
    std::string placement_fingerprint;
    uint64_t placement_entry_count = 0;
    std::string requested_backend;
    int requested_device_id = 0;
    std::string effective_backend;
    int effective_device_id = 0;
    std::string effective_device_name;
    std::string physical_fingerprint;
    std::string identity_confidence;
    bool requested_qualification_evidence_available = false;
    bool requested_route_qualified = false;
    std::string requested_qualification_matrix_id;
    bool effective_qualification_evidence_available = false;
    bool effective_route_qualified = false;
    std::string effective_qualification_matrix_id;
    bool execution_validated = false;
    bool selection_fallback_applied = false;
    std::string preflight_stage;
    std::string execution_policy;
};

struct TrainingTraceSummary {
    TrainingRandomness randomness;
    bool available = false;
    std::string run_id;
    std::string status;
    std::string latest_stage;
    std::string latest_timestamp;
    int latest_epoch = 0;
    int latest_batch = 0;
    int latest_total_batches = 0;
    float latest_loss = 0.0f;
    float latest_accuracy = kNoAccuracy;
    std::vector<TrainingTraceEvent> recent_events, loader_events;
    std::vector<TrainingTraceEvent> materialization_events;
    std::vector<std::string> warnings;
    uint64_t transfer_event_count = 0;
    uint64_t transfer_known_bytes = 0;
    std::string transfer_summary;
    uint64_t synchronization_event_count = 0;
    uint64_t synchronization_known_bytes = 0;
    std::string synchronization_summary;
    uint64_t arrayfire_host_sync_count = 0;
    uint64_t arrayfire_host_sync_bytes = 0;
    std::vector<TrainingTraceHostSyncGroup> arrayfire_host_sync_groups;
    std::vector<TrainingTraceStageTiming> stage_timings;
    std::string arrayfire_host_sync_summary;
    // Host-to-device uploads the batchers made (batch_uploads.h), grouped
    // like the reads: category = batcher, operation = part, reason = why.
    uint64_t host_upload_count = 0;
    uint64_t host_upload_bytes = 0;
    std::vector<TrainingTraceHostSyncGroup> host_upload_groups;
    std::string host_upload_summary;
    // Native provider dispatches (cyxwiz/neural_provider_dispatch.h), grouped:
    // category = provider ("no provider" when none serves the device),
    // operation = "<layer> <op>", reason = ran / declined / failed /
    // not_served, layout = device. A not_served group counts reports, not
    // calls (the dispatch reports it once per op and run), and is left out of
    // provider_dispatch_count, which counts the calls a provider answered.
    uint64_t provider_dispatch_count = 0;
    std::vector<TrainingTraceHostSyncGroup> provider_groups;
    std::string provider_summary;
    std::string placement_fingerprint;
    uint64_t placement_entry_count = 0;
    std::string placement_summary;
    // The run's compute path record in one line (compute_path_record.h): what
    // was expected, planned and ran, and whether a part left its expected
    // path. Empty when the run recorded none.
    std::string compute_path_summary;
    bool compute_path_off_expected = false;
    std::string execution_platform;
    std::string requested_backend;
    int requested_device_id = 0;
    std::string effective_backend;
    int effective_device_id = 0;
    std::string effective_device_name;
    std::string execution_context_id;
    std::string physical_fingerprint;
    std::string identity_confidence;
    bool requested_qualification_evidence_available = false;
    bool requested_route_qualified = false;
    std::string requested_qualification_matrix_id;
    std::string requested_qualification_message;
    bool effective_qualification_evidence_available = false;
    bool effective_route_qualified = false;
    std::string effective_qualification_matrix_id;
    std::string effective_qualification_message;
    bool activation_succeeded = false;
    bool execution_validated = false;
    bool selection_fallback_applied = false;
    std::string preflight_stage;
    int preflight_error_code = 0;
    std::string execution_policy;
    uint64_t declared_output_boundary_count = 0;
    std::string residency_verdict;
    std::string residency_reason;
};

namespace training_trace_detail {

inline void RemoveLegacyNonAttentionTaskWarnings(
    TrainingTraceSummary& summary) {
    for (const auto& event : summary.recent_events) {
        const bool is_task_event =
            event.metric_scope == "task" || event.task_id != 0;
        if (!is_task_event ||
            IsTrainingTaskAttentionStatus(event.status) ||
            event.message.empty()) {
            continue;
        }

        const std::string legacy_warning =
            event.task_name + ": " + event.message;
        const auto warning = std::find(
            summary.warnings.begin(), summary.warnings.end(), legacy_warning);
        if (warning != summary.warnings.end()) {
            summary.warnings.erase(warning);
        }
    }
}

} // namespace training_trace_detail

// persist_every_n_events: a routine write of the trace file every N events,
// made by the collector's writer thread, off the recording (training)
// thread. Failures, warnings, run start and end, checkpoints and the
// other forced writes are on disk when the recording call returns.
struct TrainingTraceSettings {
    bool persist_enabled = true;
    int persist_every_n_events = 1000;
    size_t max_recent_events = 200;
};

class TrainingTraceCollector {
public:
    static TrainingTraceCollector& Instance();
    // Writes what the writer thread still holds, then stops it.
    ~TrainingTraceCollector();
    TrainingTraceCollector(const TrainingTraceCollector&) = delete;
    TrainingTraceCollector& operator=(const TrainingTraceCollector&) = delete;

    long long StartRun(const std::string& run_id);
    // Rebind an active preparation trace to the runtime's canonical run ID
    // without discarding already-recorded materialization evidence.
    bool ContinueRun(const std::string& run_id);
    // When the current trace started (steady clock); ContinueRun keeps it,
    // StartRun sets it, so it names one run across a rename.
    long long RunStartedNs() const { return run_started_ns_.load(std::memory_order_relaxed); }
    void RecordStage(TrainingTraceStage stage,
                     int epoch,
                     int batch,
                     int total_batches,
                     float loss = 0.0f,
                     float accuracy = kNoAccuracy,
                     float duration_ms = 0.0f,
                     const std::string& status = "ok",
                     const std::string& message = "",
                     const LoaderSample* loader = nullptr);
    // Adds a stage duration to the run's totals without recording an event.
    void RecordStageTiming(TrainingTraceStage stage, float duration_ms);
    // Same totals for a named span, e.g. "ModelForward 03 TransformerDecoder".
    void RecordNamedTiming(const std::string& name, float duration_ms);
    // Clears the stage/layer totals (e.g. after warm-up, which includes
    // one-time kernel compilation).
    void ResetTimings();
    void RecordRuntimeWarning(const std::string& source,
                              const std::string& message);
    void RecordRuntimeEvent(const std::string& stage,
                            const std::string& message,
                            const std::string& status = "ok");
    void RecordPinMemoryTransferStatus(
        const PinMemoryTransferStatus& status,
        const std::string& message,
        const std::string& severity);
    void RecordArrayFireHostSync(const ArrayFireHostSyncEvent& sync);
    // One host-to-device upload (event_count and bytes of `upload` added to
    // its group); nothing when no run is recording.
    void RecordHostUpload(const TrainingTraceHostSyncGroup& upload);
    // How the first outcome of a provider group shows in the run's events.
    enum class ProviderDispatchNote {
        Warning,      // a provider declined or failed: worth a look
        Information,  // no provider serves the device, and something can be done: said once, never a warning
        None,         // counted only (ran; or nothing is offered for the op on the device, the designed path)
    };
    // One provider dispatch outcome. The first outcome of a group is also a
    // runtime event with its detail, as `note` says: a warning for a
    // declined or failed call, an "ok" event for an op no provider serves.
    void RecordProviderDispatch(const TrainingTraceHostSyncGroup& dispatch,
                                const std::string& detail, ProviderDispatchNote note);
    void RecordTrainingRandomness(const TrainingRandomness& randomness);
    void RecordExecutionDeviceContext(
        const ExecutionDeviceContext& context);
    void RecordPlacementPlan(const std::string& fingerprint,
                             uint64_t entry_count,
                             const std::string& placement_summary,
                             const std::string& message);
    // The run's compute path record, as its one outcome line: kept in the
    // run's summary, and added to its events as `stage` (information, or a
    // warning when a part left its expected path). A later call replaces the
    // line; the event is added only when the line changed.
    void RecordComputePathRecord(const std::string& stage, const std::string& line, bool off_expected_path);
    void RecordTaskProgress(uint64_t task_id,
                            const std::string& task_name,
                            const std::string& task_stage,
                            float progress,
                            const std::string& message,
                            const std::string& status = "running",
                            int node_id = -1,
                            const std::string& node_name = "",
                            uint64_t estimated_memory_bytes = 0,
                            uint64_t processed_items = 0,
                            uint64_t total_items = 0,
                            const std::string& memory_risk_level = "",
                            uint64_t available_memory_bytes = 0,
                            uint64_t safe_memory_budget_bytes = 0,
                            bool process_memory_detected = false,
                            uint64_t process_resident_memory_bytes = 0,
                            uint64_t process_private_memory_bytes = 0,
                            uint64_t process_resident_growth_bytes = 0,
                            const std::string& process_private_memory_name = "",
                            const std::string& process_memory_source = "",
                            std::optional<long long> trace_start = {});
    void RecordTaskEvent(TrainingTraceEvent event, std::optional<long long> trace_start,
                         bool ends_preparation = false);
    void RecordValidationMetrics(int epoch,
                                 float train_loss,
                                 float train_accuracy,
                                 float validation_loss,
                                 float validation_accuracy,
                                 float duration_ms = 0.0f);
    void RecordCheckpointSaved(int epoch,
                               const std::string& checkpoint_path,
                               float validation_loss,
                               float validation_accuracy,
                               bool is_best_checkpoint);
    void RecordCheckpointRestored(int epoch,
                                  const std::string& checkpoint_path,
                                  float validation_loss,
                                  float validation_accuracy);
    void RecordHeldOutTestMetrics(
        int epoch,
        float test_loss,
        float test_accuracy,
        const std::string& active_model_provenance,
        const std::string& checkpoint_path);
    void RecordTerminalEvent(const std::string& terminal_status,
                             const std::string& terminal_reason,
                             int epoch,
                             float loss,
                             float accuracy,
                             std::optional<long long> finish_if_active = {});
    void FinishRun(const std::string& status);

    void Configure(const TrainingTraceSettings& settings);
    TrainingTraceSettings GetSettings() const;
    bool IsRunning() const;
    std::optional<TrainingNodeProgress> LatestNodeProgress() const;
    TrainingTraceSummary Snapshot() const;
    // Each reader owns its cursor. Zero requests the first snapshot.
    std::optional<TrainingTraceSummary> SnapshotIfChanged(uint64_t& cursor) const;
    // Returns when the trace file holds every snapshot handed to the writer
    // thread so far (a routine write still being made included).
    void FlushPersistedTrace();
    static TrainingTraceSummary LatestTrace();
    static TrainingDeviceTrace LatestDeviceTrace();
    static std::optional<TrainingTraceSummary> LoadLastTrace();

private:
    // Writes the trace file (training_trace_collector.cpp).
    class FileWriter;

    friend class ScopedProbeDiagnostics;
    TrainingTraceCollector();

    // Snapshot() before the run-level fields derived from its events.
    TrainingTraceSummary SnapshotLocked() const;
    // A forced write is on disk when this returns; a routine one (every
    // persist_every_n_events events) goes to the writer thread.
    void MaybePersistLocked(bool force);
    // Milliseconds since StartRun (an atomic start: events are stamped from
    // several threads, some outside the lock).
    double RunMsLocked() const;
    std::atomic<long long> run_started_ns_{0};

    mutable std::mutex mutex_;
    uint64_t revision_ = 1;
    TrainingRandomness randomness_;
    std::string run_id_;
    std::string status_ = "idle";
    uint64_t next_sequence_ = 0;
    std::deque<TrainingTraceEvent> events_, loader_events_;
    std::deque<TrainingTraceEvent> materialization_events_;
    std::vector<std::string> warnings_;
    TrainingTraceEvent execution_context_event_;
    bool has_execution_context_event_ = false;
    TrainingTraceEvent placement_plan_event_;
    bool has_placement_plan_event_ = false;
    uint64_t transfer_event_count_ = 0;
    uint64_t transfer_known_bytes_ = 0;
    std::map<std::string, uint64_t> transfer_reason_counts_;
    uint64_t synchronization_event_count_ = 0;
    uint64_t synchronization_known_bytes_ = 0;
    std::map<std::string, uint64_t> synchronization_reason_counts_;
    uint64_t arrayfire_host_sync_count_ = 0;
    uint64_t arrayfire_host_sync_bytes_ = 0;
    std::map<std::string, TrainingTraceHostSyncGroup>
        arrayfire_host_sync_groups_;
    uint64_t host_upload_count_ = 0;
    uint64_t host_upload_bytes_ = 0;
    std::map<std::string, TrainingTraceHostSyncGroup> host_upload_groups_;
    uint64_t provider_dispatch_count_ = 0;
    std::map<std::string, TrainingTraceHostSyncGroup> provider_groups_;
    std::string compute_path_summary_;
    bool compute_path_off_expected_ = false;
    std::map<std::string, TrainingTraceStageTiming> stage_timings_;
    uint64_t declared_output_boundary_count_ = 0;
    TrainingTraceSettings settings_;
    size_t events_since_write_ = 0;
    // Numbers the snapshots handed to writer_, in recording order (under
    // mutex_): the writer never writes one older than a write it has made.
    uint64_t write_sequence_ = 0;
    // Its own locks (training_trace_collector.cpp); set once, never null.
    const std::unique_ptr<FileWriter> writer_;
};

// The run's provider dispatch observer (ScopedNeuralDispatchObserver):
// records the outcome into the active trace.
void RecordNeuralDispatchForActiveTrace(const NeuralDispatchEvent& event);

} // namespace cyxwiz
