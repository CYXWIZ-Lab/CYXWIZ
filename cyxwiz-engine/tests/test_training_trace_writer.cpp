// The training trace's file writer: a routine write (every N events) is made
// by the collector's writer thread, not on the recording (training) thread;
// a forced write (warning, failure, run start and end) is on disk when the
// recording call returns and is never overwritten by an older routine
// snapshot; a run started, or the process ended, with a write pending loses
// nothing and leaves no thread behind.

#include "core/atomic_json_file.h"
#include "core/child_process.h"
#include "core/debug_run_paths.h"
#include "core/execution_device_context.h"
#include "core/run_measure.h"
#include "core/studio_replay_scope.h"
#include "core/training_trace_collector.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace cyxwiz;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

std::filesystem::path TracePath() {
    return GetDebugRunRoot() / "current_training_trace.json";
}

nlohmann::json ReadTrace(const std::filesystem::path& path) {
    auto trace = ReadJsonFileWithRetry(path);
    return trace ? *trace : nlohmann::json::object();
}

std::string LastEventMessage(const nlohmann::json& trace) {
    if (!trace.contains("events") || !trace["events"].is_array() || trace["events"].empty()) return {};
    return trace["events"].back().value("message", "");
}

double MillisecondsOf(const std::function<void()>& call) {
    const auto start = std::chrono::steady_clock::now();
    call();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// A long trace: its file takes long enough to write that a write made on
// the recording thread shows in the recording call's time.
void FillLongTrace(TrainingTraceCollector& collector, const std::string& run_id) {
    TrainingTraceSettings settings;
    settings.persist_enabled = true;
    settings.persist_every_n_events = 1000000;  // no routine write while filling
    settings.max_recent_events = 2000;
    collector.Configure(settings);
    collector.StartRun(run_id);
    const std::string detail(2048, 'x');
    for (int index = 0; index < 2000; ++index) {
        collector.RecordRuntimeEvent("Fill", "fill " + std::to_string(index) + " " + detail);
    }
    settings.persist_every_n_events = 1;  // every event from here is a routine write
    collector.Configure(settings);
}

void CheckDeviceTrace(TrainingTraceCollector& collector, const std::filesystem::path& path) {
    // Exercise the persisted cache before the first in-process run.
    std::filesystem::create_directories(path.parent_path());
    Check(WriteJsonFileAtomically(path, {{"run_id", "saved"}, {"status", "completed"},
                                         {"effective_backend", "arrayfire_cpu"},
                                         {"placement_entry_count", 7}}), "write saved trace");
    const auto saved = collector.LatestDeviceTrace();
    Check(saved.available && saved.run_id == "saved" && saved.status == "completed" &&
              saved.effective_backend == "arrayfire_cpu" && saved.placement_entry_count == 7 &&
              collector.LatestTrace().effective_backend == saved.effective_backend,
          "device widgets and full diagnostics agree before a live run");
    TrainingTraceSettings settings;
    settings.persist_enabled = false;
    settings.max_recent_events = 20;
    collector.Configure(settings);
    collector.StartRun("live");
    ExecutionDeviceContext context;
    context.valid = true;
    context.route_identity = "test-route";
    context.requested_backend = "arrayfire_cuda";
    context.effective_backend = "arrayfire_opencl";
    context.effective_device_id = 2;
    context.device_name = "test device";
    context.execution_validated = true;
    context.selection_fallback_applied = true;
    context.effective_qualification.matrix_id = "test-matrix";
    collector.RecordExecutionDeviceContext(context);
    collector.RecordPlacementPlan("test-plan", 5, "placements", "planned");
    for (int i = 0; i < 30; ++i) collector.RecordRuntimeEvent("Batch", "training");
    const auto full = collector.LatestTrace();
    const auto view = collector.LatestDeviceTrace();
    Check(full.recent_events.size() == 20 && view.run_id == "live" && view.status == "running" &&
              view.latest_timestamp == full.latest_timestamp && !view.latest_timestamp.empty() &&
              view.requested_backend == context.requested_backend &&
              view.effective_backend == full.effective_backend && view.effective_device_id == 2 &&
              view.effective_device_name == context.device_name && view.execution_validated &&
              view.selection_fallback_applied && view.effective_qualification_matrix_id == "test-matrix" &&
              view.placement_fingerprint == "test-plan" && view.placement_entry_count == 5,
          "route and placement survive event eviction");
    collector.FinishRun("completed");
    Check(collector.LatestDeviceTrace().status == "completed", "terminal device status");
    collector.StartRun("unbound");
    const auto fresh = collector.LatestDeviceTrace();
    Check(fresh.run_id == "unbound" && fresh.effective_backend.empty() &&
              fresh.placement_fingerprint.empty() && !fresh.execution_validated,
          "new run does not inherit the previous device or plan");
    collector.FinishRun("completed");
}

void CheckSplitMetrics(TrainingTraceCollector& collector) {
    const auto before = collector.GetSettings();
    TrainingTraceSettings settings;
    settings.max_recent_events = 20;
    collector.Configure(settings);
    collector.StartRun("split-metrics");
    constexpr auto kind = RunMetric::Concordance;
    collector.SetRunMetric(kind);
    collector.RecordStage(TrainingTraceStage::BatchCallback, 1, 1, 2, .25f);
    Check(collector.Scores().batch_pending && !collector.Scores().train.value, "batch has no provisional concordance");
    const auto score = [](int epoch, float loss, float value) {
        RunMeasureValue measured;
        if (value >= 0.f) measured.value = value;
        return ReportScore(RunMetric::Concordance, epoch, loss, 0, 0, 0, &measured);
    };
    collector.RecordEpochMetrics(score(1, .2f, 0), score(1, .3f, .81239f), 3.f);
    collector.RecordCheckpointSaved(1, "winner", .3f, 0, true);
    const auto pair = collector.Snapshot();
    Check(pair.scores.train.value == 0.f && !pair.scores.batch_pending, "a real zero survives");
    Check(pair.scores.train.sequence != pair.scores.validation.sequence &&
          pair.recent_events.at(1).reading && pair.recent_events.at(1).reading->value == 0.f &&
          pair.recent_events.at(2).reading && pair.recent_events.at(2).reading->value == .81239f,
          "the two result buttons identify distinct measurements");
    collector.RecordEpochMetrics(score(2, 0, .1f), {}, 4.f);
    Check(collector.Scores().validation_skipped && collector.Scores().validation.epoch == 1,
          "skipping validation preserves the earlier observation with its epoch");
    collector.RecordEpochMetrics(score(3, .15f, .72f), score(3, .13f, -1.f), 2.f);
    collector.RecordCheckpointSaved(3, "resume", .13f, 0, false);
    collector.RecordTaskProgress(41, "unrelated", "BackgroundWork", .5f, "background");
    const auto snapshot = collector.Snapshot();
    Check(snapshot.latest_stage == "CheckpointSaved" && !snapshot.recent_events.back().reading &&
          !snapshot.recent_events.back().training_task, "an overlapping task is inspectable but does not own this training run");
    for (int i = 0; i < 28; ++i) collector.RecordRuntimeEvent("Compute", "timing");
    collector.RecordCheckpointRestored(1, "winner", .3f, 0, .81239f, 13);
    auto test = score(1, .09f, .645f);
    test.samples = 37;
    collector.RecordHeldOutTestMetrics(test, "restored", "winner");
    collector.FinishRun("completed");
    collector.FlushPersistedTrace();
    const auto saved = TrainingTraceCollector::LoadLastTrace();
    Check(saved && saved->run_id == "split-metrics" && saved->scores.kind == kind &&
          saved->scores.best_path == "winner" && saved->scores.best.value == .81239f &&
          saved->scores.restored.step == 13 && saved->scores.train.epoch == 3 && saved->latest_loss == .15f &&
          saved->scores.validation.no_pairs && !saved->scores.validation.value &&
          saved->scores.test.epoch == 1 && saved->scores.test.samples == 37 &&
          saved->recent_events.front().sequence > saved->scores.best.sequence,
          "typed results, active model and test survive event eviction and disk reload");
    collector.StartRun("long-run");
    collector.SetRunMetric(kind);
    collector.RecordEpochMetrics(score(68, 4.5f, .68f), score(68, 4.487f, .73f), 5.f);
    collector.RecordCheckpointSaved(68, "best-68", 4.487f, 0, true);
    collector.RecordEpochMetrics(score(108, 4.42f, .78f), score(108, 4.4f, .71f), 6.f);
    collector.RecordRuntimeEvent("ResumeCheckpoint.Saved", "resume-108");
    collector.RecordTerminalEvent("early_stopped", "validation_c_index_plateau_patience_40", 108, 4.42f, 0);
    collector.RecordCheckpointRestored(68, "best-68", 4.487f, 0, .73f, 68);
    collector.RecordHeldOutTestMetrics(score(68, 4.61f, .69f), "restored", "best-68");
    const auto long_run = collector.Snapshot();
    Check(long_run.latest_epoch == 108 && long_run.scores.validation.epoch == 108 &&
          long_run.scores.best.epoch == 68 && long_run.scores.best.loss == 4.487f &&
          long_run.scores.test.epoch == 68 && long_run.scores.best_path == "best-68",
          "stop at 108, restore 68 even though a later epoch had lower loss and a resume write");
    collector.FinishRun("early_stopped");
    collector.StartRun("next");
    Check(!collector.Scores().train.epoch && !collector.Scores().best.epoch &&
          collector.Scores().kind == RunMetric::Unknown, "new run clears the last selection");
    collector.FinishRun("completed");
    collector.Configure(before);
}

void CheckTraceCursor(TrainingTraceCollector& collector) {
    auto settings = collector.GetSettings();
    settings.persist_enabled = false;
    collector.Configure(settings);
    uint64_t cursor = 0, other = 0;
    collector.StartRun("preparation");
    auto first = collector.SnapshotIfChanged(cursor);
    Check(first && first->run_id == "preparation" && !collector.SnapshotIfChanged(cursor),
          "unchanged refresh skips the history even with persistence off");
    Check(collector.SnapshotIfChanged(other).has_value(), "independent debugger readers");
    const auto origin = collector.RunStartedNs();
    TrainingTraceEvent event;
    event.metric_scope = "materialization";
    event.stage = "Cache hit";
    event.node_id = -1;
    collector.RecordTaskEvent(event, std::nullopt);
    collector.RecordTaskProgress(4,"Catalog","Loading",0.2f,"background");
    Check(collector.Snapshot().materialization_events.empty(), "exclude unrelated and unscoped tasks");
    collector.RecordTaskEvent(event, origin);
    Check(collector.ContinueRun("canonical"), "rename preparation");
    const auto renamed = collector.SnapshotIfChanged(cursor);
    Check(renamed && renamed->run_id == "canonical", "rename advances the cursor");
    Check(renamed->materialization_events.size() == 1 &&
          renamed->materialization_events.front().run_id == "canonical" &&
          renamed->materialization_events.front().stage == "Cache hit",
          "adopt only the matching run-level handoff");
    collector.RecordTaskEvent(event, origin - 1);
    Check(collector.Snapshot().materialization_events.size() == 1, "discard a delayed handoff");
    collector.RecordNamedTiming("stage", 1.0f);
    Check(collector.SnapshotIfChanged(cursor).has_value(), "named timing without an event");
    collector.ResetTimings();
    Check(collector.SnapshotIfChanged(cursor).has_value(), "reset without an event");
    collector.RecordStageTiming(TrainingTraceStage::Forward, 2.0f);
    Check(collector.SnapshotIfChanged(cursor).has_value(), "stage timing without an event");
    TrainingTraceHostSyncGroup group;
    group.event_count = 1;
    group.bytes = 4;
    collector.RecordHostUpload(group);
    Check(collector.SnapshotIfChanged(cursor).has_value(), "upload without an event");
    collector.RecordProviderDispatch(group, "", TrainingTraceCollector::ProviderDispatchNote::None);
    Check(collector.SnapshotIfChanged(cursor).has_value(), "dispatch without an event");
    collector.RecordRuntimeEvent("step", "forward");
    Check(collector.SnapshotIfChanged(cursor).has_value(), "new event reaches the debugger");
    collector.FinishRun("completed");
    const auto terminal = collector.SnapshotIfChanged(cursor);
    Check(terminal && terminal->status == "completed" && !collector.SnapshotIfChanged(cursor),
          "finish without an event refreshes exactly once");
    collector.StartRun("canonical");
    auto restarted = collector.SnapshotIfChanged(cursor);
    Check(restarted && restarted->status == "running" && restarted->recent_events.empty(),
          "reused display ID starts a fresh history");
    collector.FinishRun("completed");
}

void CompareDeviceReads(TrainingTraceCollector& collector) {
    uint64_t cursor = 0;
    Check(collector.SnapshotIfChanged(cursor).has_value(), "initial debugger refresh");
    int skipped = 0;
    const double unchanged_ms = MillisecondsOf([&] {
        for (int i = 0; i < 10; ++i) if (!collector.SnapshotIfChanged(cursor)) ++skipped;
    });
    Check(skipped == 10, "ten unchanged refreshes skip materializing 2000 events");
    std::cout << "10 unchanged debugger reads in ms: " << unchanged_ms << '\n';
    int matches = 0;
    const double full_ms = MillisecondsOf([&] {
        for (int i = 0; i < 10; ++i)
            matches += collector.LatestTrace().run_id == "routine-off-thread";
    });
    const double device_ms = MillisecondsOf([&] {
        for (int i = 0; i < 10; ++i)
            matches += collector.LatestDeviceTrace().run_id == "routine-off-thread";
    });
    Check(matches == 20, "device view identifies the same long run");
    std::cout << "10 reads of 2000 events: full " << full_ms << " ms, device "
              << device_ms << " ms\n";
}
void CheckCanvasTrace(TrainingTraceCollector& collector) {
    TrainingTraceSettings settings;
    settings.persist_enabled = false;
    settings.max_recent_events = 200;
    collector.Configure(settings);
    collector.StartRun("prepare");
    Check(collector.IsRunning() && !collector.LatestNodeProgress(), "empty run has no active node");
    for (int i = 0; i < 200; ++i)
        collector.RecordTaskProgress(1, "Prepare", "Features", 0.5f, "decoding", "running", i, "input", 4096, 4, 8);
    const auto prepared = collector.Snapshot();
    Check(prepared.recent_events.size() == 200 && prepared.recent_events.front().sequence == 1 &&
              prepared.recent_events.front().node_id == 0 && prepared.recent_events.back().sequence == 200 &&
              prepared.materialization_events.size() == 200 && prepared.materialization_events.back().sequence == 200,
          "one numbered event per task update shared across both histories");
    uint64_t cursor = 0;
    collector.SnapshotIfChanged(cursor);
    {
        const auto folder = GetDebugRunRoot() / "verification";
        StudioReplayScope replay(folder);
        auto& isolated = TrainingTraceCollector::Instance();
        Check(&isolated != &collector, "replay has a private trace");
        isolated.StartRun("replay");
        isolated.RecordRuntimeEvent("Verify", "replayed batch");
        isolated.FinishRun("completed");
        Check(!std::filesystem::exists(folder / "current_training_trace.json"),
              "replay does not publish a trace file");
    }
    Check(!collector.SnapshotIfChanged(cursor) && collector.Snapshot().run_id == "prepare",
          "replay leaves the active trace and reader cursor unchanged");
    collector.RecordRuntimeEvent("Setup", "a newer event without a node");
    const auto progress = collector.LatestNodeProgress();
    Check(progress && progress->node_id == 199 && progress->stage == "Features" &&
              progress->task_name == "Prepare" && progress->message == "decoding" &&
              progress->task_progress == 0.5f && progress->estimated_memory_bytes == 4096 &&
              progress->processed_items == 4 && progress->total_items == 8,
          "canvas reads the last node even after unrelated events");

    // Diagnostic only. Machine load varies, correctness does not depend on timing.
    int sum = 0;
    const double history_ms = MillisecondsOf([&] {
        for (int i = 0; i < 100; ++i) {
            const auto trace = collector.Snapshot();
            for (auto it = trace.recent_events.rbegin(); it != trace.recent_events.rend(); ++it) {
                if (it->node_id >= 0) { sum += it->node_id; break; }
            }
        }
    });
    const double canvas_ms = MillisecondsOf([&] {
        for (int i = 0; i < 100; ++i) {
            if (const auto node = collector.LatestNodeProgress()) sum += node->node_id;
        }
    });
    Check(sum == 39800, "full trace and canvas agree");
    std::cout << "100 lookups in ms, history=" << history_ms << ", canvas=" << canvas_ms << '\n';

    settings.max_recent_events = 20;
    collector.Configure(settings);
    const auto limited = collector.Snapshot();
    Check(limited.recent_events.size() == 20 && limited.materialization_events.size() == 20 &&
              limited.materialization_events.front().node_id == 180, "both histories shrink on reconfiguration");
    for (int i = 0; i < 20; ++i) collector.RecordRuntimeEvent("Batch", "training");
    Check(!collector.LatestNodeProgress(), "retained materialization history cannot revive an expired badge");
    collector.RecordTaskProgress(2, "Continue", "", 0.25f, "", "running", 7);
    Check(collector.ContinueRun("train"), "attach the preparation trace");
    const auto attached = collector.LatestNodeProgress();
    Check(attached && attached->node_id == 7 && attached->stage == "TaskProgress", "fallback stage after attach");
    collector.FinishRun("completed");
    Check(!collector.IsRunning() && !collector.LatestNodeProgress(), "terminal run has no canvas badge");
    collector.StartRun("another");
    Check(!collector.LatestNodeProgress() && progress && progress->message == "decoding",
          "new run starts empty and older reads own their text");
    collector.FinishRun("completed");
}

int ExitWithPendingWrite(const std::filesystem::path& root) {
    ScopedDebugRunRootOverrideForTesting root_override(root);
    auto& collector = TrainingTraceCollector::Instance();
    FillLongTrace(collector, "exit-with-pending-write");
    collector.RecordRuntimeEvent("Routine", "routine being written");
    collector.RecordRuntimeEvent("Routine", "last routine event");  // waiting
    return EXIT_SUCCESS;  // the collector's destructor writes what is pending
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--exit-with-pending-write") {
        return ExitWithPendingWrite(argv[2]);
    }

    const auto root = std::filesystem::temp_directory_path() /
        ("cyxwiz_trace_writer_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    auto& collector = TrainingTraceCollector::Instance();
    const auto original_settings = collector.GetSettings();
    {
        ScopedDebugRunRootOverrideForTesting root_override(root);
        const auto path = TracePath();
        const std::string detail(2048, 'z');

        CheckDeviceTrace(collector, path);
        CheckCanvasTrace(collector);
        CheckTraceCursor(collector);
        CheckSplitMetrics(collector);

        // 1. A routine write does not run on the recording thread: the
        // recording call costs the copy only, a forced one the whole write.
        FillLongTrace(collector, "routine-off-thread");
        CompareDeviceReads(collector);
        std::vector<double> forced_ms;
        for (int index = 0; index < 3; ++index) {
            forced_ms.push_back(MillisecondsOf(
                [&] { collector.RecordRuntimeWarning("Forced", "timed forced " + std::to_string(index) + detail); }));
        }
        collector.FlushPersistedTrace();
        std::vector<double> routine_ms;
        for (int index = 0; index < 3; ++index) {
            routine_ms.push_back(MillisecondsOf(
                [&] { collector.RecordRuntimeEvent("Routine", "timed routine " + std::to_string(index) + detail); }));
        }
        collector.FlushPersistedTrace();
        const double forced_min = *std::min_element(forced_ms.begin(), forced_ms.end());
        const double routine_max = *std::max_element(routine_ms.begin(), routine_ms.end());
        std::cout << "forced write call: " << forced_min << " ms (fastest of 3); routine write call: "
                  << routine_max << " ms (slowest of 3)\n";
        Check(routine_max * 3.0 < forced_min,
              "a routine write should not be made on the recording thread (routine call " +
                  std::to_string(routine_max) + " ms, forced call " + std::to_string(forced_min) + " ms)");
        Check(LastEventMessage(ReadTrace(path)) == "timed routine 2" + detail,
              "the writer thread should write the latest routine snapshot");

        // 2. A forced write is on disk when the call returns, and an older
        // routine snapshot (one being written, one waiting) never replaces it.
        collector.RecordRuntimeEvent("Routine", "routine A");  // being written
        collector.RecordRuntimeEvent("Routine", "routine B");  // waiting
        collector.RecordRuntimeWarning("Forced", "forced C");
        Check(LastEventMessage(ReadTrace(path)) == "forced C",
              "a forced write should be on disk when the recording call returns");
        collector.FlushPersistedTrace();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        Check(LastEventMessage(ReadTrace(path)) == "forced C",
              "an older routine snapshot should never overwrite a forced write");

        // 3. A run started with a routine write pending: the new run's
        // trace is on disk at once and stays.
        collector.RecordRuntimeEvent("Routine", "routine before the next run");
        collector.StartRun("next-run");
        auto started = ReadTrace(path);
        Check(started.value("run_id", "") == "next-run" && started["events"].empty(),
              "a run's start should be on disk when StartRun returns, with a write pending");
        collector.FlushPersistedTrace();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        started = ReadTrace(path);
        Check(started.value("run_id", "") == "next-run" && started["events"].empty(),
              "the previous run's pending snapshot should not replace the new run's trace");
        Check(!std::filesystem::exists(path.string() + ".tmp"), "no temporary file should be left behind");
        collector.FinishRun("completed");
        collector.Configure(original_settings);
        collector.FlushPersistedTrace();
    }

    // 4. The process ends with a routine write pending: it is written and
    // the process exits (the writer thread stopped, nothing hangs).
    const auto exit_root = root / "exit";
    std::error_code ignored;
    const auto self = std::filesystem::absolute(argv[0], ignored);
    const int exit_code = core::RunHidden({self.string(), "--exit-with-pending-write", exit_root.string()});
    Check(exit_code == EXIT_SUCCESS, "the process with a pending write should exit cleanly (exit code " +
                                         std::to_string(exit_code) + ")");
    const auto exited = ReadTrace(exit_root / "current_training_trace.json");
    Check(exited.value("run_id", "") == "exit-with-pending-write" &&
              LastEventMessage(exited) == "last routine event",
          "the routine write pending at exit should be on disk");

    std::filesystem::remove_all(root, ignored);
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "training trace writer contract passed\n";
    return EXIT_SUCCESS;
}
