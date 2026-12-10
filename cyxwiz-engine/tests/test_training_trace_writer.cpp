// The training trace's file writer: a routine write (every N events) is made
// by the collector's writer thread, not on the recording (training) thread;
// a forced write (warning, failure, run start and end) is on disk when the
// recording call returns and is never overwritten by an older routine
// snapshot; a run started, or the process ended, with a write pending loses
// nothing and leaves no thread behind.

#include "core/atomic_json_file.h"
#include "core/child_process.h"
#include "core/debug_run_paths.h"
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

// Child mode: end the process right after a routine write was handed over.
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

        // 1. A routine write does not run on the recording thread: the
        // recording call costs the copy only, a forced one the whole write.
        FillLongTrace(collector, "routine-off-thread");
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
