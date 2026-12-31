#pragma once

#include "training_trace_collector.h"

#include <filesystem>
#include <utility>

namespace cyxwiz {

// A job estimate trains on its calling thread. Keep its run ID, events and
// crash record out of the user's last run, including on an exception.
class ScopedProbeDiagnostics {
public:
    explicit ScopedProbeDiagnostics(std::filesystem::path directory)
        : root(std::move(directory)), previous_(current_) {
        auto settings = trace.GetSettings();
        settings.persist_enabled = false;
        trace.Configure(settings);
        current_ = this;
    }
    ~ScopedProbeDiagnostics() { current_ = previous_; }
    ScopedProbeDiagnostics(const ScopedProbeDiagnostics&) = delete;
    ScopedProbeDiagnostics& operator=(const ScopedProbeDiagnostics&) = delete;

    static ScopedProbeDiagnostics* Current() { return current_; }

    const std::filesystem::path root;
    TrainingTraceCollector trace;
    CrashRunRecorder recorder;

private:
    inline static thread_local ScopedProbeDiagnostics* current_ = nullptr;
    ScopedProbeDiagnostics* previous_;
};

}  // namespace cyxwiz
