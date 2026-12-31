#pragma once

// When a training run ends before its epochs do: the Data Loader's Stop after
// steps and Stop after minutes, and the training time the minutes count.

#include "loader_settings.h"

#include <chrono>
#include <functional>
#include <string>

namespace cyxwiz {

// How long a run has trained: from its first epoch on (its training batches,
// validation, checkpoints and previews), without the time it stood paused or
// held at a breakpoint, and with what it trained before a resume. The training
// thread's alone.
class RunClock {
public:
    using Time = std::chrono::steady_clock::time_point;

    // Another source of time, for tests. Set before Start.
    void SetNow(std::function<Time()> now) { now_ = std::move(now); }
    void Start(double seconds_before);
    double Seconds() const;
    // Seconds that passed and were not training.
    void Exclude(double seconds) { before_ -= seconds; }
    Time Now() const { return now_ ? now_() : std::chrono::steady_clock::now(); }

private:
    std::function<Time()> now_;
    Time start_{};
    double before_ = 0.0;
    bool started_ = false;
};

enum class RunLimit { None, Steps, Minutes };

// The limit a run has reached: `optimizer_steps` and `trained_seconds` are the
// whole run's, the part before a resume included.
RunLimit ReachedRunLimit(const LoaderSettings& settings, long long optimizer_steps, double trained_seconds);

// The run's stop code: "stop_after_steps_1000", "stop_after_minutes_30".
std::string RunLimitCode(RunLimit limit, const LoaderSettings& settings);
// What such a code says ("it trained the 1000 optimizer steps of Stop after
// steps"), or "" for any other code.
std::string RunLimitWords(const std::string& code);

}  // namespace cyxwiz
