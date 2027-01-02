#pragma once

#include <string>

namespace cyxwiz {

// Data Studio reads the Results caption from every job. Only opening Results
// needs an initial directory scan. The visible Generations view also follows
// new previews written by training or by another process.
class PreviewRunRefresh {
public:
    enum class Demand { Caption, Results, Generations };

    // A change invalidates both the cached runs and the pending job.
    bool SetProject(const std::string& project) {
        if (project_ == project) return false;
        project_ = project;
        Activate();
        return true;
    }

    void Activate() { last_ = kActivated; }

    bool Start(Demand demand, double now) {
        if (project_.empty() || demand == Demand::Caption || last_ == kPending) return false;
        if (last_ != kActivated && (demand != Demand::Generations || now - last_ < 5.0)) return false;
        last_ = kPending;
        return true;
    }

    // Observe the end of a scan once, even when it failed. Keep an activation
    // requested in flight and do not prolong the cooldown on subsequent frames.
    void ObserveIdle(double now) {
        if (last_ == kPending) last_ = now;
    }

private:
    // ImGui time is nonnegative.
    static constexpr double kActivated = -1.0;
    static constexpr double kPending = -2.0;
    std::string project_;
    double last_ = kActivated;
};

}  // namespace cyxwiz
