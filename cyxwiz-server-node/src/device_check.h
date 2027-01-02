// device_check.h - The owner has this machine's devices checked while the node
// runs. Two programs of their own do it, --verify-devices and then --benchmark,
// so that a driver that breaks down does not take the node with it. What follows from
// that, such as trying jobs closed in, is its caller's; the node can want it alone.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::servernode {

class DeviceCheck {
public:
    // `program`: the daemon's own file. `logs`: the folder for what the two
    // programs print, device-check.log and device-speed.log. Called on this
    // class's thread: `then` after a check that left results, with jobs still kept
    // out (`measured` false: it was wanted alone); `ended` after each, when jobs may
    // come again.
    DeviceCheck(std::filesystem::path program, std::filesystem::path logs, std::function<void(bool measured)> then,
                std::function<void()> ended = {});
    ~DeviceCheck();  // stops a check that runs

    // The arguments of the two programs; tests put in others.
    void SetSteps(std::vector<std::vector<std::string>> steps) { steps_ = std::move(steps); }

    // `may_start` is asked with the jobs already kept out, and says why not;
    // empty: it may. Returns why it does not run; empty: it does. `measure` false: only `then`.
    std::string Start(const std::function<std::string()>& may_start, bool measure = true);
    void Stop();  // the results stay as they were, unless they are new already
    // For `then`: what it does now, and whether it is to end
    void Say(std::string now);
    bool Stopping() const { return stop_; }

    struct Progress {
        bool running = false;
        std::string now;      // "Intel(R) Iris(R) Xe Graphics (OpenCL): 7 of 23 checks"
        std::string problem;  // of the last check, when it left no results
        bool alone = false;   // only what follows from a check runs, without one
    };
    Progress Now() const;

private:
    void Run(bool measure);
    std::string RunStep(const std::vector<std::string>& arguments);  // what went wrong
    std::string LastLine() const;

    std::filesystem::path program_;
    std::filesystem::path logs_, log_;  // `log_`: of the step that runs
    std::function<void(bool)> then_;
    std::function<void()> ended_;
    std::vector<std::vector<std::string>> steps_{{"--verify-devices"}, {"--benchmark"}};
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    Progress progress_;
    std::thread thread_;
};

}  // namespace cyxwiz::servernode
