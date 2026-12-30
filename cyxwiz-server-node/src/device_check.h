// device_check.h - The owner has this machine's devices checked while the node
// runs. Two programs of their own do it, --verify-devices and then --benchmark,
// so that a driver that breaks down does not take the node with it.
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
    // class's thread: `results_are_new` after a check that left results, with jobs
    // still kept out; `ended` after each check, when jobs may come again.
    DeviceCheck(std::filesystem::path program, std::filesystem::path logs, std::function<void()> results_are_new,
                std::function<void()> ended = {});
    ~DeviceCheck();  // stops a check that runs

    // The arguments of the two programs; tests put in others.
    void SetSteps(std::vector<std::vector<std::string>> steps) { steps_ = std::move(steps); }

    // `may_start` is asked with the jobs already kept out, and says why not;
    // empty: it may. Returns why it does not run; empty: it does.
    std::string Start(const std::function<std::string()>& may_start);
    void Stop();  // the results stay as they were, unless they are new already

    struct Progress {
        bool running = false;
        std::string now;      // "Intel(R) Iris(R) Xe Graphics (OpenCL): 7 of 23 checks"
        std::string problem;  // of the last check, when it left no results
    };
    Progress Now() const;

private:
    void Run();
    std::string RunStep(const std::vector<std::string>& arguments);  // what went wrong
    std::string LastLine() const;

    std::filesystem::path program_;
    std::filesystem::path logs_, log_;  // `log_`: of the step that runs
    std::function<void()> results_are_new_, ended_;
    std::vector<std::vector<std::string>> steps_{{"--verify-devices"}, {"--benchmark"}};
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    Progress progress_;
    std::thread thread_;
};

}  // namespace cyxwiz::servernode
