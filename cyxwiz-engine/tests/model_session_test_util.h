#pragma once

// For the tests of a window that runs a trained model on a worker
// (model_window_session.h): waits for a job, and follows the stages it tells.

#include "../src/core/model_window_session.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cyxwiz::test {

// Waits for the session's job to be over. False when it is not in time.
template <class Session>
bool JobOver(const Session& session, std::chrono::seconds most = std::chrono::seconds(300)) {
    const auto start = std::chrono::steady_clock::now();
    while (session.Now().job != ModelWindowSession::Job::None) {
        if (std::chrono::steady_clock::now() - start > most) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// The stages a session told, one entry for each change; holds the worker at one
// of them until it is let go.
class Stages {
public:
    ModelProgress Watch() {
        return [this](const std::string& stage, int, int steps) {
            std::unique_lock<std::mutex> lock(mutex_);
            if (told_.empty() || told_.back() != stage) told_.push_back(stage);
            steps_ = steps;
            if (held_.empty() || stage.find(held_) == std::string::npos) return;
            held_.clear();
            reached_ = true;
            changed_.notify_all();
            changed_.wait(lock, [this] { return open_; });
        };
    }
    std::vector<std::string> Take() {
        std::lock_guard<std::mutex> lock(mutex_);
        return std::exchange(told_, {});
    }
    // Of how many steps the last stage was.
    int Steps() {
        std::lock_guard<std::mutex> lock(mutex_);
        return steps_;
    }
    void Arm(const std::string& stage) {
        std::lock_guard<std::mutex> lock(mutex_);
        held_ = stage;
        reached_ = open_ = false;
    }
    bool Reached() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(60), [this] { return reached_; });
    }
    void Open() {
        std::lock_guard<std::mutex> lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::string> told_;
    int steps_ = 0;
    std::string held_;
    bool reached_ = false, open_ = false;
};

}  // namespace cyxwiz::test
