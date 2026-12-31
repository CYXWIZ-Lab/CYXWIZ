#pragma once

#include <atomic>
#include <utility>

namespace cyxwiz {

// Preparation, the manager and its executor overlap during handoff. Count
// those stages together. RL, replay and one-step probes each need the process
// debug hooks and the device to themselves, even before their first batch.
// A claim may move to a worker and must never wait on the GUI thread.
class TrainingActivity {
public:
    enum class Kind { Supervised = 1, RL = -1, Probe = -2, Replay = -3 };

    explicit TrainingActivity(Kind kind = Kind::Supervised) {
        const int delta = static_cast<int>(kind);
        int current = state_.load();
        while (current == 0 || (current > 0 && delta > 0)) {
            if (state_.compare_exchange_weak(current, current + delta)) {
                held_ = delta;
                break;
            }
        }
    }
    TrainingActivity(const TrainingActivity&) = delete;
    TrainingActivity& operator=(const TrainingActivity&) = delete;
    TrainingActivity(TrainingActivity&& other) noexcept : held_(std::exchange(other.held_, 0)) {}
    ~TrainingActivity() {
        if (held_) state_.fetch_sub(held_);
    }
    explicit operator bool() const { return held_ != 0; }
    static bool RLActive() { return state_.load() == static_cast<int>(Kind::RL); }
    static bool Busy() { return state_.load() != 0; }

private:
    inline static std::atomic<int> state_{0};
    int held_ = 0;
};

}  // namespace cyxwiz
