#pragma once

#include <filesystem>

namespace cyxwiz {

// A verification executes a real training loop. Keep the worker's diagnostics
// out of the active run, including when it stops at the requested checkpoint.
// Only one verification at a time is admitted by TrainingManager.
class StudioReplayScope {
public:
    explicit StudioReplayScope(const std::filesystem::path& folder) : previous_(current_) {
        current_ = &folder;
    }
    ~StudioReplayScope() { current_ = previous_; }
    StudioReplayScope(const StudioReplayScope&) = delete;
    StudioReplayScope& operator=(const StudioReplayScope&) = delete;
    static const std::filesystem::path* Current() { return current_; }

private:
    inline static thread_local const std::filesystem::path* current_ = nullptr;
    const std::filesystem::path* previous_;
};

} // namespace cyxwiz
