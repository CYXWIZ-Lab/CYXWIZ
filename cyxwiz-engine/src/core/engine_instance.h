#pragma once

// Which running Engine this is, among those sharing a log folder. The first
// holds engine_instance.lock beside its log and keeps engine_log.txt and the
// layout (imgui.ini); a second running at the same time holds
// engine_instance-2.lock, writes engine_log-2.txt (rotated the same way:
// engine_log-2.1.txt ... engine_log-2.4.txt) and reads the layout without
// writing it. The lock is an open file no other process may open (Windows)
// or an exclusive flock (POSIX): the system frees it when the Engine ends,
// also on a crash, so the next Engine started takes the lowest free number.
// Lock files are kept in place. GUI-free.

#include <filesystem>
#include <string>

namespace cyxwiz::core {

class EngineInstanceLock {
public:
    EngineInstanceLock() = default;
    ~EngineInstanceLock();
    EngineInstanceLock(const EngineInstanceLock&) = delete;
    EngineInstanceLock& operator=(const EngineInstanceLock&) = delete;

    // Takes the lowest free number in `folder` (1: the first Engine), up to
    // kMaxInstances. 0 with the reason when none can be taken (the folder
    // cannot hold a lock, or every number is busy).
    int Acquire(const std::filesystem::path& folder, std::string& error);
    int Number() const { return number_; }
    void Release();

    static constexpr int kMaxInstances = 64;

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    int number_ = 0;
};

// The lock file of instance n (n >= 1)
std::string EngineInstanceLockName(int n);
// Instance n's log: engine_log.txt for the first (and for 0, no lock), engine_log-<n>.txt after it
std::string EngineInstanceLogName(int n);
// Its k-th older log (k >= 1): engine_log.<k>.txt, engine_log-<n>.<k>.txt
std::string EngineInstanceOlderLogName(int n, int k);
// Only the first Engine (or one that could take no lock) writes the layout
inline bool EngineInstanceWritesLayout(int n) { return n <= 1; }

// This process's number, set once at start (1 until then)
void SetEngineInstanceNumber(int n);
int EngineInstanceNumber();

}  // namespace cyxwiz::core
