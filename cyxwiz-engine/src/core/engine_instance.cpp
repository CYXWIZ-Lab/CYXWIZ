#include "engine_instance.h"

#include <atomic>

namespace cyxwiz::core {

namespace {
std::atomic<int> g_instance_number{1};
}  // namespace

std::string EngineInstanceLockName(int n) {
    return n <= 1 ? std::string("engine_instance.lock") : "engine_instance-" + std::to_string(n) + ".lock";
}

std::string EngineInstanceLogName(int n) {
    return n <= 1 ? std::string("engine_log.txt") : "engine_log-" + std::to_string(n) + ".txt";
}

std::string EngineInstanceOlderLogName(int n, int k) {
    const std::string stem = n <= 1 ? std::string("engine_log") : "engine_log-" + std::to_string(n);
    return stem + "." + std::to_string(k) + ".txt";
}

EngineInstanceLock::~EngineInstanceLock() { Release(); }

void EngineInstanceLock::Release() {
    file_.Release();
    number_ = 0;
}

int EngineInstanceLock::Acquire(const std::filesystem::path& folder, std::string& error) {
    Release();
    error.clear();
    for (int n = 1; n <= kMaxInstances; ++n) {
        const std::filesystem::path path = folder / EngineInstanceLockName(n);
        int code = 0;
        const ExclusiveFile::Taken taken = file_.Take(path, code);
        if (taken == ExclusiveFile::Taken::Busy) continue;  // another Engine
        if (taken == ExclusiveFile::Taken::Failed) {
            error = "the instance lock " + path.string() + " could not be taken (error " + std::to_string(code) + ")";
            return 0;
        }
        number_ = n;
        return n;
    }
    error = "more than " + std::to_string(kMaxInstances) + " Engines use " + folder.string();
    return 0;
}

void SetEngineInstanceNumber(int n) { g_instance_number = n; }

int EngineInstanceNumber() { return g_instance_number; }

}  // namespace cyxwiz::core
