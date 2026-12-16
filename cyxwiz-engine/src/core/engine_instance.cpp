#include "engine_instance.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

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
#ifdef _WIN32
    if (handle_) CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
#else
    if (fd_ >= 0) {
        flock(fd_, LOCK_UN);
        close(fd_);
    }
    fd_ = -1;
#endif
    number_ = 0;
}

int EngineInstanceLock::Acquire(const std::filesystem::path& folder, std::string& error) {
    Release();
    error.clear();
    for (int n = 1; n <= kMaxInstances; ++n) {
        const std::filesystem::path path = folder / EngineInstanceLockName(n);
#ifdef _WIN32
        // No sharing: a second open of the same file fails while this one is held
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            if (code == ERROR_SHARING_VIOLATION || code == ERROR_LOCK_VIOLATION) continue;  // another Engine
            error = "the instance lock " + path.string() + " could not be opened (error " + std::to_string(code) + ")";
            return 0;
        }
        handle_ = h;
#else
        const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) {
            error = "the instance lock " + path.string() + " could not be opened (error " + std::to_string(errno) + ")";
            return 0;
        }
        int rc = 0;
        while ((rc = flock(fd, LOCK_EX | LOCK_NB)) != 0 && errno == EINTR) {
        }
        if (rc != 0) {
            const int code = errno;
            close(fd);
            if (code == EWOULDBLOCK) continue;  // another Engine
            error = "the instance lock " + path.string() + " could not be locked (error " + std::to_string(code) + ")";
            return 0;
        }
        fd_ = fd;
#endif
        number_ = n;
        return n;
    }
    error = "more than " + std::to_string(kMaxInstances) + " Engines use " + folder.string();
    return 0;
}

void SetEngineInstanceNumber(int n) { g_instance_number = n; }

int EngineInstanceNumber() { return g_instance_number; }

}  // namespace cyxwiz::core
