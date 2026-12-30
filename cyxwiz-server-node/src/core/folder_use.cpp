#include "core/folder_use.h"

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

namespace cyxwiz::servernode::core {

namespace {
constexpr const char* kLock = ".in-use";
}

#ifdef _WIN32

FolderUse::FolderUse(const std::filesystem::path& folder, const std::function<void()>& clean) {
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    const HANDLE file = CreateFileW((folder / kLock).c_str(), GENERIC_READ | GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;
    file_ = file;
    OVERLAPPED first{};
    const bool alone = LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &first) != 0;
    if (alone) {
        clean();
        cleaned_ = true;
    }
    OVERLAPPED shared{};
    LockFileEx(file, 0, 0, 1, 0, &shared);
    // Of two locks on one place the exclusive one goes first
    if (alone) UnlockFileEx(file, 0, 1, 0, &first);
}

FolderUse::~FolderUse() {
    if (file_) CloseHandle(static_cast<HANDLE>(file_));
}

#else

FolderUse::FolderUse(const std::filesystem::path& folder, const std::function<void()>& clean) {
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    file_ = open((folder / kLock).c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (file_ < 0) return;
    const auto lock = [this](int how) {
        int result = 0;
        while ((result = flock(file_, how)) != 0 && errno == EINTR) {
        }
        return result == 0;
    };
    if (lock(LOCK_EX | LOCK_NB)) {
        clean();
        cleaned_ = true;
    }
    lock(LOCK_SH);
}

FolderUse::~FolderUse() {
    if (file_ >= 0) close(file_);
}

#endif

}  // namespace cyxwiz::servernode::core
