#include "exclusive_file.h"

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

namespace cyxwiz::core {

ExclusiveFile::~ExclusiveFile() { Release(); }

bool ExclusiveFile::Held() const {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

void ExclusiveFile::Release() {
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
}

namespace {

#ifdef _WIN32
// No sharing: a second open of the same file fails while this one is held
ExclusiveFile::Taken Open(const std::filesystem::path& path, bool make, HANDLE& handle, int& code) {
    handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, make ? OPEN_ALWAYS : OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle != INVALID_HANDLE_VALUE) return ExclusiveFile::Taken::Held;
    code = static_cast<int>(GetLastError());
    return code == ERROR_SHARING_VIOLATION || code == ERROR_LOCK_VIOLATION ? ExclusiveFile::Taken::Busy
                                                                           : ExclusiveFile::Taken::Failed;
}
#else
ExclusiveFile::Taken Open(const std::filesystem::path& path, bool make, int& fd, int& code) {
    fd = open(path.c_str(), make ? (O_RDWR | O_CREAT | O_CLOEXEC) : (O_RDWR | O_CLOEXEC), 0644);
    if (fd < 0) {
        code = errno;
        return ExclusiveFile::Taken::Failed;
    }
    int rc = 0;
    while ((rc = flock(fd, LOCK_EX | LOCK_NB)) != 0 && errno == EINTR) {
    }
    if (rc == 0) return ExclusiveFile::Taken::Held;
    code = errno;
    close(fd);
    fd = -1;
    return code == EWOULDBLOCK ? ExclusiveFile::Taken::Busy : ExclusiveFile::Taken::Failed;
}
#endif

}  // namespace

ExclusiveFile::Taken ExclusiveFile::Take(const std::filesystem::path& path, int& code) {
    Release();
    code = 0;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    const Taken taken = Open(path, true, handle, code);
    if (taken == Taken::Held) handle_ = handle;
#else
    int fd = -1;
    const Taken taken = Open(path, true, fd, code);
    if (taken == Taken::Held) fd_ = fd;
#endif
    return taken;
}

bool ExclusiveFile::HeldNow(const std::filesystem::path& path) {
    int code = 0;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    const Taken taken = Open(path, false, handle, code);
    if (taken == Taken::Held) CloseHandle(handle);
#else
    int fd = -1;
    const Taken taken = Open(path, false, fd, code);
    if (taken == Taken::Held) {
        flock(fd, LOCK_UN);
        close(fd);
    }
#endif
    return taken == Taken::Busy;
}

}  // namespace cyxwiz::core
