#pragma once

// One comparison, one private memory region. The Engine builds every graph and
// retains its own offsets. The disposable ORT process writes timings and values
// only. No model, sample, or result file is created in a project.
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cyxwiz::device_compare::ipc {
inline constexpr size_t kLimit = 256u << 20;
struct Batch {
    uint32_t version = 1;
    uint32_t jobs = 0;
};
struct Job {
    uint32_t model, rows, features, outputs;
    std::array<double, 3> times;
};
struct Output {
    int32_t node, pin;
    uint32_t cols;
};
inline std::string Name(int node, int pin) {
    return "node_" + std::to_string(node) + "_call_1_out_" + std::to_string(pin);
}

class Buffer {
    unsigned char* data_;
    size_t bytes_, pos_ = 0;

  public:
    explicit Buffer(unsigned char* data = nullptr, size_t bytes = kLimit) : data_(data), bytes_(bytes) {}
    size_t Size() const { return pos_; }
    template <class T> T* Take(size_t count = 1) {
        const auto at = (pos_ + alignof(T) - 1) & ~(alignof(T) - 1);
        if (!count || at > bytes_ || count > (bytes_ - at) / sizeof(T))
            throw std::runtime_error("Invalid ONNX comparison size or more than 256 MiB of working data.");
        pos_ = at + count * sizeof(T);
        return data_ ? reinterpret_cast<T*>(data_ + at) : nullptr;
    }
};

class Exchange {
    unsigned char* data_ = nullptr;
#ifdef _WIN32
    HANDLE handle_ = nullptr;
#else
    std::string owned_;
    size_t size_;
#endif
  public:
    Exchange(const std::string& key, size_t bytes, bool create) {
        if (bytes < sizeof(Batch) || bytes > kLimit || key.size() != 24 ||
            key.find_first_not_of("0123456789abcdef") != std::string::npos)
            return;
#ifdef _WIN32
        const auto name = "Local\\CyxWiz-" + key;
        if (create) {
            handle_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, DWORD(bytes),
                                         name.c_str());
            if (handle_ && GetLastError() == ERROR_ALREADY_EXISTS)
                return;
        } else
            handle_ = OpenFileMappingA(FILE_MAP_WRITE, FALSE, name.c_str());
        if (handle_)
            data_ = static_cast<unsigned char*>(MapViewOfFile(handle_, FILE_MAP_WRITE, 0, 0, bytes));
#else
        const auto name = "/cw-" + key;
        const int fd = shm_open(name.c_str(), O_RDWR | (create ? O_CREAT | O_EXCL : 0), 0600);
        if (fd < 0)
            return;
        size_ = bytes;
        struct stat st{};
        bool ok = fstat(fd, &st) == 0 && st.st_uid == geteuid();
        if (create) {
            owned_ = name;
            ok = ok && ftruncate(fd, off_t(bytes)) == 0;
#if defined(__linux__)
            if (ok)
                ok = posix_fallocate(fd, 0, off_t(bytes)) == 0;
#endif
        } else
            ok = ok && st.st_size == off_t(bytes);
        if (ok) {
            auto* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED)
                data_ = static_cast<unsigned char*>(p);
        }
        close(fd);
#endif
    }
    Exchange(const Exchange&) = delete;
    Exchange& operator=(const Exchange&) = delete;
    unsigned char* Data() const { return data_; }
    ~Exchange() {
#ifdef _WIN32
        if (data_)
            UnmapViewOfFile(data_);
        if (handle_)
            CloseHandle(handle_);
#else
        if (data_)
            munmap(data_, size_);
        if (!owned_.empty())
            shm_unlink(owned_.c_str());
#endif
    }
};
} // namespace cyxwiz::device_compare::ipc
