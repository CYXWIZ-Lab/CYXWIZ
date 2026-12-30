// folder_use.h - a folder that several nodes on one computer can use, and that one
// of them may clean only while no other does.
#pragma once

#include <filesystem>
#include <functional>

namespace cyxwiz::servernode::core {

// Uses `folder` until its end, also when that is a crash: the system frees the lock.
class FolderUse {
public:
    // `clean` runs when nobody else uses the folder; who comes meanwhile waits for it.
    FolderUse(const std::filesystem::path& folder, const std::function<void()>& clean);
    ~FolderUse();
    FolderUse(const FolderUse&) = delete;
    FolderUse& operator=(const FolderUse&) = delete;

    bool Cleaned() const { return cleaned_; }

private:
#ifdef _WIN32
    void* file_ = nullptr;
#else
    int file_ = -1;
#endif
    bool cleaned_ = false;
};

}  // namespace cyxwiz::servernode::core
