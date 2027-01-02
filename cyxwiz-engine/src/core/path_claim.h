#pragma once

// One user at a time for a file or folder in this process: two downloads into
// one place would mix their bytes. The place is free again when the claim that
// took it ends.

#include "path_text.h"
#include "portable_name.h"

#include <filesystem>
#include <mutex>
#include <set>
#include <string>

namespace cyxwiz {

class PathClaim {
public:
    // Names that differ only in case are one file on Windows, so they are one here
    explicit PathClaim(const std::filesystem::path& path) : key_(AsciiLower(PathText(path))) {
        const std::lock_guard<std::mutex> lock(Mutex());
        taken_ = Keys().insert(key_).second;
    }
    ~PathClaim() {
        if (!taken_) return;
        const std::lock_guard<std::mutex> lock(Mutex());
        Keys().erase(key_);
    }
    PathClaim(const PathClaim&) = delete;
    PathClaim& operator=(const PathClaim&) = delete;
    // False: somebody else has it
    bool Taken() const { return taken_; }

private:
    static std::mutex& Mutex() {
        static std::mutex mutex;
        return mutex;
    }
    static std::set<std::string>& Keys() {
        static std::set<std::string> keys;
        return keys;
    }

    const std::string key_;
    bool taken_ = false;
};

}  // namespace cyxwiz
