#pragma once

#include <chrono>
#include <filesystem>
#include <string>
#include <system_error>

namespace cyxwiz {

// A caller-supplied work directory can already contain data. Only a child
// created exclusively for this invocation belongs to the benchmark or probe.
class TrainingScratchDirectory {
public:
    explicit TrainingScratchDirectory(std::filesystem::path parent = {}) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (parent.empty()) parent = fs::temp_directory_path(ec);
        if (ec || parent.empty()) return;
        parent = fs::absolute(parent, ec);
        if (ec) return;
        if (fs::create_directories(parent, ec)) created_parent_ = parent;
        if (ec) return;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 16; ++attempt) {
            auto candidate = parent / ("cyxwiz-step-" + std::to_string(stamp) + "-" + std::to_string(attempt));
            if (fs::create_directory(candidate, ec)) {
                path_.swap(candidate);
                return;
            }
            if (ec && ec != std::errc::file_exists) return;
        }
    }
    ~TrainingScratchDirectory() {
        std::error_code ec;
        if (!path_.empty()) std::filesystem::remove_all(path_, ec);
        if (!created_parent_.empty()) std::filesystem::remove(created_parent_, ec);  // only if empty
    }
    TrainingScratchDirectory(const TrainingScratchDirectory&) = delete;
    TrainingScratchDirectory& operator=(const TrainingScratchDirectory&) = delete;

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
    std::filesystem::path created_parent_;
};

}  // namespace cyxwiz
