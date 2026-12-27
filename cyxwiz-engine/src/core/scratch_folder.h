#pragma once

// A run's own folder for files nobody keeps, gone when the run is.

#include "process_id.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace cyxwiz {

// A folder removed, with all it holds, when this goes (none while empty).
struct RemoveAfter {
    std::filesystem::path path;
    ~RemoveAfter() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove_all(path, ec);
    }
};

// A new folder for one run's fold files ("<prefix><process id>_<n>" under
// the temp folder's cyxwiz_cross_validation), for a RemoveAfter. The process
// id keeps two Engines that cross-validate at once out of each other's
// folders (the count alone starts at 1 in each), as the trials' folders do.
inline std::filesystem::path NewFoldsScratch(const std::string& prefix) {
    static std::atomic<std::uint64_t> next{0};
    return std::filesystem::temp_directory_path() / "cyxwiz_cross_validation" /
           (prefix + std::to_string(ThisProcessId()) + "_" + std::to_string(++next));
}

}  // namespace cyxwiz
