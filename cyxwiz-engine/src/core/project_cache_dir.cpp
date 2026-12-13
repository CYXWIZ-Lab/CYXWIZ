#include "project_cache_dir.h"

#include <mutex>

namespace cyxwiz {

namespace {
std::mutex root_mutex;
std::string project_root;
}  // namespace

void SetProjectCacheRoot(const std::string& root) {
    const std::lock_guard<std::mutex> lock(root_mutex);
    project_root = root;
}

std::filesystem::path ProjectCacheDir(const std::string& kind) {
    const std::lock_guard<std::mutex> lock(root_mutex);
    if (!project_root.empty()) return std::filesystem::path(project_root) / "cache" / kind;
    return std::filesystem::temp_directory_path() / "cyxwiz" / kind;
}

}  // namespace cyxwiz
