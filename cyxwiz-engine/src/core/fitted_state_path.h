#pragma once

#include <filesystem>
#include <string>

namespace cyxwiz {

// Keep ordinary paths in graph parameters and cache keys. Only the filesystem
// calls need Windows extended syntax, including for longer temporary siblings.
inline std::filesystem::path FittedStateIoPath(std::filesystem::path path) {
#ifdef _WIN32
    if (path.empty()) return path;
    std::error_code error;
    auto full = path.is_absolute() ? path : std::filesystem::absolute(path, error);
    // Directory creation can hit the legacy limit before file creation does.
    if (error || full.native().size() < 248) return path;
    full.make_preferred();
    if (full.native().rfind(LR"(\\?\)", 0) == 0 ||
        full.native().rfind(LR"(\\.\)", 0) == 0) return full;
    full = full.lexically_normal();
    const auto& name = full.native();
    if (name.rfind(LR"(\\)", 0) == 0) return LR"(\\?\UNC\)" + name.substr(2);
    if (full.is_absolute()) return LR"(\\?\)" + name;
#endif
    return path;
}

}  // namespace cyxwiz
