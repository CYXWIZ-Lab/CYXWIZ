#pragma once

#include <arrayfire.h>

#if defined(_WIN32) && AF_API_VERSION >= 38
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <vector>
#endif

namespace cyxwiz::detail {

// Call only on the active CUDA backend. On Windows the default kernel
// directory is under TEMP, which may be different on every launch. Keep
// ArrayFire's own keying and user overrides. Never use a project directory.
inline void ConfigureCudaKernelCache() {
#if defined(_WIN32) && AF_API_VERSION >= 38
    static std::once_flag once;
    std::call_once(once, [] {
        try {
            if (std::getenv("AF_JIT_KERNEL_CACHE_DIRECTORY")) return;
            const auto* local = _wgetenv(L"LOCALAPPDATA");
            if (!local || !std::filesystem::path(local).is_absolute()) return;

            size_t length = 0;
            if (af_get_kernel_cache_directory(&length, nullptr) != AF_SUCCESS || length == 0) return;
            std::vector<char> current(length + 1, 0);
            if (af_get_kernel_cache_directory(&length, current.data()) != AF_SUCCESS) return;
            const auto temp = std::filesystem::temp_directory_path() / "ArrayFire";
            if (std::filesystem::weakly_canonical(current.data()) != std::filesystem::weakly_canonical(temp)) return;

            const auto path = std::filesystem::path(local) / "CyxWiz" / "Cache" / "ArrayFire";
            std::filesystem::create_directories(path);
            af_set_kernel_cache_directory(path.string().c_str(), 0);
        } catch (const std::exception&) {
            // An unavailable user cache must not prevent device validation.
        }
    });
#endif
}

}  // namespace cyxwiz::detail
