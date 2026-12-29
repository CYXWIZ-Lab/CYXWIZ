#pragma once

#include <arrayfire.h>

#if defined(_WIN32) && AF_API_VERSION >= 38
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <vector>
#endif

namespace cyxwiz::detail {

// Call after activating the backend, before the first validation kernel.
// Windows TEMP can change between launches. Each ArrayFire backend owns
// its cache setting, so switching from CUDA to OpenCL must configure both.
inline void ConfigureKernelCache(af::Backend backend) {
#if defined(_WIN32) && AF_API_VERSION >= 38
    if (backend != AF_BACKEND_CUDA && backend != AF_BACKEND_OPENCL) return;
    static std::once_flag cuda_once, opencl_once;
    std::call_once(backend == AF_BACKEND_CUDA ? cuda_once : opencl_once, [backend] {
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

            // Keep existing CUDA entries and ArrayFire's device-specific keys.
            auto path = std::filesystem::path(local) / "CyxWiz" / "Cache" / "ArrayFire";
            if (backend == AF_BACKEND_OPENCL) path /= "OpenCL";
            std::filesystem::create_directories(path);
            af_set_kernel_cache_directory(path.string().c_str(), 0);
        } catch (const std::exception&) {
            // An unavailable user cache must not prevent device validation.
        }
    });
#else
    (void)backend;
#endif
}

}  // namespace cyxwiz::detail
