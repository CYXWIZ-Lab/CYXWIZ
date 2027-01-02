#include "windows_dll_search.h"
#include "engine_runtime_ownership.h"
#include "runtime_layout.h"

#include <cwchar>
#include <iostream>
#include <string>
#include <vector>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace {

std::wstring EnvironmentValue(const wchar_t* name) {
    const DWORD required = ::GetEnvironmentVariableW(name, nullptr, 0);
    if (required == 0) {
        return {};
    }
    std::vector<wchar_t> value(required);
    const DWORD length = ::GetEnvironmentVariableW(name, value.data(), required);
    return std::wstring(value.data(), length);
}

}  // namespace

int main() {
    // Stands in for an Engine that Windows ends at once (a missing DLL).
    const auto forced_exit = EnvironmentValue(L"CYXWIZ_TEST_CHILD_EXIT_CODE");
    if (!forced_exit.empty()) {
        ::ExitProcess(static_cast<UINT>(std::wcstoul(forced_exit.c_str(), nullptr, 0)));
    }
    cyxwiz::runtime::RuntimeOperationLock engine_ownership;
    cyxwiz::runtime::ActiveRuntime checked;
    const bool has_engine_lock = !EnvironmentValue(L"CYXWIZ_RUNTIME_USE_TOKEN").empty();
    if (has_engine_lock) {
        std::vector<wchar_t> executable(32768);
        const auto length = ::GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
        std::string error;
        if (!length || length >= executable.size() ||
            !cyxwiz::runtime::AcquirePackagedEngineOwnership(std::wstring(executable.data(), length),
                EnvironmentValue(L"CYXWIZ_ACTIVE_RUNTIME_ROOT"), engine_ownership, error, &checked)) {
            std::cerr << "child ownership failed: " << error << '\n';
            return 6;
        }
    }
    if (EnvironmentValue(L"CYXWIZ_ACTIVE_RUNTIME_ROOT").empty()) {
        std::cerr << "child did not receive the active runtime root\n";
        return 1;
    }
    if (EnvironmentValue(L"CYXWIZ_RUNTIME_SET_ID") != L"set-v1" ||
        EnvironmentValue(L"CYXWIZ_RUNTIME_GENERATION") != L"1" ||
        EnvironmentValue(L"CYXWIZ_BASE_PACK_ID") != L"base-v1" ||
        EnvironmentValue(L"CYXWIZ_RUNTIME_PACK_OPENCL") != L"opencl-v1" ||
        !EnvironmentValue(L"CYXWIZ_RUNTIME_PACK_CUDA").empty() ||
        !EnvironmentValue(L"CYXWIZ_RUNTIME_PACK_ONEAPI").empty()) {
        std::cerr << "child did not receive the exact active runtime identity\n";
        return 5;
    }
    if (!EnvironmentValue(L"AF_PATH").empty() ||
        !EnvironmentValue(L"AF_PLUGIN_PATH").empty() ||
        !EnvironmentValue(L"AF_BUILD_PATH").empty() ||
        !EnvironmentValue(L"AF_BUILD_LIB_CUSTOM_PATH").empty() ||
        !EnvironmentValue(L"PYTHONPATH").empty()) {
        std::cerr << "child received an inherited developer runtime override\n";
        return 2;
    }
    if (EnvironmentValue(L"PATH").find(L"cyxwiz-untrusted-marker") != std::wstring::npos) {
        std::cerr << "child received the inherited developer PATH\n";
        return 3;
    }
    std::string error;
    if (has_engine_lock && (checked.runtime_set_id != "set-v1" || checked.generation != 1 ||
                   checked.base_pack_id != "base-v1" || checked.dll_directories.empty())) return 7;
    std::future<void> success_log;
    const bool configured = has_engine_lock
        ? cyxwiz::runtime::ConfigureActiveRuntimeDllSearch(checked, error, &success_log)
        : cyxwiz::runtime::ConfigureActiveRuntimeDllSearchFromEnvironment(error);
    if (!configured) {
        std::cerr << "child could not configure restricted DLL search: " << error << '\n';
        return 4;
    }
    std::cout << "runtime_child_output_forwarded\n";
    return 0;
}
