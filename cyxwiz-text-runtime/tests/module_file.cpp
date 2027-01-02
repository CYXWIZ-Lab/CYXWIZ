#include "module_file.h"

#include <cstdio>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
// After it
#include <psapi.h>
#else
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace {

#if defined(_WIN32)
constexpr const char* kSuffix = ".dll";

void* Open(const std::string& path, std::string& why) {
    HMODULE module = LoadLibraryA(path.c_str());
    if (module == nullptr) why = "Windows error " + std::to_string(GetLastError());
    return module;
}

void* Find(void* handle, const char* name) { return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name)); }

void Close(void* handle) { FreeLibrary(static_cast<HMODULE>(handle)); }
#else
#if defined(__APPLE__)
constexpr const char* kSuffix = ".dylib";
#else
constexpr const char* kSuffix = ".so";
#endif

void* Open(const std::string& path, std::string& why) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) why = dlerror();
    return handle;
}

void* Find(void* handle, const char* name) { return dlsym(handle, name); }

void Close(void* handle) { dlclose(handle); }
#endif

template <typename Function>
bool Take(void* handle, const char* name, Function& function, std::string& why) {
    function = reinterpret_cast<Function>(Find(handle, name));
    if (function == nullptr) why = std::string("it does not have ") + name;
    return function != nullptr;
}

}  // namespace

std::string ProgramFolder() {
    char path[4096] = {};
#if defined(_WIN32)
    GetModuleFileNameA(nullptr, path, sizeof(path) - 1);
#elif defined(__APPLE__)
    uint32_t bytes = sizeof(path);
    if (_NSGetExecutablePath(path, &bytes) != 0) return "./";
#else
    if (readlink("/proc/self/exe", path, sizeof(path) - 1) <= 0) return "./";
#endif
    const std::string whole = path;
    const size_t separator = whole.find_last_of("/\\");
    return separator == std::string::npos ? "./" : whole.substr(0, separator + 1);
}

size_t LoadedFiles() {
#if defined(_WIN32)
    HMODULE first = nullptr;
    DWORD bytes = 0;
    return K32EnumProcessModules(GetCurrentProcess(), &first, sizeof(first), &bytes) ? bytes / sizeof(first) : 0;
#else
    return 0;
#endif
}

int RunItself(const std::string& arguments, std::string& said) {
    const std::string command = "\"" + ProgramFolder() + "cyxwiz-text-runtime-tests\" " + arguments + " 2>&1";
#if defined(_WIN32)
    // The command interpreter takes off the outer quotes
    FILE* const pipe = _popen(("\"" + command + "\"").c_str(), "r");
#else
    FILE* const pipe = popen(command.c_str(), "r");
#endif
    if (pipe == nullptr) return -1;
    char line[1024];
    while (std::fgets(line, sizeof(line), pipe) != nullptr) said += line;
#if defined(_WIN32)
    return _pclose(pipe);
#else
    const int ended = pclose(pipe);
    return WIFEXITED(ended) ? WEXITSTATUS(ended) : -1;
#endif
}

ModuleFile::~ModuleFile() {
    if (handle != nullptr) Close(handle);
}

std::unique_ptr<ModuleFile> ModuleFile::Load(const std::string& level, std::string& why) {
    return LoadPath(ProgramFolder() + "cyxwiz-text-runtime-" + (level == "vulkan" ? "" : "cpu-") + level + kSuffix, why);
}

std::unique_ptr<ModuleFile> ModuleFile::LoadPath(const std::string& path, std::string& why) {
    auto file = std::make_unique<ModuleFile>();
    file->path = path;
    file->handle = Open(file->path, why);
    if (file->handle == nullptr) return nullptr;
    void* const from = file->handle;
    const bool all = Take(from, "cyxwiz_text_runtime_abi", file->abi, why) && Take(from, "cyxwiz_text_runtime_info_get", file->info_get, why) &&
                     Take(from, "cyxwiz_text_runtime_device_count", file->device_count, why) &&
                     Take(from, "cyxwiz_text_runtime_device_get", file->device_get, why) &&
                     Take(from, "cyxwiz_text_runtime_set_log", file->set_log, why) &&
                     Take(from, "cyxwiz_text_runtime_sizes_get", file->sizes_get, why) &&
                     Take(from, "cyxwiz_text_runtime_create", file->create, why) && Take(from, "cyxwiz_text_runtime_weight", file->weight, why) &&
                     Take(from, "cyxwiz_text_runtime_ready", file->ready, why) && Take(from, "cyxwiz_text_runtime_next", file->next, why) &&
                     Take(from, "cyxwiz_text_runtime_held", file->held, why) && Take(from, "cyxwiz_text_runtime_clear", file->clear, why) &&
                     Take(from, "cyxwiz_text_runtime_facts_get", file->facts_get, why) &&
                     Take(from, "cyxwiz_text_runtime_destroy", file->destroy, why);
    return all ? std::move(file) : nullptr;
}
