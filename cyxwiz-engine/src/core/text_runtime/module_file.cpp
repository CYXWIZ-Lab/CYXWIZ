#include "core/text_runtime/module_file.h"

#include "core/path_text.h"
#include "core/text_runtime/text_plan.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>
#include <system_error>

#if defined(_WIN32)
#include "core/windows_error_text.h"
#else
#include <dlfcn.h>
#endif

namespace cyxwiz {
namespace {

#if defined(_WIN32)
constexpr const char* kLibraryEnding = ".dll";
#elif defined(__APPLE__)
constexpr const char* kLibraryEnding = ".dylib";
#else
constexpr const char* kLibraryEnding = ".so";
#endif

// Null, with the system's words in `error`, when it does not load. The
// libraries it needs are looked for beside it, beside the program and in the
// system's folder, never in the working folder. No system dialog is shown.
void* OpenLibrary(const std::filesystem::path& file, std::string& error) {
#if defined(_WIN32)
    DWORD previous_mode = 0;
    const bool quiet = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &previous_mode) != 0;
    HMODULE handle = LoadLibraryExW(file.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!handle) {  // before anything resets the last error
        const DWORD code = GetLastError();
        error = WindowsErrorText(code);
        if (const size_t insert = error.find("%1"); insert != std::string::npos) error.replace(insert, 2, "the file");  // some messages carry it
        error += (error.empty() ? "" : " ") + ("(Windows error " + std::to_string(code) + ")");
    }
    if (quiet) SetThreadErrorMode(previous_mode, nullptr);
    return handle;
#else
    void* handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* words = dlerror();
        error = words ? words : "unknown error";
    }
    return handle;
#endif
}

// The module's and its library's messages. Called from C: nothing is thrown.
void Log(int level, const char* text, void*) noexcept {
    if (!text) return;
    try {
        std::string line = text;
        line.erase(line.find_last_not_of("\r\n") + 1);
        if (line.empty()) return;
        if (level >= 3) {
            spdlog::error("Text runtime module: {}", line);
            spdlog::default_logger()->flush();  // the library inside may end the program after this line
        } else if (level == 2) {
            spdlog::warn("Text runtime module: {}", line);
        } else {
            spdlog::debug("Text runtime module: {}", line);
        }
    } catch (...) {
    }
}

}  // namespace

template <typename Function>
void TextModuleFile::Take(Function& function, const char* symbol) {
#if defined(_WIN32)
    void* const found = reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), symbol));
#else
    void* const found = dlsym(handle_, symbol);
#endif
    if (!found) throw std::runtime_error(std::string("it has no function ") + symbol);
    function = reinterpret_cast<Function>(found);
}

void TextModuleFile::Close() {
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle_));
#else
    dlclose(handle_);
#endif
}

TextModuleFile::TextModuleFile(const std::filesystem::path& path) : name_(PathText(path.filename())) {
    std::string error;
    handle_ = OpenLibrary(path, error);
    if (!handle_) throw std::runtime_error("it cannot be loaded: " + error);
    try {
        decltype(&cyxwiz_text_runtime_abi) abi = nullptr;
        Take(abi, "cyxwiz_text_runtime_abi");
        if (const uint32_t number = abi(); number != CYXWIZ_TEXT_RUNTIME_ABI)
            throw std::runtime_error("it is of another version: its interface number is " + std::to_string(number) + ", and this program's is " +
                                     std::to_string(CYXWIZ_TEXT_RUNTIME_ABI));
        decltype(&cyxwiz_text_runtime_info_get) info_get = nullptr;
        Take(info_get, "cyxwiz_text_runtime_info_get");
        info_.struct_bytes = sizeof info_;
        if (info_get(&info_) != CYXWIZ_TEXT_RUNTIME_OK) throw std::runtime_error("it does not say what it is");
        if (!info_.usable) return;
        if (info_.plan_version != static_cast<uint32_t>(TextPlan::kVersion))
            throw std::runtime_error("it is of another version: it reads plans of version " + std::to_string(info_.plan_version) +
                                     ", and this program writes version " + std::to_string(TextPlan::kVersion));
        decltype(&cyxwiz_text_runtime_set_log) set_log = nullptr;
        Take(set_log, "cyxwiz_text_runtime_set_log");
        Take(device_get, "cyxwiz_text_runtime_device_get");
        Take(sizes_get, "cyxwiz_text_runtime_sizes_get");
        Take(create, "cyxwiz_text_runtime_create");
        Take(weight, "cyxwiz_text_runtime_weight");
        Take(ready, "cyxwiz_text_runtime_ready");
        Take(next, "cyxwiz_text_runtime_next");
        Take(clear, "cyxwiz_text_runtime_clear");
        Take(facts_get, "cyxwiz_text_runtime_facts_get");
        Take(destroy, "cyxwiz_text_runtime_destroy");
        set_log(Log, nullptr);
    } catch (...) {
        Close();
        throw;
    }
}

TextModuleFile::~TextModuleFile() { Close(); }

TextModuleFiles FindTextModuleFiles(const std::filesystem::path& folder) {
    static const std::filesystem::path kStart = "cyxwiz-text-runtime-cpu-", kEnding = kLibraryEnding;
    std::vector<std::filesystem::path> paths;
    std::error_code error;
    for (std::filesystem::directory_iterator at(folder, error), end; !error && at != end; at.increment(error)) {
        const std::filesystem::path name = at->path().filename();
        if (name.native().compare(0, kStart.native().size(), kStart.native()) == 0 && name.extension() == kEnding)
            paths.push_back(std::filesystem::absolute(at->path(), error));
    }
    std::sort(paths.begin(), paths.end());
    TextModuleFiles files;
    for (const auto& path : paths) {
        try {
            auto file = std::make_shared<const TextModuleFile>(path);
            if (file->Info().usable) files.usable.push_back(std::move(file));
            else files.others.push_back({file->Name(), file->Info().why_not, true});
        } catch (const std::exception& reason) {
            files.others.push_back({PathText(path.filename()), reason.what()});
        }
    }
    std::stable_sort(files.usable.begin(), files.usable.end(), [](const auto& a, const auto& b) { return a->Info().rank > b->Info().rank; });
    return files;
}

}  // namespace cyxwiz
