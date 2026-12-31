#include "ui_platform.h"

#include "../core/path_text.h"

#include <filesystem>
#include <functional>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <thread>
#include <utility>

extern char** environ;
#endif

namespace cyxwiz::ui {

namespace {

#ifndef _WIN32
#ifdef __APPLE__
constexpr const char* kOpen = "open";
#else
constexpr const char* kOpen = "xdg-open";
#endif

// Starts it and does not wait for it: the caller draws, and a browser can take its
// time. `failed` runs on another thread, when the program says that it did not do it.
bool Run(const char* program, const char* arg1, const char* arg2, std::function<void()> failed = {}) {
    char* const arguments[] = {const_cast<char*>(program), const_cast<char*>(arg1), const_cast<char*>(arg2), nullptr};
    pid_t pid = 0;
    if (posix_spawnp(&pid, program, nullptr, nullptr, arguments, environ) != 0) return false;
    std::thread([pid, failed = std::move(failed)] {
        int status = 0;  // asked for also without `failed`: else the ended program stays a zombie
        if (waitpid(pid, &status, 0) == pid && status != 0 && failed) failed();
    }).detach();
    return true;
}
#endif

}  // namespace

bool OpenUrl(const std::string& url) {
    if (url.empty()) return false;
#ifdef _WIN32
    const HINSTANCE result = ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<INT_PTR>(result) > 32;
#else
    return Run(kOpen, url.c_str(), nullptr);
#endif
}

void OpenFile(const std::string& path) {
    const auto show = [path] { ShowInFileManager(path); };
#ifdef _WIN32
    if (!OpenUrl(path)) show();
#else
    if (!Run(kOpen, path.c_str(), nullptr, show)) show();
#endif
}

bool ShowInFileManager(const std::string& path) {
    if (path.empty()) return false;
    std::error_code ec;
    const std::filesystem::path named = PathFromText(path);
    std::filesystem::path p = std::filesystem::absolute(named, ec);
    if (ec) p = named;
    const bool is_directory = std::filesystem::is_directory(p, ec);
#ifdef _WIN32
    // Wide: a name can have letters the system code page lacks.
    const std::wstring params = (is_directory ? L"\"" : L"/select,\"") + p.wstring() + L"\"";
    const HINSTANCE result = ShellExecuteW(nullptr, L"open", L"explorer.exe", params.c_str(), nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<INT_PTR>(result) > 32;
#elif defined(__APPLE__)
    return is_directory ? Run(kOpen, p.c_str(), nullptr) : Run(kOpen, "-R", p.c_str());
#else
    const std::filesystem::path folder = is_directory ? p : p.parent_path();
    return Run(kOpen, folder.c_str(), nullptr);
#endif
}

}  // namespace cyxwiz::ui
