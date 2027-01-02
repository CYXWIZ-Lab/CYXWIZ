#include "runtime_layout.h"
#include "runtime_operation_lock.h"
#include <optional>
#include <cstdlib>
#include "backend_pack_maintenance_request.h"
#include "backend_pack_platform.h"

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace {

std::filesystem::path ExecutableDirectory() {
    std::vector<wchar_t> buffer(32768);
    const DWORD length = ::GetModuleFileNameW(
        nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) {
        return {};
    }
    return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
}

std::wstring QuoteArgument(const std::wstring& argument) {
    if (!argument.empty() &&
        argument.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return argument;
    }
    std::wstring quoted = L"\"";
    std::size_t backslashes = 0;
    for (const wchar_t character : argument) {
        if (character == L'\\') {
            ++backslashes;
        } else if (character == L'\"') {
            quoted.append(backslashes * 2 + 1, L'\\');
            quoted.push_back(L'\"');
            backslashes = 0;
        } else {
            quoted.append(backslashes, L'\\');
            backslashes = 0;
            quoted.push_back(character);
        }
    }
    quoted.append(backslashes * 2, L'\\');
    quoted.push_back(L'\"');
    return quoted;
}

std::wstring RestrictedPath(
    const cyxwiz::runtime::ActiveRuntime& runtime) {
    std::wstring value;
    for (const auto& directory : runtime.dll_directories) {
        if (!value.empty()) {
            value.push_back(L';');
        }
        value += directory.native();
    }
    std::vector<wchar_t> system_directory(32768);
    const UINT length = ::GetSystemDirectoryW(
        system_directory.data(), static_cast<UINT>(system_directory.size()));
    if (length > 0 && length < system_directory.size()) {
        if (!value.empty()) {
            value.push_back(L';');
        }
        value.append(system_directory.data(), length);
    }
    return value;
}

bool IsValidHandle(HANDLE handle) {
    return handle != nullptr && handle != INVALID_HANDLE_VALUE;
}

class ChildStandardHandles {
public:
    ChildStandardHandles() = default;
    ChildStandardHandles(const ChildStandardHandles&) = delete;
    ChildStandardHandles& operator=(const ChildStandardHandles&) = delete;

    ~ChildStandardHandles() {
        for (const HANDLE handle : {input_, output_, error_}) {
            if (IsValidHandle(handle)) {
                ::CloseHandle(handle);
            }
        }
    }

    bool Configure(STARTUPINFOW& startup, std::string& error) {
        if (!DuplicateOrOpenNull(
                STD_INPUT_HANDLE, GENERIC_READ, input_, error) ||
            !DuplicateOrOpenNull(
                STD_OUTPUT_HANDLE, GENERIC_WRITE, output_, error) ||
            !DuplicateOrOpenNull(
                STD_ERROR_HANDLE, GENERIC_WRITE, error_, error)) {
            return false;
        }
        startup.dwFlags |= STARTF_USESTDHANDLES;
        startup.hStdInput = input_;
        startup.hStdOutput = output_;
        startup.hStdError = error_;
        return true;
    }

private:
    static bool DuplicateOrOpenNull(
        DWORD standard_handle,
        DWORD fallback_access,
        HANDLE& output,
        std::string& error) {
        const HANDLE source = ::GetStdHandle(standard_handle);
        if (IsValidHandle(source)) {
            if (::DuplicateHandle(
                    ::GetCurrentProcess(), source, ::GetCurrentProcess(),
                    &output, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
                return true;
            }
        } else {
            SECURITY_ATTRIBUTES security{
                sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
            output = ::CreateFileW(
                L"NUL", fallback_access, FILE_SHARE_READ | FILE_SHARE_WRITE,
                &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (IsValidHandle(output)) {
                return true;
            }
        }
        error = "cannot prepare inherited standard handles; Win32 error " +
            std::to_string(::GetLastError());
        return false;
    }

    HANDLE input_ = nullptr;
    HANDLE output_ = nullptr;
    HANDLE error_ = nullptr;
};

int Fail(const std::filesystem::path& runtime_root, const std::string& message) {
    cyxwiz::runtime::AppendBootstrapDiagnostic(runtime_root, "launch failed: " + message);
    std::cerr << "CyxWiz launch failed: " << message << '\n';
    std::cerr << "Diagnostic log: " << (runtime_root / "bootstrapper.log").string() << '\n';
    return 78;
}

struct ChildExitExplanation {
    const char* text = nullptr;
    // Windows ended the child while loading it, before any of its own code
    // ran: it printed nothing, so the launcher reports it.
    bool start_up_failure = false;
};

ChildExitExplanation ExplainChildExit(DWORD exit_code) {
    switch (exit_code) {
        case 0xC0000135UL:  // STATUS_DLL_NOT_FOUND
            return {"a DLL it needs is missing (Windows could not find it)", true};
        case 0xC0000139UL:  // STATUS_ENTRYPOINT_NOT_FOUND
            return {"a DLL it loaded is the wrong version (a function it needs is missing)", true};
        case 0xC000007BUL:  // STATUS_INVALID_IMAGE_FORMAT
            return {"a DLL it needs is damaged or built for another processor", true};
        case 0xC0000142UL:  // STATUS_DLL_INIT_FAILED
            return {"a DLL it needs failed to start", true};
        case 0xC0000005UL:  // STATUS_ACCESS_VIOLATION
            return {"it crashed (access violation)", false};
        case 0xC00000FDUL:  // STATUS_STACK_OVERFLOW
            return {"it crashed (stack overflow)", false};
        case 0xC0000409UL:  // STATUS_STACK_BUFFER_OVERRUN: a fail-fast stop
            return {"it stopped on a fatal error", false};
        default:
            return {};
    }
}

// A child that ends with an error code is logged with the code, how soon it
// ended and, for the codes Windows itself sets, what the code means. The
// plugin check's own results (1: a plugin failed, 2: usage) are already in
// its output and are not logged.
void ReportChildExit(
    const std::filesystem::path& runtime_root,
    bool plugin_check,
    DWORD exit_code,
    ULONGLONG elapsed_ms) {
    if (exit_code == 0 || (plugin_check && (exit_code == 1 || exit_code == 2))) return;
    constexpr ULONGLONG kRightAfterLaunchMs = 10000;
    const char* child = plugin_check ? "plugin check" : "engine";
    char code[16] = {};
    std::snprintf(code, sizeof(code), "0x%08lX", static_cast<unsigned long>(exit_code));
    const auto explanation = ExplainChildExit(exit_code);
    std::string line = std::string(child) + " exited with code " + code + " (" +
        std::to_string(exit_code) + ") " +
        (elapsed_ms < kRightAfterLaunchMs
             ? std::string("right after launch")
             : "after " + std::to_string(elapsed_ms / 1000) + " s");
    if (explanation.text != nullptr) line += ": " + std::string(explanation.text);
    if (explanation.start_up_failure)
        line += "; repair or reinstall CyxWiz with the CyxWiz Installer";
    cyxwiz::runtime::AppendBootstrapDiagnostic(runtime_root, line);
    if (explanation.start_up_failure) {
        std::cerr << (plugin_check ? "The plugin check could not start: "
                                   : "CyxWiz could not start: ")
                  << line << '\n';
        std::cerr << "Diagnostic log: " << (runtime_root / "bootstrapper.log").string() << '\n';
    }
}

std::wstring WidenIdentifier(const std::string& value) {
    return std::wstring(value.begin(), value.end());
}

bool SetRuntimeIdentityEnvironment(
    const cyxwiz::runtime::ActiveRuntime& runtime) {
    const std::wstring runtime_set = WidenIdentifier(runtime.runtime_set_id);
    const std::wstring generation = std::to_wstring(runtime.generation);
    const std::wstring base_pack = WidenIdentifier(runtime.base_pack_id);
    if (!::SetEnvironmentVariableW(
            L"CYXWIZ_RUNTIME_SET_ID", runtime_set.c_str()) ||
        !::SetEnvironmentVariableW(
            L"CYXWIZ_RUNTIME_GENERATION", generation.c_str()) ||
        !::SetEnvironmentVariableW(
            L"CYXWIZ_BASE_PACK_ID", base_pack.c_str())) {
        return false;
    }
    for (const wchar_t* name : {
             L"CYXWIZ_RUNTIME_PACK_CUDA",
             L"CYXWIZ_RUNTIME_PACK_OPENCL",
             L"CYXWIZ_RUNTIME_PACK_ONEAPI"}) {
        ::SetEnvironmentVariableW(name, nullptr);
    }
    for (const auto& pack : runtime.packs) {
        const wchar_t* name = pack.backend == "cuda"
            ? L"CYXWIZ_RUNTIME_PACK_CUDA"
            : pack.backend == "opencl"
                ? L"CYXWIZ_RUNTIME_PACK_OPENCL"
                : L"CYXWIZ_RUNTIME_PACK_ONEAPI";
        const std::wstring pack_id = WidenIdentifier(pack.pack_id);
        if (!::SetEnvironmentVariableW(name, pack_id.c_str())) return false;
    }
    return true;
}

bool RunBackendPackRepair(
    const std::filesystem::path& active_base_directory,
    const std::filesystem::path& runtime_root,
    const cyxwiz::runtime::BackendPackMaintenanceRequest& request,
    std::string& message) {
    const auto helper =
        active_base_directory /
        cyxwiz::runtime::CurrentBackendPackInstallerExecutableName();
    if (!std::filesystem::is_regular_file(helper)) {
        message = "Backend-pack repair helper is missing";
        return false;
    }
    std::wstring command = QuoteArgument(helper.native()) +
        L" --runtime-root " + QuoteArgument(runtime_root.native()) +
        L" --pack-id " + QuoteArgument(WidenIdentifier(request.pack_id)) +
        L" --repair";
    std::vector<wchar_t> mutable_command(command.begin(), command.end());
    mutable_command.push_back(L'\0');
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!::CreateProcessW(
            helper.c_str(), mutable_command.data(), nullptr, nullptr,
            FALSE, 0, nullptr, active_base_directory.c_str(),
            &startup, &process)) {
        message = "Cannot launch backend-pack repair helper; Win32 error " +
            std::to_string(::GetLastError());
        return false;
    }
    ::CloseHandle(process.hThread);
    const DWORD wait = ::WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    if (wait == WAIT_OBJECT_0) {
        ::GetExitCodeProcess(process.hProcess, &exit_code);
    }
    ::CloseHandle(process.hProcess);
    if (wait != WAIT_OBJECT_0) {
        message = "Waiting for backend-pack repair helper failed";
        return false;
    }
    message = exit_code == 0
        ? "Backend pack repaired, locally qualified, and reactivated"
        : "Backend-pack repair helper failed with exit code " +
              std::to_string(exit_code);
    return exit_code == 0;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    const auto entered = ::GetTickCount64();
    const auto executable_directory = ExecutableDirectory();
    if (executable_directory.empty()) {
        std::cerr << "CyxWiz launch failed: cannot resolve bootstrapper location\n";
        return 78;
    }

    std::filesystem::path runtime_root = executable_directory / "runtime";
    int first_forwarded_argument = 1;
    if (argc >= 3 && std::wstring_view(argv[1]) == L"--runtime-root") {
        runtime_root = argv[2];
        first_forwarded_argument = 3;
    }
    bool installer_mode = false;
    if (argc > first_forwarded_argument &&
        std::wstring_view(argv[first_forwarded_argument]) == L"--installer") {
        installer_mode = true;
        ++first_forwarded_argument;
    }
    // cyxwiz-cli, this launcher's console build (CYXWIZ_COMMAND_LINE_TOOL): a
    // terminal waits for it and gets its output and exit code, which a GUI
    // program cannot give. `plugin-check <folder>...` runs the base's plugin
    // check tool with the active runtime's DLL path, in the caller's folder
    // so relative plugin paths work (TOFIX125).
    bool plugin_check_mode = false;
#ifdef CYXWIZ_COMMAND_LINE_TOOL
    if (installer_mode || argc <= first_forwarded_argument ||
        std::wstring_view(argv[first_forwarded_argument]) != L"plugin-check") {
        std::cerr << "usage: cyxwiz-cli [--runtime-root <folder>] plugin-check [--scratch] [--open <file>]... <plugin folder>...\n";
        return 64;
    }
    plugin_check_mode = true;
    ++first_forwarded_argument;
#endif
    std::error_code caller_directory_error;
    const auto caller_directory = std::filesystem::current_path(caller_directory_error);

    cyxwiz::runtime::ActiveRuntime runtime;
    std::string error;
    std::optional<cyxwiz::runtime::RuntimeOperationLock> engine_ownership;
    if (installer_mode && ::_putenv_s("CYXWIZ_RUNTIME_USE_TOKEN", "") != 0)
        return Fail(runtime_root, "Cannot clear inherited Engine ownership metadata");
    if (!installer_mode) {
        engine_ownership.emplace();
        if (engine_ownership->AcquireEngineUse(runtime_root, error) !=
                cyxwiz::runtime::RuntimeOperationLockStatus::Acquired ||
            !engine_ownership->AllowEngineChildInheritance(error)) {
            return Fail(runtime_root, "Engine launch is blocked: " + error);
        }
    }
    const auto locked = ::GetTickCount64();
    if (!cyxwiz::runtime::ResolveActiveRuntime(runtime_root, runtime, error)) {
        return Fail(runtime_root, error);
    }
    const auto resolved = ::GetTickCount64();
    cyxwiz::runtime::ActiveRuntimeState launched_runtime;
    launched_runtime.runtime_set_id = runtime.runtime_set_id;
    launched_runtime.generation = runtime.generation;
    launched_runtime.base_pack_id = runtime.base_pack_id;
    for (const auto& pack : runtime.packs) {
        launched_runtime.packs.push_back({pack.backend, pack.pack_id});
    }
    if (!::SetDefaultDllDirectories(
            LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        return Fail(runtime.runtime_root,
                    "cannot restrict bootstrapper DLL search; Win32 error " +
                        std::to_string(::GetLastError()));
    }

    const auto restricted_path = RestrictedPath(runtime);
    if (!::SetEnvironmentVariableW(L"PATH", restricted_path.c_str()) ||
        !::SetEnvironmentVariableW(
            L"CYXWIZ_ACTIVE_RUNTIME_ROOT", runtime.runtime_root.c_str()) ||
        !SetRuntimeIdentityEnvironment(runtime)) {
        return Fail(runtime.runtime_root,
                    "cannot prepare child runtime environment; Win32 error " +
                        std::to_string(::GetLastError()));
    }
    for (const wchar_t* variable : {
             L"AF_PATH", L"AF_PLUGIN_PATH", L"CYXWIZ_ARRAYFIRE_DIR",
             L"AF_BUILD_PATH", L"AF_BUILD_LIB_CUSTOM_PATH",
             L"PYTHONHOME", L"PYTHONPATH"}) {
        if (!::SetEnvironmentVariableW(variable, nullptr) &&
            ::GetLastError() != ERROR_ENVVAR_NOT_FOUND) {
            return Fail(runtime.runtime_root,
                        "cannot remove inherited runtime override; Win32 error " +
                            std::to_string(::GetLastError()));
        }
    }

    const auto launched_executable = installer_mode
        ? runtime.base_directory /
              cyxwiz::runtime::CurrentInstallerManagerExecutableName()
        : plugin_check_mode
        ? runtime.base_directory / cyxwiz::runtime::CurrentPluginCheckExecutableName()
        : runtime.engine_executable;
    if (!std::filesystem::is_regular_file(launched_executable)) {
        return Fail(
            runtime.runtime_root,
            installer_mode    ? "active base does not contain the CyxWiz Installer"
            : plugin_check_mode ? "active base does not contain cyxwiz-plugin-check"
                              : "active base does not contain the CyxWiz Engine");
    }
    const std::filesystem::path working_directory =
        plugin_check_mode && !caller_directory_error ? caller_directory : runtime.base_directory;
    std::wstring command_line = QuoteArgument(launched_executable.native());
    if (installer_mode) {
        command_line += L" --runtime-root ";
        command_line += QuoteArgument(runtime.runtime_root.native());
        command_line += L" --product-removal-host";
    }
    for (int index = first_forwarded_argument; index < argc; ++index) {
        command_line.push_back(L' ');
        command_line += QuoteArgument(argv[index]);
    }
    std::vector<wchar_t> mutable_command(command_line.begin(), command_line.end());
    mutable_command.push_back(L'\0');

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    ChildStandardHandles standard_handles;
    if (!standard_handles.Configure(startup, error)) {
        return Fail(runtime.runtime_root, error);
    }
    PROCESS_INFORMATION process{};
    // Preserve the caller's standard streams so command-line verification and
    // diagnostics emitted by the Engine remain observable through this stable
    // launcher. Engine mode also inherits the shared product-ownership handle.
    const auto prepared = ::GetTickCount64();
    const BOOL created = ::CreateProcessW(
        launched_executable.c_str(), mutable_command.data(), nullptr, nullptr,
        TRUE, 0, nullptr, working_directory.c_str(), &startup, &process);
    if (!created) {
        return Fail(runtime.runtime_root,
                    "CreateProcessW failed for the active base; Win32 error " +
                        std::to_string(::GetLastError()));
    }
    ::CloseHandle(process.hThread);
    const ULONGLONG launched_at = ::GetTickCount64();
    cyxwiz::runtime::AppendBootstrapDiagnostic(
        runtime.runtime_root,
        std::string(installer_mode      ? "launched installer runtime_set="
                    : plugin_check_mode ? "launched plugin check runtime_set="
                                        : "launched runtime_set=") +
            runtime.runtime_set_id +
            " generation=" + std::to_string(runtime.generation) +
            " base=" + runtime.base_pack_id +
            " setup_ms=" + std::to_string(locked - entered) +
            " resolve_ms=" + std::to_string(resolved - locked) +
            " prepare_ms=" + std::to_string(prepared - resolved) +
            " create_process_ms=" + std::to_string(launched_at - prepared));

    // Do not pin this installed launcher while the external manager uninstalls.
    if (installer_mode) {
        ::CloseHandle(process.hProcess);
        return 0;
    }
    const DWORD wait_result = ::WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 78;
    if (wait_result == WAIT_OBJECT_0) {
        ::GetExitCodeProcess(process.hProcess, &exit_code);
        ReportChildExit(runtime.runtime_root, plugin_check_mode, exit_code,
                        ::GetTickCount64() - launched_at);
    } else {
        cyxwiz::runtime::AppendBootstrapDiagnostic(
            runtime.runtime_root,
            "wait for child failed with Win32 error " +
                std::to_string(::GetLastError()));
    }
    ::CloseHandle(process.hProcess);
    engine_ownership.reset();
    if (::_putenv_s("CYXWIZ_RUNTIME_USE_TOKEN", "") != 0)
        return Fail(runtime.runtime_root, "Cannot clear completed Engine ownership metadata");
    if (wait_result == WAIT_OBJECT_0 && !installer_mode && !plugin_check_mode) {
        const auto maintenance =
            cyxwiz::runtime::ApplyPendingBackendPackMaintenance(
                runtime.runtime_root, launched_runtime,
                [&](const auto& request, std::string& message) {
                    return RunBackendPackRepair(
                        runtime.base_directory, runtime.runtime_root,
                        request, message);
                });
        if (maintenance.status != cyxwiz::runtime::
                BackendPackMaintenanceApplyStatus::NoRequest) {
            cyxwiz::runtime::AppendBootstrapDiagnostic(
                runtime.runtime_root,
                std::string("backend maintenance ") +
                    cyxwiz::runtime::BackendPackMaintenanceApplyStatusName(
                        maintenance.status) +
                    ": " + maintenance.message);
        }
    }
    return static_cast<int>(exit_code);
}
