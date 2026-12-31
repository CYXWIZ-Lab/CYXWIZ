#include "child_process.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

#include <algorithm>
#include <map>

namespace cyxwiz::core {

#ifdef _WIN32

namespace {

std::wstring Widen(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring wide(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), size);
    return wide;
}

// One argument as CommandLineToArgvW reads it back: quoted when it has a
// space, tab or quote, with the backslashes before a quote doubled.
std::wstring QuoteArgument(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\"") == std::wstring::npos) return arg;
    std::wstring quoted = L"\"";
    size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        if (c == L'"') quoted.append(backslashes * 2 + 1, L'\\');
        else quoted.append(backslashes, L'\\');
        backslashes = 0;
        quoted += c;
    }
    quoted.append(backslashes * 2, L'\\');
    quoted += L'"';
    return quoted;
}

}  // namespace

std::wstring WindowsCommandLine(const std::vector<std::wstring>& args) {
    std::wstring command;
    for (const auto& arg : args) command += (command.empty() ? L"" : L" ") + QuoteArgument(arg);
    return command;
}

int RunHidden(const std::vector<std::string>& args, std::string* output) {
    if (args.empty()) return -1;
    std::vector<std::wstring> wide;
    wide.reserve(args.size());
    for (const auto& arg : args) wide.push_back(Widen(arg));
    std::wstring command = WindowsCommandLine(wide);

    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE null_device = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                     &inherit, OPEN_EXISTING, 0, nullptr);
    HANDLE read_pipe = nullptr, write_pipe = nullptr;
    if (output && (!CreatePipe(&read_pipe, &write_pipe, &inherit, 0) ||
                   !SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0))) {
        if (read_pipe) CloseHandle(read_pipe);
        if (write_pipe) CloseHandle(write_pipe);
        if (null_device != INVALID_HANDLE_VALUE) CloseHandle(null_device);
        return -1;
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = null_device;
    startup.hStdOutput = output ? write_pipe : null_device;
    startup.hStdError = null_device;
    PROCESS_INFORMATION process{};
    const BOOL started = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr,
                                        nullptr, &startup, &process);
    if (write_pipe) CloseHandle(write_pipe);
    if (null_device != INVALID_HANDLE_VALUE) CloseHandle(null_device);
    if (!started) {
        if (read_pipe) CloseHandle(read_pipe);
        return -1;
    }

    if (output) {
        output->clear();
        char buffer[4096];
        DWORD read = 0;
        while (ReadFile(read_pipe, buffer, sizeof(buffer), &read, nullptr) && read > 0) output->append(buffer, read);
        CloseHandle(read_pipe);
    }
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return static_cast<int>(exit_code);
}

// ===== ChildProgram =====

namespace {

// Closes a handle unless it was taken.
struct OwnedHandle {
    HANDLE value = nullptr;
    OwnedHandle() = default;
    explicit OwnedHandle(HANDLE handle) : value(handle == INVALID_HANDLE_VALUE ? nullptr : handle) {}
    OwnedHandle(const OwnedHandle&) = delete;
    OwnedHandle& operator=(const OwnedHandle&) = delete;
    ~OwnedHandle() {
        if (value) CloseHandle(value);
    }
};

std::string WindowsError(DWORD code) {
    wchar_t* text = nullptr;
    const DWORD size = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
        reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::string message;
    if (size > 0) {
        const int bytes = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(size), nullptr, 0, nullptr, nullptr);
        message.resize(static_cast<size_t>(bytes));
        WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(size), message.data(), bytes, nullptr, nullptr);
    }
    if (text) LocalFree(text);
    while (!message.empty() && (message.back() == '\n' || message.back() == '\r' || message.back() == ' '))
        message.pop_back();
    return (message.empty() ? std::string("Windows error") : message) + " (" + std::to_string(code) + ")";
}

// Environment names compare without case, and the block is sorted that way.
struct NameLess {
    bool operator()(const std::wstring& a, const std::wstring& b) const {
        return CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()),
                                    TRUE) == CSTR_LESS_THAN;
    }
};

// This process's environment with the additions, as CreateProcessW takes it.
std::wstring EnvironmentBlock(const std::vector<std::pair<std::string, std::string>>& added) {
    std::map<std::wstring, std::wstring, NameLess> values;
    if (wchar_t* block = GetEnvironmentStringsW()) {
        for (const wchar_t* entry = block; *entry; entry += std::char_traits<wchar_t>::length(entry) + 1) {
            const std::wstring text = entry;
            const size_t equals = text.find(L'=', 1);  // a drive's folder is named "=C:"
            if (equals != std::wstring::npos) values[text.substr(0, equals)] = text.substr(equals + 1);
        }
        FreeEnvironmentStringsW(block);
    }
    for (const auto& [name, value] : added) values.insert_or_assign(Widen(name), Widen(value));
    std::wstring result;
    for (const auto& [name, value] : values) result += name + L'=' + value + L'\0';
    result += L'\0';
    return result;
}

struct WindowSearch {
    DWORD process_id = 0;
    std::vector<HWND> windows;
};

// The program's own top-level windows that show (no dialogs they own).
std::vector<HWND> MainWindows(DWORD process_id) {
    WindowSearch search{process_id, {}};
    EnumWindows(
        [](HWND window, LPARAM data) -> BOOL {
            auto& found = *reinterpret_cast<WindowSearch*>(data);
            DWORD owner = 0;
            GetWindowThreadProcessId(window, &owner);
            if (owner == found.process_id && IsWindowVisible(window) && !GetWindow(window, GW_OWNER))
                found.windows.push_back(window);
            return TRUE;
        },
        reinterpret_cast<LPARAM>(&search));
    return search.windows;
}

}  // namespace

struct ChildProgram::State {
    OwnedHandle process;
    OwnedHandle job;  // only of a program that ends with its parent
    DWORD process_id = 0;
};

std::unique_ptr<ChildProgram> ChildProgram::Start(const ChildProgramStart& start, std::string& error) {
    if (!start.program.is_absolute()) {
        error = "the program's path is not a full path";
        return nullptr;
    }
    std::vector<std::wstring> wide{start.program.wstring()};
    for (const auto& argument : start.arguments) wide.push_back(Widen(argument));
    std::wstring command = WindowsCommandLine(wide);
    std::wstring environment = EnvironmentBlock(start.environment);

    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    const std::wstring output_name = start.output_file.empty() ? L"NUL" : start.output_file.wstring();
    OwnedHandle output(CreateFileW(output_name.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                   start.output_file.empty() ? OPEN_EXISTING : CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                                   nullptr));
    if (!output.value) {
        error = "its output file cannot be written: " + WindowsError(GetLastError());
        return nullptr;
    }
    OwnedHandle input(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0,
                                  nullptr));
    if (!input.value) {
        error = WindowsError(GetLastError());
        return nullptr;
    }

    // Only these two handles are inherited, whatever else this process holds.
    HANDLE inherited[] = {input.value, output.value};
    SIZE_T list_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &list_size);
    std::vector<unsigned char> list_memory(list_size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(list_memory.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &list_size)) {
        error = WindowsError(GetLastError());
        return nullptr;
    }
    struct FreeList {
        LPPROC_THREAD_ATTRIBUTE_LIST list;
        ~FreeList() { DeleteProcThreadAttributeList(list); }
    } free_list{list};
    if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, sizeof(inherited), nullptr,
                                   nullptr)) {
        error = WindowsError(GetLastError());
        return nullptr;
    }

    auto state = std::make_unique<State>();
    if (start.ends_with_parent) {
        state->job.value = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!state->job.value || !SetInformationJobObject(state->job.value, JobObjectExtendedLimitInformation, &limits,
                                                          sizeof(limits))) {
            error = WindowsError(GetLastError());
            return nullptr;
        }
    }

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = input.value;
    startup.StartupInfo.hStdOutput = output.value;
    startup.StartupInfo.hStdError = output.value;
    startup.lpAttributeList = list;
    const std::wstring folder = start.working_directory.wstring();
    PROCESS_INFORMATION process{};
    // Suspended until it is in its job: nothing it starts escapes.
    const auto create = [&](DWORD flags) {
        return CreateProcessW(
            wide.front().c_str(), command.data(), nullptr, nullptr, TRUE,
            flags | CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            environment.data(), folder.empty() ? nullptr : folder.c_str(), &startup.StartupInfo, &process);
    };
    // One that stays open leaves the job this process may be in, where that is
    // allowed: the end of an SSH session ends all that is in the session's.
    if (!(!start.ends_with_parent && create(CREATE_BREAKAWAY_FROM_JOB)) && !create(0)) {
        error = WindowsError(GetLastError());
        return nullptr;
    }
    OwnedHandle thread(process.hThread);
    state->process.value = process.hProcess;
    state->process_id = process.dwProcessId;
    if ((state->job.value && !AssignProcessToJobObject(state->job.value, process.hProcess)) ||
        ResumeThread(thread.value) == static_cast<DWORD>(-1)) {
        error = WindowsError(GetLastError());
        TerminateProcess(process.hProcess, 1);
        return nullptr;
    }
    return std::unique_ptr<ChildProgram>(new ChildProgram(std::move(state)));
}

ChildProgram::ChildProgram(std::unique_ptr<State> state) : state_(std::move(state)) {}

// Closing the last handle of the job ends the program in it.
ChildProgram::~ChildProgram() = default;

bool ChildProgram::Running() { return WaitForSingleObject(state_->process.value, 0) == WAIT_TIMEOUT; }

int ChildProgram::ExitCode() {
    DWORD code = 0;
    if (Running() || !GetExitCodeProcess(state_->process.value, &code)) return -1;
    return static_cast<int>(code);
}

bool ChildProgram::Show() {
    if (!Running()) return false;
    const auto windows = MainWindows(state_->process_id);
    if (windows.empty()) return false;
    HWND window = windows.front();  // the one used last
    if (IsIconic(window)) ShowWindowAsync(window, SW_RESTORE);
    return SetForegroundWindow(window) != FALSE;
}

bool ChildProgram::AskToClose() {
    if (!Running()) return false;
    bool asked = false;
    for (HWND window : MainWindows(state_->process_id)) asked |= PostMessageW(window, WM_CLOSE, 0, 0) != FALSE;
    return asked;
}

void ChildProgram::End() {
    constexpr UINT kEnded = static_cast<UINT>(-1);  // ExitCode: it did not end by itself
    if (state_->job.value) TerminateJobObject(state_->job.value, kEnded);
    else TerminateProcess(state_->process.value, kEnded);
    WaitForSingleObject(state_->process.value, 5000);
}

#else

int RunHidden(const std::vector<std::string>& args, std::string* output) {
    if (args.empty()) return -1;
    int pipe_fds[2] = {-1, -1};
    if (output && pipe(pipe_fds) != 0) return -1;

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (output) {
        posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
        posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);
    } else {
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    }
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int spawned = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (output) close(pipe_fds[1]);
    if (spawned != 0) {
        if (output) close(pipe_fds[0]);
        return -1;
    }

    if (output) {
        output->clear();
        char buffer[4096];
        for (ssize_t n; (n = read(pipe_fds[0], buffer, sizeof(buffer))) != 0;) {
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            output->append(buffer, static_cast<size_t>(n));
        }
        close(pipe_fds[0]);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// ===== ChildProgram =====

struct ChildProgram::State {
    pid_t pid = 0;
    bool ends_with_parent = true;
    bool ended = false;
    int exit_code = -1;
};

std::unique_ptr<ChildProgram> ChildProgram::Start(const ChildProgramStart& start, std::string& error) {
    if (!start.program.is_absolute()) {
        error = "the program's path is not a full path";
        return nullptr;
    }
    std::map<std::string, std::string> values;
    for (char** entry = environ; entry && *entry; ++entry) {
        const std::string text = *entry;
        const size_t equals = text.find('=');
        if (equals != std::string::npos) values[text.substr(0, equals)] = text.substr(equals + 1);
    }
    for (const auto& [name, value] : start.environment) values.insert_or_assign(name, value);
    std::vector<std::string> environment;
    for (const auto& [name, value] : values) environment.push_back(name + "=" + value);
    std::vector<char*> envp;
    for (auto& entry : environment) envp.push_back(entry.data());
    envp.push_back(nullptr);
    std::vector<std::string> arguments{start.program.string()};
    arguments.insert(arguments.end(), start.arguments.begin(), start.arguments.end());
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);

    // The child tells why it could not become the program through a pipe
    // that closes by itself when it did.
    int report[2] = {-1, -1};
#ifdef __linux__
    // At once: a program another thread starts meanwhile must not hold the pipe open.
    const bool piped = pipe2(report, O_CLOEXEC) == 0;
#else
    const bool piped = pipe(report) == 0;
#endif
    if (!piped) {
        error = std::strerror(errno);
        return nullptr;
    }
#ifndef __linux__
    fcntl(report[0], F_SETFD, FD_CLOEXEC);
    fcntl(report[1], F_SETFD, FD_CLOEXEC);
#endif
    const std::string output = start.output_file.empty() ? "/dev/null" : start.output_file.string();
    const std::string folder = start.working_directory.string();
    const long open_limit = sysconf(_SC_OPEN_MAX);
    const int handles = static_cast<int>(open_limit < 0 ? 1024 : std::min(open_limit, 65536L));

    const pid_t pid = fork();
    if (pid == 0) {
        // Only calls that are safe between fork and exec. Its own group, so
        // ending it ends what it started, and Ctrl+C in our terminal does not.
        setpgid(0, 0);
        const int in = open("/dev/null", O_RDONLY);
        const int out = open(output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (in >= 0 && out >= 0 && dup2(in, STDIN_FILENO) >= 0 && dup2(out, STDOUT_FILENO) >= 0 &&
            dup2(out, STDERR_FILENO) >= 0 && (folder.empty() || chdir(folder.c_str()) == 0)) {
            for (int fd = STDERR_FILENO + 1; fd < handles; ++fd) {
                if (fd != report[1]) close(fd);
            }
            execve(argv[0], argv.data(), envp.data());
        }
        const int reason = errno;
        const ssize_t written = write(report[1], &reason, sizeof(reason));
        _exit(written == static_cast<ssize_t>(sizeof(reason)) ? 127 : 126);
    }
    const int fork_error = errno;
    close(report[1]);
    if (pid < 0) {
        close(report[0]);
        error = std::strerror(fork_error);
        return nullptr;
    }
    int reason = 0;
    ssize_t got = 0;
    while ((got = read(report[0], &reason, sizeof(reason))) < 0 && errno == EINTR) {
    }
    close(report[0]);
    if (got > 0) {
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
        error = std::strerror(reason);
        return nullptr;
    }
    auto state = std::make_unique<State>();
    state->pid = pid;
    state->ends_with_parent = start.ends_with_parent;
    return std::unique_ptr<ChildProgram>(new ChildProgram(std::move(state)));
}

ChildProgram::ChildProgram(std::unique_ptr<State> state) : state_(std::move(state)) {}

ChildProgram::~ChildProgram() {
    if (state_->ends_with_parent && Running()) End();
}

bool ChildProgram::Running() {
    if (state_->ended) return false;
    int status = 0;
    const pid_t done = waitpid(state_->pid, &status, WNOHANG);
    if (done == 0 || (done < 0 && errno == EINTR)) return true;
    state_->ended = true;
    state_->exit_code = done > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return false;
}

int ChildProgram::ExitCode() { return Running() ? -1 : state_->exit_code; }

bool ChildProgram::Show() { return false; }

bool ChildProgram::AskToClose() { return Running() && kill(state_->pid, SIGTERM) == 0; }

void ChildProgram::End() {
    if (!Running()) return;
    kill(state_->ends_with_parent ? -state_->pid : state_->pid, SIGKILL);
    while (waitpid(state_->pid, nullptr, 0) < 0 && errno == EINTR) {
    }
    state_->ended = true;
}

#endif

}  // namespace cyxwiz::core
