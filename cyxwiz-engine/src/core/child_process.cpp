#include "child_process.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
#pragma comment(lib, "advapi32.lib")
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#ifdef __linux__
#include "child_closed_in.h"
#include <sys/prctl.h>
#endif
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

#include <algorithm>
#include <atomic>
#include <map>

namespace cyxwiz::core {

namespace {

// What is left of a time that ends at `until`, in milliseconds.
int Left(std::chrono::steady_clock::time_point until) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
    return static_cast<int>(std::clamp<long long>(left, 0, 1'000'000'000));
}

}  // namespace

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

std::string Narrow(std::wstring_view text) {
    if (text.empty()) return {};
    const int length = static_cast<int>(text.size());
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), length, nullptr, 0, nullptr, nullptr);
    std::string narrow(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), length, narrow.data(), size, nullptr, nullptr);
    return narrow;
}

std::string WindowsError(DWORD code) {
    wchar_t* text = nullptr;
    const DWORD size = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
        reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::string message = Narrow({text, size});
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

// What the program gets of this process's environment, with the additions, as CreateProcessW takes it.
std::wstring EnvironmentBlock(const ChildProgramStart& start) {
    std::map<std::wstring, std::wstring, NameLess> values;
    if (wchar_t* block = GetEnvironmentStringsW()) {
        for (const wchar_t* entry = block; *entry; entry += std::char_traits<wchar_t>::length(entry) + 1) {
            const std::wstring text = entry;
            const size_t equals = text.find(L'=', 1);  // a drive's folder is named "=C:"
            if (equals == std::wstring::npos) continue;
            const std::wstring name = text.substr(0, equals);
            if (!start.passes_on || start.passes_on(Narrow(name))) values[name] = text.substr(equals + 1);
        }
        FreeEnvironmentStringsW(block);
    }
    for (const auto& [name, value] : start.environment) values.insert_or_assign(Widen(name), Widen(value));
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

// A pipe to the program, or from it. Our end can wait for a limited time; the program's is
// an ordinary one, and the only one that ever gets in: nobody else can open the pipe.
bool MakePipe(bool to_program, OwnedHandle& ours, OwnedHandle& programs) {
    static std::atomic<unsigned> made{0};
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    const std::wstring name = L"\\\\.\\pipe\\cyxwiz-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                              std::to_wstring(++made) + L"-" + std::to_wstring(now.QuadPart);
    constexpr DWORD kBuffer = 64 * 1024;
    const HANDLE pipe = CreateNamedPipeW(
        name.c_str(),
        (to_program ? PIPE_ACCESS_OUTBOUND : PIPE_ACCESS_INBOUND) | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, kBuffer, kBuffer, 0, nullptr);
    if (pipe == INVALID_HANDLE_VALUE) return false;
    ours.value = pipe;
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    const HANDLE other = CreateFileW(name.c_str(), to_program ? GENERIC_READ : GENERIC_WRITE, 0, &inherit, OPEN_EXISTING,
                                     0, nullptr);
    if (other == INVALID_HANDLE_VALUE) return false;
    programs.value = other;
    return true;
}

// The end of a read or write over our end of a pipe that may still go on. False: the
// program closed its end. `moved` is 0 when nothing went over in `limit`.
bool Finish(HANDLE pipe, OVERLAPPED& operation, BOOL done, int limit, DWORD& moved) {
    moved = 0;
    if (!done) {
        if (GetLastError() != ERROR_IO_PENDING) return false;
        if (WaitForSingleObject(operation.hEvent, static_cast<DWORD>(limit)) != WAIT_OBJECT_0) CancelIoEx(pipe, &operation);
    }
    // Also after the cancel: it may have come just before
    return GetOverlappedResult(pipe, &operation, &moved, TRUE) || GetLastError() == ERROR_OPERATION_ABORTED;
}

// The container of a program as CreateProcessW takes it
struct Container {
    explicit Container(const ClosedIn& closed_in) {
        known = ConvertStringSidToSidW(Widen(closed_in.container).c_str(), &capabilities.AppContainerSid) &&
                ConvertStringSidToSidW(Widen(closed_in.capability).c_str(), &capability.Sid);
        capability.Attributes = SE_GROUP_ENABLED;
        capabilities.Capabilities = &capability;
        capabilities.CapabilityCount = 1;
    }
    Container(const Container&) = delete;
    Container& operator=(const Container&) = delete;
    ~Container() {
        LocalFree(capabilities.AppContainerSid);
        LocalFree(capability.Sid);
    }
    bool known = false;
    SID_AND_ATTRIBUTES capability{};
    SECURITY_CAPABILITIES capabilities{};
};

// What the job of a program allows it. False: see GetLastError.
bool LimitJob(HANDLE job, const std::optional<ClosedIn>& closed_in) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (closed_in) {
        limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY;
        limits.BasicLimitInformation.ActiveProcessLimit = 1;
        limits.JobMemoryLimit = static_cast<SIZE_T>(closed_in->memory);
        // A container alone still reads the clipboard, and the titles of all windows
        JOBOBJECT_BASIC_UI_RESTRICTIONS windows{
            JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
            JOB_OBJECT_UILIMIT_WRITECLIPBOARD | JOB_OBJECT_UILIMIT_GLOBALATOMS | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS |
            JOB_OBJECT_UILIMIT_DISPLAYSETTINGS | JOB_OBJECT_UILIMIT_EXITWINDOWS};
        if (!SetInformationJobObject(job, JobObjectBasicUIRestrictions, &windows, sizeof(windows))) return false;
    }
    return SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) != FALSE;
}

}  // namespace

struct ChildProgram::State {
    OwnedHandle process;
    OwnedHandle job;  // only of a program that ends with its parent
    OwnedHandle to, from, moved;  // only with pipes: ours, and the event of their transfers
    DWORD process_id = 0;
};

std::unique_ptr<ChildProgram> ChildProgram::Start(const ChildProgramStart& start, std::string& error) {
    if (!start.program.is_absolute()) {
        error = "the program's path is not a full path";
        return nullptr;
    }
    if (start.closed_in && !start.ends_with_parent) {
        error = "a program that is closed in ends with its parent";
        return nullptr;
    }
    std::vector<std::wstring> wide{start.program.wstring()};
    for (const auto& argument : start.arguments) wide.push_back(Widen(argument));
    std::wstring command = WindowsCommandLine(wide);
    std::wstring environment = EnvironmentBlock(start);

    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    const std::wstring output_name = start.output_file.empty() ? L"NUL" : start.output_file.wstring();
    OwnedHandle output(CreateFileW(output_name.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                   start.output_file.empty() ? OPEN_EXISTING : CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                                   nullptr));
    if (!output.value) {
        error = "its output file cannot be written: " + WindowsError(GetLastError());
        return nullptr;
    }
    auto state = std::make_unique<State>();
    OwnedHandle input, answers;
    if (start.pipes) {
        state->moved.value = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!state->moved.value || !MakePipe(true, state->to, input) || !MakePipe(false, state->from, answers)) {
            error = WindowsError(GetLastError());
            return nullptr;
        }
    } else {
        const HANDLE nothing = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                           OPEN_EXISTING, 0, nullptr);
        if (nothing == INVALID_HANDLE_VALUE) {
            error = WindowsError(GetLastError());
            return nullptr;
        }
        input.value = nothing;
    }

    // Only these handles are inherited, whatever else this process holds.
    HANDLE inherited[] = {input.value, output.value, answers.value};
    const SIZE_T inherited_size = sizeof(HANDLE) * (start.pipes ? 3 : 2);
    const DWORD attributes = start.closed_in ? 3 : 1;
    SIZE_T list_size = 0;
    InitializeProcThreadAttributeList(nullptr, attributes, 0, &list_size);
    std::vector<unsigned char> list_memory(list_size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(list_memory.data());
    if (!InitializeProcThreadAttributeList(list, attributes, 0, &list_size)) {
        error = WindowsError(GetLastError());
        return nullptr;
    }
    struct FreeList {
        LPPROC_THREAD_ATTRIBUTE_LIST list;
        ~FreeList() { DeleteProcThreadAttributeList(list); }
    } free_list{list};
    if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, inherited_size, nullptr,
                                   nullptr)) {
        error = WindowsError(GetLastError());
        return nullptr;
    }
    std::optional<Container> container;
    DWORD starts_programs = PROCESS_CREATION_CHILD_PROCESS_RESTRICTED;
    if (start.closed_in) {
        container.emplace(*start.closed_in);
        if (!container->known ||
            !UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &container->capabilities,
                                       sizeof(container->capabilities), nullptr, nullptr) ||
            !UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_CHILD_PROCESS_POLICY, &starts_programs,
                                       sizeof(starts_programs), nullptr, nullptr)) {
            error = WindowsError(GetLastError());
            return nullptr;
        }
    }

    if (start.ends_with_parent) {
        state->job.value = CreateJobObjectW(nullptr, nullptr);
        if (!state->job.value || !LimitJob(state->job.value, start.closed_in)) {
            error = WindowsError(GetLastError());
            return nullptr;
        }
    }

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = input.value;
    startup.StartupInfo.hStdOutput = start.pipes ? answers.value : output.value;
    startup.StartupInfo.hStdError = output.value;
    startup.lpAttributeList = list;
    const std::wstring folder = start.working_directory.wstring();
    PROCESS_INFORMATION process{};
    // A program in a container gets no console of its own, not even one without a window
    const DWORD console = start.closed_in ? DETACHED_PROCESS : CREATE_NO_WINDOW;
    // Suspended until it is in its job: nothing it starts escapes.
    const auto create = [&](DWORD flags) {
        return CreateProcessW(
            wide.front().c_str(), command.data(), nullptr, nullptr, TRUE,
            flags | console | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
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

int ChildProgram::Signal() { return 0; }

std::uint32_t ChildProgram::Id() const { return state_->process_id; }

bool ChildProgram::Write(const void* data, std::size_t size, std::chrono::milliseconds limit) {
    if (!state_->to.value) return false;
    const auto until = std::chrono::steady_clock::now() + limit;
    const char* next = static_cast<const char*>(data);
    while (size > 0) {
        const DWORD part = static_cast<DWORD>(std::min<std::size_t>(size, 64 * 1024));
        OVERLAPPED operation{};
        operation.hEvent = state_->moved.value;
        DWORD moved = 0;
        const BOOL done = WriteFile(state_->to.value, next, part, nullptr, &operation);
        if (!Finish(state_->to.value, operation, done, Left(until), moved) || moved == 0) return false;
        next += moved;
        size -= moved;
    }
    return true;
}

std::ptrdiff_t ChildProgram::Read(void* data, std::size_t size, std::chrono::milliseconds limit) {
    if (!state_->from.value) return -1;
    OVERLAPPED operation{};
    operation.hEvent = state_->moved.value;
    DWORD moved = 0;
    const DWORD most = static_cast<DWORD>(std::min<std::size_t>(size, 64 * 1024));
    const BOOL done = ReadFile(state_->from.value, data, most, nullptr, &operation);
    const int wait = Left(std::chrono::steady_clock::now() + limit);
    return Finish(state_->from.value, operation, done, wait, moved) ? static_cast<std::ptrdiff_t>(moved) : -1;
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
    int talk = -1;  // only with pipes: both ways
    bool ends_with_parent = true;
    bool ended = false;
    bool let_go = false;  // the system has forgotten it, and may give its number to another program
    int exit_code = -1;
    int signal = 0;
    ~State() {
        if (talk >= 0) close(talk);
    }
    void LetGo() {
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
        ended = let_go = true;
    }
};

std::unique_ptr<ChildProgram> ChildProgram::Start(const ChildProgramStart& start, std::string& error) {
    if (!start.program.is_absolute()) {
        error = "the program's path is not a full path";
        return nullptr;
    }
#ifdef __linux__
    std::optional<ClosingIn> closing_in;
    if (start.closed_in) {
        std::string why;
        if (!start.ends_with_parent) why = "a program that is closed in ends with its parent";
        else closing_in.emplace(*start.closed_in, why);
        if (!why.empty()) {
            error = why;
            return nullptr;
        }
    }
#else
    if (start.closed_in) {
        error = "a program cannot be closed in on this system";
        return nullptr;
    }
#endif
    std::map<std::string, std::string> values;
    for (char** entry = environ; entry && *entry; ++entry) {
        const std::string text = *entry;
        const size_t equals = text.find('=');
        if (equals == std::string::npos) continue;
        const std::string name = text.substr(0, equals);
        if (!start.passes_on || start.passes_on(name)) values[name] = text.substr(equals + 1);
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
    // Sockets, not pipes: a write to a program that has ended fails, where one to a pipe
    // would end this process.
    int talk[2] = {-1, -1};
    if (start.pipes) {
#ifdef __linux__
        const bool made = socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, talk) == 0;
#else
        const bool made = socketpair(AF_UNIX, SOCK_STREAM, 0, talk) == 0;
#endif
        if (!made) {
            error = std::strerror(errno);
            close(report[0]);
            close(report[1]);
            return nullptr;
        }
#ifndef __linux__
        fcntl(talk[0], F_SETFD, FD_CLOEXEC);
        fcntl(talk[1], F_SETFD, FD_CLOEXEC);
#endif
#ifdef SO_NOSIGPIPE
        const int on = 1;
        setsockopt(talk[0], SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    }
    const std::string output = start.output_file.empty() ? "/dev/null" : start.output_file.string();
    const std::string folder = start.working_directory.string();
    const long open_limit = sysconf(_SC_OPEN_MAX);
    const int handles = static_cast<int>(open_limit < 0 ? 1024 : std::min(open_limit, 65536L));

#ifdef __linux__
    const pid_t parent = getpid();
#endif
    const pid_t pid = fork();
    if (pid == 0) {
        // Only calls that are safe between fork and exec. Its own group, so
        // ending it ends what it started, and Ctrl+C in our terminal does not.
        setpgid(0, 0);
#ifdef __linux__
        if (start.pipes && start.ends_with_parent) {
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (getppid() != parent) _exit(126);  // it ended before that
        }
#endif
        const int in = start.pipes ? talk[1] : open("/dev/null", O_RDONLY);
        const int out = open(output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (in >= 0 && out >= 0 && dup2(in, STDIN_FILENO) >= 0 && dup2(start.pipes ? talk[1] : out, STDOUT_FILENO) >= 0 &&
            dup2(out, STDERR_FILENO) >= 0 && (folder.empty() || chdir(folder.c_str()) == 0)
#ifdef __linux__
            && (!closing_in || closing_in->TakeOn())
#endif
        ) {
#ifdef __linux__
            // close_range, which older systems do not have: each of them closes when it becomes the program
            if (syscall(436, STDERR_FILENO + 1, ~0U, 4 /*CLOSE_RANGE_CLOEXEC*/) != 0)
#endif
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
    auto state = std::make_unique<State>();
    state->talk = talk[0];
    if (start.pipes) close(talk[1]);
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
    state->pid = pid;
    state->ends_with_parent = start.ends_with_parent;
    return std::unique_ptr<ChildProgram>(new ChildProgram(std::move(state)));
}

ChildProgram::ChildProgram(std::unique_ptr<State> state) : state_(std::move(state)) {}

ChildProgram::~ChildProgram() {
    if (state_->ends_with_parent) End();
}

bool ChildProgram::Running() {
    if (state_->ended) return false;
    siginfo_t how{};
    const int asked = waitid(P_PID, static_cast<id_t>(state_->pid), &how, WEXITED | WNOHANG | WNOWAIT);
    if (asked == 0 ? how.si_pid == 0 : errno == EINTR) return true;
    state_->ended = true;
    const bool known = asked == 0;
    state_->exit_code = known && how.si_code == CLD_EXITED ? how.si_status : -1;
    state_->signal = known && (how.si_code == CLD_KILLED || how.si_code == CLD_DUMPED) ? how.si_status : 0;
    // What a helper started may still run, and ends with it: its number stays ours until then
    if (!state_->ends_with_parent) state_->LetGo();
    return false;
}

int ChildProgram::ExitCode() { return Running() ? -1 : state_->exit_code; }

int ChildProgram::Signal() { return Running() ? 0 : state_->signal; }

std::uint32_t ChildProgram::Id() const { return static_cast<std::uint32_t>(state_->pid); }

namespace {

// Whether the socket can take or give something now, waiting at most `limit`.
bool Ready(int socket, short event, int limit) {
    pollfd asked{socket, event, 0};
    return poll(&asked, 1, limit) > 0;
}

}  // namespace

bool ChildProgram::Write(const void* data, std::size_t size, std::chrono::milliseconds limit) {
    if (state_->talk < 0) return false;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_DONTWAIT | MSG_NOSIGNAL;
#else
    constexpr int kFlags = MSG_DONTWAIT;
#endif
    const auto until = std::chrono::steady_clock::now() + limit;
    const char* next = static_cast<const char*>(data);
    while (size > 0) {
        const ssize_t sent = send(state_->talk, next, size, kFlags);
        if (sent > 0) {
            next += sent;
            size -= static_cast<std::size_t>(sent);
        } else if (sent < 0 && errno == EINTR) {
            continue;
        } else if (sent < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            return false;
        } else if (!Ready(state_->talk, POLLOUT, Left(until)) && Left(until) == 0) {
            return false;
        }
    }
    return true;
}

std::ptrdiff_t ChildProgram::Read(void* data, std::size_t size, std::chrono::milliseconds limit) {
    if (state_->talk < 0) return -1;
    if (!Ready(state_->talk, POLLIN, Left(std::chrono::steady_clock::now() + limit))) return 0;
    const ssize_t got = recv(state_->talk, data, size, MSG_DONTWAIT);
    if (got < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? 0 : -1;
    return got == 0 ? -1 : got;
}

bool ChildProgram::Show() { return false; }

bool ChildProgram::AskToClose() { return Running() && kill(state_->pid, SIGTERM) == 0; }

void ChildProgram::End() {
    if (state_->let_go) return;
    kill(state_->ends_with_parent ? -state_->pid : state_->pid, SIGKILL);
    state_->LetGo();
}

#endif

}  // namespace cyxwiz::core
