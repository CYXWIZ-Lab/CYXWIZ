#pragma once

// Programs the Engine starts: a short helper it waits for (RunHidden: python
// -c ..., python -m venv ...) and one that runs beside it (ChildProgram). No
// shell and, on Windows, no console window: a GUI app that went through
// system() or _popen() flashed a cmd.exe window for each call.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz::core {

// args[0] is the program: a path, or a name looked up on PATH ("py",
// "python"). The other entries are passed as they are, one argument each.
// stdout goes to `output` when it is given and is discarded otherwise;
// stderr is always discarded (a warning there would spoil parsed output).
// Returns the program's exit code, or -1 when it could not start.
int RunHidden(const std::vector<std::string>& args, std::string* output = nullptr);

// What closes a program in. It starts no program, and gets to no network, no window of others and
// no other program of its user.
// On Windows an AppContainer: it gets to the files and folders that were opened to the container or
// to the capability, and to those that Windows opens to every container.
// On Linux Landlock and a filter of system calls: it gets to what is named here, and to nothing else.
struct ClosedIn {
    std::string container;     // the SID of a container that is registered, as text
    std::string capability;    // the SID of a capability that the program has, as text
    // The bytes that it may take; 0: no limit (Linux only). Linux counts what it may write, the whole stack of
    // each thread too; memory that it made read only since counts no more there.
    std::uint64_t memory = 0;
    std::vector<std::filesystem::path> reads{};    // folders with all in them, and files; the program is one of them
    std::vector<std::filesystem::path> writes{};   // folders that it may read, write and change, with all in them
    std::vector<std::filesystem::path> devices{};  // files that it may read and write, and never make or delete
};

struct ChildProgramStart {
    std::filesystem::path program;           // a full path: PATH is not searched
    std::vector<std::string> arguments;      // UTF-8, one argument each, without the program
    // Added to this process's environment; a name already there is replaced.
    std::vector<std::pair<std::string, std::string>> environment;
    // Which of this process's variables it gets too, by name. Empty: all of them.
    std::function<bool(std::string_view name)> passes_on;
    std::filesystem::path working_directory; // must exist; empty: this process's
    std::filesystem::path output_file;       // stdout and stderr, replaced; empty: discarded
    // True: Write reaches its stdin and Read its stdout; output_file takes its stderr only.
    // One that ends with its parent then does so on Linux too when this process is killed:
    // there it ends with the thread that starts it, so that one has to stay.
    bool pipes = false;
    // True: a helper that ends with this process (on Windows also when it
    // crashes). False: an application of its own that stays open.
    bool ends_with_parent = true;
    // Only for one that ends with its parent. Where it cannot be closed in it does not start.
    std::optional<ClosedIn> closed_in;
};

// A program started without waiting for it. It inherits its output file and
// no other handle of this process, so it can never keep one of our locks.
// One thread at a time.
class ChildProgram {
public:
    // Null when it did not start, with the reason in `error`.
    static std::unique_ptr<ChildProgram> Start(const ChildProgramStart& start, std::string& error);
    // Ends a program that ends with its parent; lets go of any other.
    ~ChildProgram();
    ChildProgram(const ChildProgram&) = delete;
    ChildProgram& operator=(const ChildProgram&) = delete;

    // Cheap enough to ask every frame. ExitCode is -1 until it has ended, and
    // when a signal ended it.
    bool Running();
    int ExitCode();
    // The signal that ended it; 0: none (Windows has none).
    int Signal();
    std::uint32_t Id() const;

    // Only with pipes. Both wait at most `limit`, so one thread can talk and listen.
    // False: the program did not take all of it in that time, or closed its end.
    bool Write(const void* data, std::size_t size, std::chrono::milliseconds limit);
    // How many bytes came, `size` at most; 0: none in that time; -1: the program closed
    // its end, and all it wrote before has been read.
    std::ptrdiff_t Read(void* data, std::size_t size, std::chrono::milliseconds limit);

    // Brings its main window to the front. False when it has no window yet,
    // or where the platform has no way to do this (Windows only for now).
    bool Show();
    // Asks it to close as its window's X does (a signal elsewhere): it may
    // ask the user to save first, or refuse. False when there was no one to ask.
    bool AskToClose();
    // Ends it now, with the programs it started when it ends with its parent; those also
    // when it has ended itself.
    void End();

private:
    struct State;
    explicit ChildProgram(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

#ifdef _WIN32
// A Windows command line that CommandLineToArgvW (and the C runtime) reads
// back as exactly these arguments: each one quoted when it has a space, tab
// or quote or is empty, with the backslashes before a quote or the closing
// quote doubled (C:\Program Files\x\ stays one argument).
std::wstring WindowsCommandLine(const std::vector<std::wstring>& args);
#endif

}  // namespace cyxwiz::core
