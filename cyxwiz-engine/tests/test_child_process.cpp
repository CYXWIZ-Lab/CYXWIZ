// RunHidden (core/child_process): the Python checks and venv creation start
// their programs with it, without a shell or a console window. The test runs
// itself as the child (--echo-args prints its arguments, one per line), so
// the quoting is checked on every platform without Python.
// ChildProgram: the programs the Engine starts and does not wait for.

#include "../src/core/child_process.h"

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

std::string WithoutCarriageReturns(std::string text) {
    std::string out;
    for (char c : text)
        if (c != '\r') out += c;
    return out;
}

std::string FileText(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Waits for `done`, at most 20 seconds.
template <typename Done>
bool Eventually(Done done) {
    for (int i = 0; i < 2000; ++i) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
}

#ifdef _WIN32
bool ProcessRuns(unsigned long id) {
    HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, id);
    if (!process) return false;
    const bool runs = WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
    CloseHandle(process);
    return runs;
}
#endif

// `folder` is empty when it starts.
void TestChildProgram(const std::filesystem::path& self, const std::filesystem::path& folder) {
    using cyxwiz::core::ChildProgram;
    using cyxwiz::core::ChildProgramStart;
    std::string error;
    const auto log = folder / "output.txt";

    // Arguments, an added and a replaced environment value, the folder, the output and the exit code.
    ChildProgramStart start;
    start.program = self;
    start.arguments = {"--report", "with \"quote\" and space", "caf\xC3\xA9"};
    start.environment = {{"CYXWIZ_TEST_ADDED", "a value"}, {"CYXWIZ_TEST_REPLACED", "new"}};
    start.working_directory = folder;
    start.output_file = log;
    auto program = ChildProgram::Start(start, error);
    Check(program != nullptr, "the program starts: " + error);
    if (program) {
        Check(Eventually([&] { return !program->Running(); }), "the program ends by itself");
        Check(program->ExitCode() == 7, "its exit code comes back, got " + std::to_string(program->ExitCode()));
        const std::string expected = "added=a value\nreplaced=new\nfolder=" + folder.filename().string() +
                                     "\n[with \"quote\" and space]\n";
        const std::string text = WithoutCarriageReturns(FileText(log));
        Check(text.find(expected) != std::string::npos, "it got its arguments, environment and folder; got:\n" + text);
        Check(text.find("to stderr") != std::string::npos, "its stderr is in the same file");
        Check(!program->Show() && !program->AskToClose(), "an ended program has no window to show or close");
    }

    // A program that does not exist, and one that is not a full path.
    ChildProgramStart missing = start;
    missing.program = folder / "no-such-program";
    error.clear();
    Check(!ChildProgram::Start(missing, error) && !error.empty(), "a missing program says why it did not start");
    missing.program = "cyxwiz-no-such-program";
    error.clear();
    Check(!ChildProgram::Start(missing, error) && !error.empty(), "PATH is never searched");

    // End, and letting go: a helper ends with its parent, an application stays.
    start.arguments = {"--wait-for", (folder / "go").string(), (folder / "went").string()};
    for (const bool helper : {true, false}) {
        std::filesystem::remove(folder / "go");
        std::filesystem::remove(folder / "went");
        start.ends_with_parent = helper;
        program = ChildProgram::Start(start, error);
        Check(program && program->Running() && program->ExitCode() == -1, "a waiting program runs: " + error);
        program.reset();
        std::ofstream(folder / "go") << "go";
        if (helper) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            Check(!std::filesystem::exists(folder / "went"), "a helper ends when its parent lets go of it");
        } else {
            Check(Eventually([&] { return std::filesystem::exists(folder / "went"); }),
                  "an application stays when its parent lets go of it");
        }
        std::filesystem::remove(folder / "go");
        std::filesystem::remove(folder / "went");
        program = ChildProgram::Start(start, error);
        if (program) program->End();
        Check(program && !program->Running(), std::string("End ends ") + (helper ? "a helper" : "an application"));
    }

#ifdef _WIN32
    // An inheritable handle of ours does not reach the program: the file can
    // be deleted while the program still runs.
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    const auto held = folder / "held.txt";
    HANDLE handle = CreateFileW(held.c_str(), GENERIC_WRITE, 0, &inherit, CREATE_ALWAYS, 0, nullptr);
    start.ends_with_parent = true;
    program = ChildProgram::Start(start, error);
    CloseHandle(handle);
    Check(program && program->Running() && DeleteFileW(held.c_str()), "the program inherits no other handle of ours");
    program.reset();

    // A parent that is killed: its helper ends with it, its application stays.
    for (const bool helper : {true, false}) {
        std::filesystem::remove(folder / "go");
        std::filesystem::remove(folder / "went");
        std::filesystem::remove(folder / "child_id");
        ChildProgramStart parent;
        parent.program = self;
        parent.arguments = {"--parent", helper ? "helper" : "application", folder.string()};
        parent.ends_with_parent = false;
        auto running = ChildProgram::Start(parent, error);
        unsigned long child = 0;
        const bool told = Eventually([&] {
            const std::string text = FileText(folder / "child_id");
            if (text.empty() || text.back() != '\n') return false;
            child = std::strtoul(text.c_str(), nullptr, 10);
            return true;
        });
        Check(running && told && ProcessRuns(child), "the parent started its program: " + error);
        if (running) running->End();
        if (helper) {
            Check(Eventually([&] { return !ProcessRuns(child); }), "a helper ends when its parent is killed");
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            Check(ProcessRuns(child), "an application stays when its parent is killed");
            std::ofstream(folder / "go") << "go";
            Check(Eventually([&] { return !ProcessRuns(child); }), "that application ends by itself");
        }
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--echo-args") == 0) {
        for (int i = 2; i < argc; ++i) std::cout << "[" << argv[i] << "]\n";
        std::cerr << "this goes to stderr\n";
        return 0;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--exit") == 0) return std::atoi(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "--report") == 0) {
        const char* added = std::getenv("CYXWIZ_TEST_ADDED");
        const char* replaced = std::getenv("CYXWIZ_TEST_REPLACED");
        std::cout << "added=" << (added ? added : "") << "\nreplaced=" << (replaced ? replaced : "")
                  << "\nfolder=" << std::filesystem::current_path().filename().string() << "\n";
        for (int i = 2; i < argc; ++i) std::cout << "[" << argv[i] << "]\n";
        std::cout.flush();
        std::cerr << "to stderr\n";
        return 7;
    }
    // Waits for the file `go` (at most a minute), then writes the file `went`.
    if (argc >= 4 && std::strcmp(argv[1], "--wait-for") == 0) {
        for (int i = 0; i < 6000 && !std::filesystem::exists(argv[2]); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (std::filesystem::exists(argv[2])) std::ofstream(argv[3]) << "went";
        return 0;
    }
#ifdef _WIN32
    // Starts a waiting program, writes its process id, and waits to be killed.
    if (argc >= 4 && std::strcmp(argv[1], "--parent") == 0) {
        const std::filesystem::path folder = argv[3];
        cyxwiz::core::ChildProgramStart start;
        start.program = std::filesystem::absolute(argv[0]);
        start.arguments = {"--write-id-and-wait", folder.string()};
        start.ends_with_parent = std::strcmp(argv[2], "helper") == 0;
        std::string error;
        const auto program = cyxwiz::core::ChildProgram::Start(start, error);
        std::this_thread::sleep_for(std::chrono::seconds(60));
        return program ? 0 : 1;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--write-id-and-wait") == 0) {
        const std::filesystem::path folder = argv[2];
        std::ofstream(folder / "child_id") << GetCurrentProcessId() << "\n";
        for (int i = 0; i < 6000 && !std::filesystem::exists(folder / "go"); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return 0;
    }
#endif

    const std::string self = argv[0];
    const std::vector<std::string> awkward = {"plain", "with space", "with \"quote\"", "trailing\\",
                                              "C:\\Program Files\\Python312\\", "", "a\\\\\"b"};
    std::vector<std::string> args = {self, "--echo-args"};
    args.insert(args.end(), awkward.begin(), awkward.end());
    std::string output;
    const int code = cyxwiz::core::RunHidden(args, &output);
    std::string expected;
    for (const auto& arg : awkward) expected += "[" + arg + "]\n";
    Check(code == 0, "the child exits 0, got " + std::to_string(code));
    Check(WithoutCarriageReturns(output) == expected,
          "every argument arrives as it was given, stdout only; got:\n" + output);

    Check(cyxwiz::core::RunHidden({self, "--exit", "3"}) == 3, "the exit code comes back");
    Check(cyxwiz::core::RunHidden({"cyxwiz-no-such-program-for-this-test"}) == -1,
          "a program that does not exist gives -1");
    Check(cyxwiz::core::RunHidden({}) == -1, "no program gives -1");

#ifdef _WIN32
    // The same command line WindowManager::LaunchProcess builds for a detached
    // Engine or Installer: read back by Windows as the same arguments
    {
        const std::vector<std::wstring> wide = {L"C:\\Program Files\\CyxWiz\\Installer.exe", L"--metadata-root",
                                                L"D:\\test catalog\\", L"with \"quote\"", L"", L"plain",
                                                L"a\\\\\"b", L"trailing\\"};
        std::wstring command = cyxwiz::core::WindowsCommandLine(wide);
        int count = 0;
        LPWSTR* parsed = CommandLineToArgvW(command.c_str(), &count);
        bool same = parsed && count == static_cast<int>(wide.size());
        for (int i = 0; same && i < count; ++i) same = wide[static_cast<size_t>(i)] == parsed[i];
        if (parsed) LocalFree(parsed);
        Check(same, "a Windows command line reads back as the same arguments (a folder with a space and a trailing "
                    "backslash stays one argument)");
    }
#endif

    const auto folder = std::filesystem::temp_directory_path() /
                        ("cyxwiz_child_program_" +
                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(folder);
#ifdef _WIN32
    SetEnvironmentVariableA("CYXWIZ_TEST_REPLACED", "old");
#else
    setenv("CYXWIZ_TEST_REPLACED", "old", 1);
#endif
    TestChildProgram(std::filesystem::absolute(self), folder);
    std::error_code cleanup;
    std::filesystem::remove_all(folder, cleanup);

    if (failures) return 1;
    std::cout << "child process: arguments, stdout, exit code, missing program; a program beside us: output, "
                 "environment, folder, end, stay. OK\n";
    return 0;
}
