// How the system starts the node by itself, and how the node hears that it has to
// end. At places of the test's own: never the real entry of who runs it, and
// systemctl, loginctl and launchctl are never called.
#include "core/child_process.h"
#include "core/end_requests.h"
#include "core/path_text.h"
#include "core/start_with_computer.h"

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace cyxwiz::servernode::core;
namespace fs = std::filesystem;
using When = StartEntry::When;
using std::chrono::milliseconds;

namespace {

struct Folder {
    fs::path path = fs::temp_directory_path() / ("cyxwiz-start-" + std::to_string(std::random_device{}()));
    Folder() { fs::create_directories(path); }
    ~Folder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    fs::path File(const fs::path& name, const std::string& text = "") const {
        const auto file = path / name;
        fs::create_directories(file.parent_path());
        std::ofstream(file, std::ios::binary) << text;
        return file;
    }
};

std::string Read(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

bool Has(const std::string& text, const std::string& part) {
    INFO(text);
    INFO(part);
    const bool has = text.find(part) != std::string::npos;
    CHECK(has);
    return has;
}

bool Until(const std::function<bool()>& what, int seconds = 30) {
    for (int i = 0; i < seconds * 50; ++i) {
        if (what()) return true;
        std::this_thread::sleep_for(milliseconds(20));
    }
    return false;
}

std::string Refusal(const std::function<void()>& what) {
    try {
        what();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

// Every character that means something in one of the formats
NodeStart Awkward() {
    return {cyxwiz::PathFromText("/opt/M\xC3\xBC ller's 100% <b> & \"c\"/$HOME/cyxwiz-server-daemon"),
            cyxwiz::PathFromText("/srv/no de/%h"),
            {"--config=/srv/no de/%h/a$b$$c&d.yaml", "--server=https://cloud.example.com", "--tls-cert=\"x\" \\y\\", "--tls"},
            {{"CYXWIZ_NODE_DATA_DIR", "/da ta/100%/\"q\""}, {"LD_LIBRARY_PATH", "/a:/b&<c>"}}};
}

// A node that is really there, in a folder of the test
NodeStart Real(const Folder& folder) {
    const auto settings = folder.File(fs::path("node") / "server_config.yaml");
    return {folder.File(fs::path("bin") / kNodeProgram), folder.path / "node",
            {"--config=" + cyxwiz::PathText(settings), "--server=https://cloud.example.com"}, {}};
}

// systemd and launchd as the test wants them
struct Programs {
    std::vector<std::string> ran;
    std::map<std::string, int> codes;
    bool enabled = false, lingers = false, may_linger = true, loads = true;
    int operator()(const std::vector<std::string>& args, std::string* output) {
        std::string line;
        for (const auto& arg : args) line += (line.empty() ? "" : " ") + arg;
        ran.push_back(line);
        if (line == "systemctl --user enable cyxwiz-server-node.service") enabled = true;
        if (line == "loginctl --no-ask-password enable-linger") lingers = may_linger;
        if (output && line.find("LoadState") != std::string::npos) *output = loads ? "LoadState=loaded\n" : "LoadState=bad-setting\n";
        if (output && line.find("is-enabled") != std::string::npos) *output = enabled ? "enabled\n" : "disabled\n";
        if (output && line == "loginctl show-user ada --property=Linger") *output = lingers ? "Linger=yes\n" : "Linger=no\n";
        const auto code = codes.find(line);
        return code == codes.end() ? 0 : code->second;
    }
    bool Ran(const std::string& line) const { return std::find(ran.begin(), ran.end(), line) != ran.end(); }
    RunProgram Run() {
        return [this](const std::vector<std::string>& args, std::string* output) { return (*this)(args, output); };
    }
};

}  // namespace

TEST_CASE("What an entry says is read back as it was, whatever the names hold", "[start]") {
    const auto start = Awkward();
    CHECK(ReadSystemdUnit(SystemdUnit(start)) == start);
    CHECK(ReadLaunchAgent(LaunchAgent(start)) == start);
    CHECK(SettingsFile(start) == cyxwiz::PathFromText("/srv/no de/%h/a$b$$c&d.yaml"));

    const NodeStart plain{"/opt/node/cyxwiz-server-daemon", "/srv/node", {}, {}};
    CHECK(ReadSystemdUnit(SystemdUnit(plain)) == plain);
    CHECK(ReadLaunchAgent(LaunchAgent(plain)) == plain);
    CHECK(SettingsFile(plain).empty());
#ifdef _WIN32
    // Quotes are in no name on Windows, but may be in an option
    const NodeStart windows{L"C:\\M\u00FC ller's 100% & $x\\cyxwiz-server-daemon.exe", L"D:\\no de\\%h",
                            {"--config=D:\\no de\\%h\\a & b.yaml", start.arguments[2], "--tls"}, start.environment};
    CHECK(ReadStarterCommand(StarterCommand(windows)) == windows);
    // Short, for the 260 characters that Windows takes
    CHECK(StarterCommand({L"C:\\My Node\\cyxwiz-server-daemon.exe", L"C:\\My Node", {"--config=C:\\My Node\\config\\n.yaml"}, {}}) ==
          L"\"C:\\My Node\\cyxwiz-node-starter.exe\" --config=config\\n.yaml");
    CHECK(StarterCommand({L"C:\\cyxwiz-server-daemon.exe", L"D:\\n", {"--config=D:\\nn\\n.yaml"}, {}}) ==
          L"C:\\cyxwiz-node-starter.exe --start-folder=D:\\n --config=D:\\nn\\n.yaml");
#endif
}

TEST_CASE("The unit says to systemd what it should do", "[start]") {
    const auto unit = SystemdUnit({cyxwiz::PathFromText("/opt/a $b/100%/cyxwiz-server-daemon"), "/srv/my node",
                                   {"--config=/srv/my node/50%$x.yaml"}, {{"CYXWIZ_NODE_DATA_DIR", "/da ta"}}});
    Has(unit, "\nExecStart=\"/opt/a $b/100%%/cyxwiz-server-daemon\" \"--config=/srv/my node/50%%$$x.yaml\"\n");
    Has(unit, "\nWorkingDirectory=/srv/my node\n");
    Has(unit, "\nEnvironment=\"CYXWIZ_NODE_DATA_DIR=/da ta\"\n");
    Has(unit, "\nRestart=on-failure\n");
    Has(unit, "\nWantedBy=default.target\n");
}

TEST_CASE("The LaunchAgent says to macOS what it should do", "[start]") {
    const auto plist = LaunchAgent({"/opt/a & b/cyxwiz-server-daemon", "/srv/<node>", {"--tls"}, {}});
    Has(plist, "<key>Label</key>\n  <string>ai.cyxwiz.server-node</string>");
    Has(plist, "<array>\n    <string>/opt/a &amp; b/cyxwiz-server-daemon</string>\n    <string>--tls</string>\n  </array>");
    Has(plist, "<key>WorkingDirectory</key>\n  <string>/srv/&lt;node&gt;</string>");
    Has(plist, "<key>RunAtLoad</key>\n  <true/>");
    Has(plist, "<key>SuccessfulExit</key>\n    <false/>");
    CHECK(plist.find("EnvironmentVariables") == std::string::npos);
}

TEST_CASE("Linux: the node starts with the computer", "[start]") {
    Folder folder;
    Programs programs;
    const auto start = Real(folder);
    const auto file = folder.path / "systemd" / "user" / "cyxwiz-server-node.service";
    const auto entry = StartBySystemd(file.parent_path(), "ada", programs.Run());
    CHECK(entry->Now().start.program.empty());
    CHECK(entry->Now().when == When::ByHand);
    CHECK(entry->Off().empty());
    CHECK_FALSE(programs.Ran("systemctl --user disable cyxwiz-server-node.service"));  // there was none

    entry->On(start);
    CHECK(Read(file) == SystemdUnit(start));
    CHECK(programs.Ran("systemctl --user daemon-reload"));
    const auto on = entry->Now();
    CHECK(on.when == When::WithComputer);
    CHECK(on.start == start);
    CHECK(on.problem.empty());
    CHECK(on.note.empty());

    // Again: the same file, and no second question for the linger
    const auto written = fs::last_write_time(file);
    programs.ran.clear();
    entry->On(start);
    CHECK(fs::last_write_time(file) == written);
    CHECK_FALSE(programs.Ran("loginctl --no-ask-password enable-linger"));

    entry->StartNow();
    CHECK(programs.ran.back() == "systemctl --user start cyxwiz-server-node.service");
    programs.codes["systemctl --user start cyxwiz-server-node.service"] = 1;
    Has(Refusal([&] { entry->StartNow(); }), "systemctl --user status cyxwiz-server-node.service");

    programs.enabled = false;
    CHECK(entry->Now().when == When::ByHand);
    Has(entry->Now().problem, "switched off in systemd");
    entry->On(start);
    CHECK(entry->Now().when == When::WithComputer);

    // Off leaves the linger to its owner, and says so
    Has(entry->Off(), "loginctl disable-linger");
    CHECK_FALSE(fs::exists(file));
    CHECK(programs.Ran("systemctl --user disable cyxwiz-server-node.service"));
    CHECK(programs.lingers);
    CHECK(entry->Now().when == When::ByHand);
}

TEST_CASE("Linux: a system that starts nothing while nobody is signed in", "[start]") {
    Folder folder;
    Programs programs;
    programs.may_linger = false;
    const auto entry = StartBySystemd(folder.path / "user", "ada", programs.Run());
    entry->On(Real(folder));
    CHECK(entry->Now().when == When::AtSignIn);
    Has(entry->Now().note, "sudo loginctl enable-linger ada");
    CHECK(entry->Off().empty());
}

TEST_CASE("Linux: without systemd nothing is written", "[start]") {
    Folder folder;
    Programs programs;
    programs.codes["systemctl --user show --property=Version"] = -1;
    const auto entry = StartBySystemd(folder.path / "user", "ada", programs.Run());
    Has(Refusal([&] { entry->On(Real(folder)); }), "needs systemd");
    CHECK_FALSE(fs::exists(folder.path / "user"));

    programs.codes.clear();
    programs.loads = false;
    Has(Refusal([&] { entry->On(Real(folder)); }), "systemd cannot start this program: ");
    CHECK(entry->Now().start.program.empty());

    programs.loads = true;
    programs.codes = {{"systemctl --user enable cyxwiz-server-node.service", 1}};
    Has(Refusal([&] { entry->On(Real(folder)); }), "systemd did not take");
}

TEST_CASE("macOS: the node starts when its owner signs in", "[start]") {
    Folder folder;
    Programs programs;
    const auto start = Real(folder);
    const auto file = folder.path / "agents" / "ai.cyxwiz.server-node.plist";
    const auto entry = StartByLaunchAgent(file.parent_path(), "501", programs.Run());
    entry->On(start);
    CHECK(Read(file) == LaunchAgent(start));
    CHECK(programs.ran.empty());  // told now, macOS would start a second node
    CHECK(entry->Now().when == When::AtSignIn);
    CHECK(entry->Now().start == start);

    entry->StartNow();
    CHECK(programs.ran == std::vector<std::string>{"launchctl bootout gui/501/ai.cyxwiz.server-node",
                                                   "launchctl bootstrap gui/501 " + cyxwiz::PathText(file)});
    CHECK(entry->Off().empty());
    CHECK_FALSE(fs::exists(file));
    CHECK(entry->Now().when == When::ByHand);
}

TEST_CASE("An entry whose program, folder or settings went away says so", "[start]") {
    Folder folder;
    Programs programs;
    const auto start = Real(folder);
    const auto entry = StartByLaunchAgent(folder.path / "agents", "501", programs.Run());
    entry->On(start);
    fs::remove(SettingsFile(start));
    CHECK(entry->Now().when == When::ByHand);
    Has(entry->Now().problem, "Its settings file is not there: " + cyxwiz::PathText(SettingsFile(start)));
    fs::remove_all(start.folder);
    Has(entry->Now().problem, "Its folder is not there: ");
    fs::remove(start.program);
    Has(entry->Now().problem, "Its program is not there: " + cyxwiz::PathText(start.program));
}

TEST_CASE("A name that no format can hold is refused", "[start]") {
    Folder folder;
    Programs programs;
    auto start = Real(folder);
    start.arguments.push_back("--server=a\nExecStart=b");
    const auto entry = StartBySystemd(folder.path / "user", "ada", programs.Run());
    Has(Refusal([&] { entry->On(start); }), "cannot hold");
    CHECK_FALSE(fs::exists(folder.path / "user"));
}

// ===== The node of the cases below: this program again, see main =====

namespace {

const char* const kReport = "CYXWIZ_TEST_NODE_REPORT";

fs::path ThisProgram() {
#ifdef _WIN32
    wchar_t path[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, path, MAX_PATH);
    return path;
#elif defined(__linux__)
    return fs::read_symlink("/proc/self/exe");
#else
    return {};
#endif
}

std::string Line(const std::string& report, const std::string& name) {
    const auto at = report.find("\n" + name + "=");
    if (at == std::string::npos) return {};
    const auto from = at + name.size() + 2;
    return report.substr(from, report.find('\n', from) - from);
}

std::atomic<bool> g_end{false};

int RunAsNode(const fs::path& file, int argc, char** argv) {
    ListenForEnd([] { g_end = true; }, [] { return std::string("A training job is being saved."); });
    {
        std::ofstream report(file.string() + ".part", std::ios::binary);
        report << "\nfolder=" << cyxwiz::PathText(fs::current_path());
        for (int i = 1; i < argc; ++i) report << "\nargument" << i << "=" << argv[i];
        const char* data = std::getenv("CYXWIZ_NODE_DATA_DIR");
        report << "\ndata=" << (data ? data : "");
#ifdef _WIN32
        report << "\npid=" << GetCurrentProcessId() << "\nwindow=" << (IsWindowVisible(GetConsoleWindow()) ? "yes" : "no") << "\n";
#else
        report << "\npid=" << getpid() << "\n";
#endif
    }
    fs::rename(file.string() + ".part", file);
#ifdef _WIN32
    if (argc > 1 && std::string(argv[1]) == "break") GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, 0);
#endif
    for (int i = 0; i < 3000 && !g_end; ++i) std::this_thread::sleep_for(milliseconds(20));
    // As a job that saves
    std::this_thread::sleep_for(milliseconds(500));
    std::ofstream(file, std::ios::app | std::ios::binary) << "saved=" << (g_end ? "yes" : "nobody asked") << "\n";
    return 7;
}

std::unique_ptr<cyxwiz::core::ChildProgram> StartNode(const fs::path& report, std::vector<std::string> arguments = {}) {
    cyxwiz::core::ChildProgramStart start;
    start.program = ThisProgram();
    start.arguments = std::move(arguments);
    start.environment = {{kReport, cyxwiz::PathText(report)}};
    std::string error;
    auto node = cyxwiz::core::ChildProgram::Start(start, error);
    INFO(error);
    REQUIRE(node);
    // A virus scanner can hold a new file for a moment
    REQUIRE(Until([&] { return !Line(Read(report), "pid").empty(); }));
    return node;
}

}  // namespace

#ifdef _WIN32

namespace {

HWND WindowOf(DWORD process) {
    for (HWND window = nullptr; (window = FindWindowExW(nullptr, window, L"CyxWizServerNodeSession", nullptr)) != nullptr;) {
        DWORD owner = 0;
        GetWindowThreadProcessId(window, &owner);
        if (owner == process) return window;
    }
    return nullptr;
}

DWORD_PTR Send(HWND window, UINT message, WPARAM w, UINT wait) {
    DWORD_PTR answer = 99;
    SendMessageTimeoutW(window, message, w, 0, SMTO_NORMAL, wait, &answer);
    return answer;
}

// The place of the registry that the test has instead of Windows' own
struct Key {
    std::wstring path = L"Software\\CyxWiz-test-" + std::to_wstring(GetCurrentProcessId());
    ~Key() { RegDeleteTreeW(HKEY_CURRENT_USER, path.c_str()); }
    std::wstring Value() const {
        wchar_t text[1024] = {};
        DWORD bytes = sizeof(text);
        RegGetValueW(HKEY_CURRENT_USER, (path + L"\\CurrentVersion\\Run").c_str(), L"CyxWiz Server Node", RRF_RT_REG_SZ, nullptr,
                     text, &bytes);
        return text;
    }
    void TaskManager(BYTE state) const {
        const BYTE bytes[12] = {state};
        RegSetKeyValueW(HKEY_CURRENT_USER, (path + L"\\CurrentVersion\\Explorer\\StartupApproved\\Run").c_str(), L"CyxWiz Server Node",
                        REG_BINARY, bytes, sizeof(bytes));
    }
};

}  // namespace

TEST_CASE("Windows: the node starts when its owner signs in", "[start][windows]") {
    Folder folder;
    Key key;
    auto start = Real(folder);
    const auto entry = StartBySignIn(key.path);
    CHECK(entry->Now().start.program.empty());
    CHECK(entry->Off().empty());

    Has(Refusal([&] { entry->On(start); }), "The node's starter is missing");
    CHECK(key.Value().empty());
    const auto starter = folder.File(fs::path("bin") / kNodeStarter);
    entry->On(start);
    CHECK(key.Value() == StarterCommand(start));
    CHECK(entry->Now().when == When::AtSignIn);
    CHECK(entry->Now().start == start);

    // The Task Manager's switch
    key.TaskManager(3);
    CHECK(entry->Now().when == When::ByHand);
    Has(entry->Now().problem, "Task Manager");
    entry->On(start);
    CHECK(entry->Now().when == When::AtSignIn);
    key.TaskManager(2);
    CHECK(entry->Now().when == When::AtSignIn);

    fs::remove(starter);
    Has(entry->Now().problem, "Its starter is not there: " + cyxwiz::PathText(starter));
    fs::remove(start.program);
    Has(entry->Now().problem, "Its program is not there: " + cyxwiz::PathText(start.program));

    folder.File(fs::path("bin") / kNodeStarter);
    start.arguments.push_back("--tls-cert=" + std::string(200, 'x'));
    Has(Refusal([&] { entry->On(start); }), "longer than 260 characters");
    CHECK(entry->Now().start != start);

    CHECK(entry->Off().empty());
    CHECK(key.Value().empty());
    CHECK(entry->Now().start.program.empty());
}

TEST_CASE("Windows: the starter starts the node as the entry says, without a window", "[start][windows]") {
    Folder folder;
    Key key;
    const auto bin = folder.path / "my bin", home = folder.path / cyxwiz::PathFromText("M\xC3\xBCller & Co"), report = folder.path / "report";
    fs::create_directories(bin);
    fs::create_directories(home);
    fs::copy_file(CYXWIZ_NODE_STARTER, bin / kNodeStarter);
    fs::copy_file(ThisProgram(), bin / kNodeProgram);
    // The libraries of this program stay where they are
    std::wstring path(32767, L'\0');
    path.resize(GetEnvironmentVariableW(L"PATH", path.data(), static_cast<DWORD>(path.size())));
    SetEnvironmentVariableW(L"PATH", (ThisProgram().parent_path().wstring() + L";" + path).c_str());
    SetEnvironmentVariableA(kReport, report.string().c_str());
    const auto entry = StartBySignIn(key.path);
    entry->On({bin / kNodeProgram, home, {"--server=a b", "--tls"}, {{"CYXWIZ_NODE_DATA_DIR", "D:\\da ta"}}});
    entry->StartNow();
    SetEnvironmentVariableA(kReport, nullptr);
    SetEnvironmentVariableW(L"PATH", path.c_str());
    REQUIRE(Until([&] { return fs::exists(report); }));

    const auto said = Read(report);
    CHECK(Line(said, "folder") == cyxwiz::PathText(home));
    CHECK(Line(said, "argument1") == "--server=a b");
    CHECK(Line(said, "argument2") == "--tls");
    CHECK(Line(said, "data") == "D:\\da ta");
    CHECK(Line(said, "window") == "no");

    // The user signs out: the node saves before it goes
    const auto id = static_cast<DWORD>(std::stoul(Line(said, "pid")));
    const HANDLE node = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id);
    REQUIRE(node);
    REQUIRE(Until([&] { return WindowOf(id) != nullptr; }));
    Send(WindowOf(id), WM_QUERYENDSESSION, 0, 5000);
    Send(WindowOf(id), WM_ENDSESSION, TRUE, 100);
    CHECK(WaitForSingleObject(node, 10000) == WAIT_OBJECT_0);
    CloseHandle(node);
    CHECK(Line(Read(report), "saved") == "yes");
}

TEST_CASE("Windows: the node ends with the session, and not before", "[end][windows]") {
    Folder folder;
    const auto report = folder.path / "report";
    const auto node = StartNode(report);
    const auto id = static_cast<DWORD>(std::stoul(Line(Read(report), "pid")));
    REQUIRE(Until([&] { return WindowOf(id) != nullptr; }));
    const auto window = WindowOf(id);

    // Another program holds the shutdown up, and it is called off
    CHECK(Send(window, WM_QUERYENDSESSION, 0, 5000) == TRUE);
    wchar_t reason[100] = {};
    DWORD size = 100;
    CHECK(ShutdownBlockReasonQuery(window, reason, &size));
    CHECK(std::wstring(reason) == L"A training job is being saved.");
    CHECK(Send(window, WM_ENDSESSION, FALSE, 5000) == 0);
    size = 100;
    CHECK_FALSE(ShutdownBlockReasonQuery(window, reason, &size));
    std::this_thread::sleep_for(milliseconds(700));
    CHECK(node->Running());

    CHECK(Send(window, WM_QUERYENDSESSION, 0, 5000) == TRUE);
    CHECK(node->Running());
    Send(window, WM_ENDSESSION, TRUE, 100);
    CHECK(Until([&] { return !node->Running(); }, 10));
    CHECK(node->ExitCode() == 7);  // by itself
    CHECK(Line(Read(report), "saved") == "yes");
}

TEST_CASE("Windows: Ctrl+Break ends the node cleanly", "[end][windows]") {
    Folder folder;
    const auto node = StartNode(folder.path / "report", {"break"});
    CHECK(Until([&] { return !node->Running(); }, 10));
    CHECK(node->ExitCode() == 7);
    CHECK(Line(Read(folder.path / "report"), "saved") == "yes");
}

#elif defined(__linux__)

TEST_CASE("The terminal closes: the node ends cleanly, unless it was told to outlive it", "[end]") {
    for (const bool nohup : {false, true}) {
        INFO("nohup " << nohup);
        Folder folder;
        const auto report = folder.path / "report";
        const auto before = std::signal(SIGHUP, nohup ? SIG_IGN : SIG_DFL);
        const auto node = StartNode(report);
        std::signal(SIGHUP, before);
        const auto id = static_cast<pid_t>(std::stol(Line(Read(report), "pid")));
        REQUIRE(kill(id, SIGHUP) == 0);
        if (nohup) {
            std::this_thread::sleep_for(milliseconds(1000));
            CHECK(node->Running());
            kill(id, SIGTERM);
        }
        CHECK(Until([&] { return !node->Running(); }, 10));
        CHECK(node->ExitCode() == 7);
        CHECK(Line(Read(report), "saved") == "yes");
    }
}

#endif

int main(int argc, char** argv) {
    if (const char* report = std::getenv(kReport)) return RunAsNode(cyxwiz::PathFromText(report), argc, argv);
    return Catch::Session().run(argc, argv);
}
