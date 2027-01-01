// The node's icon at the clock of Windows' taskbar, and its one window. On a desktop of
// the test's own: nothing shows on the screen of who runs it.
#include "core/end_requests.h"
#include "core/node_icon.h"
#include "core/one_window.h"

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <commctrl.h>
#include <shellapi.h>

using namespace cyxwiz::servernode::core;
namespace fs = std::filesystem;
using std::chrono::milliseconds;

TEST_CASE("The icon says what the window says, and is grey while nobody can have the machine", "[icon]") {
    NodeStatus node;
    node.title = "Online and free";
    node.state = NodeState::Online;
    CHECK(IconOf(node).hint == "CyxWiz Node: Online and free");
    CHECK(IconOf(node).state == "Online and free");
    CHECK(IconOf(node).offline == true);
    CHECK_FALSE(IconOf(node).quiet);
    node.state = NodeState::Training;
    node.offline = true;  // somebody still has it
    CHECK(IconOf(node).offline == false);
    CHECK_FALSE(IconOf(node).quiet);
    node.state = NodeState::Offline;
    CHECK(IconOf(node).offline == false);
    CHECK(IconOf(node).quiet);
    node.state = NodeState::OwnWork;
    node.offline = false;
    CHECK(IconOf(node).offline == true);
    CHECK(IconOf(node).quiet);
    for (const auto state : {NodeState::NoConnection, NodeState::NeedsAttention, NodeState::SignedOut, NodeState::NotSetUp,
                             NodeState::Checking, NodeState::Connecting}) {
        node.state = state;
        CHECK_FALSE(IconOf(node).offline.has_value());
        CHECK(IconOf(node).quiet);
    }
}

namespace {

const char* const kFolder = "CYXWIZ_TEST_ICON_FOLDER";

// ===== The node of the cases below: this program again, see main =====

std::atomic<bool> g_end{false};

int RunAsNode(const fs::path& folder) {
    const auto say = [&](const std::string& line) {
        static std::mutex one;
        std::lock_guard<std::mutex> lock(one);
        std::ofstream(folder / "said", std::ios::app | std::ios::binary) << line << "\n";
    };
    ListenForEnd([] { g_end = true; }, [] { return std::string(); });
    {
        std::atomic<bool> offline{false};
        NodeIcon icon({.open_window = [&] { say("open"); },
                       .go_offline =
                           [&](bool now) {
                               say(now ? "offline" : "online");
                               std::this_thread::sleep_for(milliseconds(1500));  // a server that takes its time
                               offline = now;
                           },
                       .before_exit =
                           [&](const NodeStatus& node) {
                               say("asked");
                               return "Before the end of: " + node.title;
                           },
                       .exit =
                           [&] {
                               say("exit");
                               g_end = true;
                           }});
        for (int i = 0; i < 3000 && !g_end; ++i) {
            NodeStatus node;
            node.offline = offline;
            node.state = offline ? NodeState::Offline : NodeState::Online;
            node.title = offline ? "Offline, by your choice" : "Online and free";
            if (fs::exists(folder / "busy")) {
                node.state = NodeState::Training;
                node.title = "Training for someone";
            }
            icon.Show(node);
            std::this_thread::sleep_for(milliseconds(20));
        }
        icon.NodeStops();
        std::this_thread::sleep_for(milliseconds(300));  // as a job that saves
        say(icon.Shown() ? "shown" : "not shown");
    }
    say("ended");
    return 7;
}

bool Until(const std::function<bool()>& what, int seconds = 15) {
    for (int i = 0; i < seconds * 50; ++i) {
        if (what()) return true;
        std::this_thread::sleep_for(milliseconds(20));
    }
    return false;
}

struct Desktop {
    std::wstring name = L"cyxwiz-test-" + std::to_wstring(GetCurrentProcessId());
    HDESK before = GetThreadDesktop(GetCurrentThreadId());
    HDESK own = CreateDesktopW(name.c_str(), nullptr, nullptr, 0, GENERIC_ALL, nullptr);
    Desktop() {
        REQUIRE(own);
        REQUIRE(SetThreadDesktop(own));
    }
    ~Desktop() {
        SetThreadDesktop(before);
        CloseDesktop(own);
    }
};

// A taskbar as Shell_NotifyIcon finds it: it gets each call in a message
struct Taskbar {
    struct Call {
        DWORD what = 0;
        HWND window = nullptr;
        UINT message = 0;
        std::wstring hint;
        DWORD icon = 0;
    };
    std::mutex mutex;
    std::vector<Call> calls;
    bool has_icon = false;
    int late = 0;  // so many calls are done, but answered after Windows gave up waiting
    HWND window = nullptr;
    std::thread thread;

    explicit Taskbar(HDESK desktop) {
        std::promise<void> there;
        thread = std::thread([&] {
            SetThreadDesktop(desktop);
            WNDCLASSW kind{};
            kind.lpszClassName = L"Shell_TrayWnd";
            kind.hInstance = GetModuleHandleW(nullptr);
            kind.lpfnWndProc = [](HWND window, UINT message, WPARAM w, LPARAM l) -> LRESULT {
                auto* bar = reinterpret_cast<Taskbar*>(GetWindowLongPtrW(window, GWLP_USERDATA));
                if (message != WM_COPYDATA || !bar) return DefWindowProcW(window, message, w, l);
                const auto& data = *reinterpret_cast<const COPYDATASTRUCT*>(l);
                const auto* words = static_cast<const DWORD*>(data.lpData);
                if (data.dwData != 1 || data.cbData < 32 + 128 * sizeof(wchar_t)) return FALSE;
                // Signature, call, then the icon's description with handles of 32 bits
                Call call{words[1], reinterpret_cast<HWND>(static_cast<LONG_PTR>(static_cast<LONG>(words[3]))), words[6],
                          reinterpret_cast<const wchar_t*>(words + 8), words[7]};
                std::lock_guard<std::mutex> lock(bar->mutex);
                const bool can = (call.what == NIM_ADD) != bar->has_icon;
                if (call.what == NIM_ADD || (call.what == NIM_DELETE && can)) bar->has_icon = call.what == NIM_ADD;
                bar->calls.push_back(std::move(call));
                if (bar->late > 0) return --bar->late, FALSE;
                return can;
            };
            RegisterClassW(&kind);
            window = CreateWindowW(kind.lpszClassName, L"", WS_OVERLAPPED, 0, 0, 0, 0, nullptr, nullptr, kind.hInstance, nullptr);
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
            there.set_value();
            for (MSG message; GetMessageW(&message, nullptr, 0, 0) > 0;) DispatchMessageW(&message);
            DestroyWindow(window);
            UnregisterClassW(kind.lpszClassName, kind.hInstance);
        });
        there.get_future().get();
    }
    ~Taskbar() {
        PostThreadMessageW(GetThreadId(thread.native_handle()), WM_QUIT, 0, 0);
        thread.join();
    }
    // The last call of this kind; none: what is 99
    Call Last(DWORD what) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto call = calls.rbegin(); call != calls.rend(); ++call) {
            if (call->what == what) return *call;
        }
        return {99};
    }
    std::size_t Count(DWORD what) {
        std::lock_guard<std::mutex> lock(mutex);
        return static_cast<std::size_t>(std::count_if(calls.begin(), calls.end(), [&](const Call& call) { return call.what == what; }));
    }
};

// The program above, on the desktop of the test
struct Node {
    fs::path folder = fs::temp_directory_path() / ("cyxwiz-icon-" + std::to_string(std::random_device{}()));
    PROCESS_INFORMATION process{};

    explicit Node(Desktop& desktop) {
        fs::create_directories(folder);
        SetEnvironmentVariableA(kFolder, folder.string().c_str());
        wchar_t path[MAX_PATH] = {};
        GetModuleFileNameW(nullptr, path, MAX_PATH);
        STARTUPINFOW start{};
        start.cb = sizeof(start);
        start.lpDesktop = desktop.name.data();
        const bool started = CreateProcessW(path, nullptr, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &start, &process);
        SetEnvironmentVariableA(kFolder, nullptr);
        REQUIRE(started);
        REQUIRE(Until([&] { return Window(L"CyxWizServerNodeIcon") && Window(L"CyxWizServerNodeSession"); }));
    }
    ~Node() {
        if (WaitForSingleObject(process.hProcess, 0) != WAIT_OBJECT_0) TerminateProcess(process.hProcess, 1);
        WaitForSingleObject(process.hProcess, 5000);
        CloseHandle(process.hProcess);
        CloseHandle(process.hThread);
        std::error_code ec;
        fs::remove_all(folder, ec);
    }
    HWND Window(const wchar_t* kind, const wchar_t* title = nullptr) const {
        for (HWND window = nullptr; (window = FindWindowExW(nullptr, window, kind, title)) != nullptr;) {
            DWORD owner = 0;
            GetWindowThreadProcessId(window, &owner);
            if (owner == process.dwProcessId) return window;
        }
        return nullptr;
    }
    int Said(const std::string& line) const {
        std::ifstream in(folder / "said");
        int times = 0;
        for (std::string one; std::getline(in, one);) times += one == line;
        return times;
    }
    HWND Menu(UINT message) const {
        PostMessageW(Window(L"CyxWizServerNodeIcon"), message, MAKEWPARAM(200, 200), MAKELPARAM(WM_CONTEXTMENU, 1));
        REQUIRE(Until([&] { return Window(L"#32768") != nullptr; }));
        return Window(L"#32768");
    }
    void Type(wchar_t letter) const {
        const auto menu = Window(L"#32768");
        PostMessageW(menu, WM_CHAR, letter, 1);
        REQUIRE(Until([&] { return Window(L"#32768") == nullptr; }));
    }
    HWND Question() const {
        REQUIRE(Until([&] { return Window(L"#32770", L"CyxWiz Node") != nullptr; }));
        std::this_thread::sleep_for(milliseconds(300));  // until it is drawn
        return Window(L"#32770", L"CyxWiz Node");
    }
    // Windows asks every window of the program, also the menu and the question, and then ends its session
    void SessionEnds() const {
        std::vector<HWND> windows;
        for (HWND window = nullptr; (window = FindWindowExW(nullptr, window, nullptr, nullptr)) != nullptr;) {
            DWORD owner = 0;
            GetWindowThreadProcessId(window, &owner);
            if (owner == process.dwProcessId) windows.push_back(window);
        }
        CHECK(windows.size() >= 2);
        for (const HWND window : windows) {
            wchar_t kind[80] = {};
            GetClassNameW(window, kind, 80);
            INFO(fs::path(kind).string());
            DWORD_PTR answer = 0;
            const auto asked = std::chrono::steady_clock::now();
            CHECK(SendMessageTimeoutW(window, WM_QUERYENDSESSION, 0, 0, SMTO_NORMAL, 3000, &answer));
            CHECK(answer == TRUE);
            CHECK(std::chrono::steady_clock::now() - asked < milliseconds(2000));  // Windows gives 5 s; a busy PC takes one
        }
        CHECK(SendMessageTimeoutW(Window(L"CyxWizServerNodeIcon"), WM_ENDSESSION, TRUE, 0, SMTO_NORMAL, 500, nullptr));
        // This one holds Windows back until the node has saved
        SendMessageTimeoutW(Window(L"CyxWizServerNodeSession"), WM_ENDSESSION, TRUE, 0, SMTO_NORMAL, 100, nullptr);
        CHECK(EndsByItself());
    }
    bool EndsByItself() const {
        DWORD code = 0;
        return WaitForSingleObject(process.hProcess, 15000) == WAIT_OBJECT_0 && GetExitCodeProcess(process.hProcess, &code) &&
               code == 7 && Said("ended") == 1;
    }
};

std::vector<std::wstring> Lines(HWND menu) {
    const auto handle = reinterpret_cast<HMENU>(SendMessageW(menu, MN_GETHMENU, 0, 0));
    std::vector<std::wstring> lines;
    for (int i = 0; i < GetMenuItemCount(handle); ++i) {
        wchar_t text[100] = {};
        GetMenuStringW(handle, i, text, 100, MF_BYPOSITION);
        const auto state = GetMenuState(handle, i, MF_BYPOSITION);
        lines.push_back((state & MF_SEPARATOR) ? L"-" : (state & MF_GRAYED) ? L"(" + std::wstring(text) + L")" : text);
    }
    return lines;
}

using Words = std::vector<std::wstring>;

}  // namespace

TEST_CASE("The icon follows the node, comes back with the taskbar, and goes with the node", "[icon]") {
    Desktop desktop;
    Taskbar taskbar(desktop.own);
    Node node(desktop);
    REQUIRE(Until([&] { return taskbar.Count(NIM_ADD) == 1; }));
    CHECK(taskbar.Last(NIM_ADD).hint == L"CyxWiz Node: Online and free");
    CHECK(taskbar.Last(NIM_ADD).icon != 0);
    CHECK(Until([&] { return taskbar.Count(NIM_SETVERSION) == 1; }));

    std::ofstream(node.folder / "busy") << "";
    REQUIRE(Until([&] { return taskbar.Last(NIM_MODIFY).what == NIM_MODIFY; }));
    CHECK(taskbar.Last(NIM_MODIFY).hint == L"CyxWiz Node: Training for someone");
    std::this_thread::sleep_for(milliseconds(300));
    CHECK(taskbar.Count(NIM_MODIFY) == 1);  // no news, no call

    PostMessageW(node.Window(L"CyxWizServerNodeIcon"), RegisterWindowMessageW(L"TaskbarCreated"), 0, 0);
    CHECK(Until([&] { return taskbar.Count(NIM_ADD) == 2; }));
    CHECK(taskbar.Last(NIM_ADD).hint == L"CyxWiz Node: Training for someone");

    node.SessionEnds();
    CHECK(taskbar.Last(NIM_MODIFY).hint == L"CyxWiz Node: The node stops");
    CHECK(taskbar.Count(NIM_DELETE) == 1);
    CHECK(node.Said("shown") == 1);
}

TEST_CASE("A node without a taskbar goes on, and shows its icon once there is one", "[icon]") {
    Desktop desktop;
    Node node(desktop);
    std::this_thread::sleep_for(milliseconds(300));
    CHECK(WaitForSingleObject(node.process.hProcess, 0) == WAIT_TIMEOUT);
    {
        Taskbar taskbar(desktop.own);
        CHECK(Until([&] { return taskbar.Count(NIM_ADD) == 1; }));
    }
    node.SessionEnds();
}

TEST_CASE("An icon that a busy taskbar took without a word is the node's all the same", "[icon]") {
    Desktop desktop;
    Taskbar taskbar(desktop.own);
    taskbar.late = 1;
    Node node(desktop);
    CHECK(Until([&] { return taskbar.Count(NIM_SETVERSION) == 1; }, 3));
    std::ofstream(node.folder / "busy") << "";
    CHECK(Until([&] { return taskbar.Last(NIM_MODIFY).hint == L"CyxWiz Node: Training for someone"; }, 3));
    CHECK(taskbar.Count(NIM_ADD) == 1);
    node.SessionEnds();
    CHECK(node.Said("shown") == 1);
    CHECK_FALSE(taskbar.has_icon);
}

TEST_CASE("What the icon's menu offers", "[icon]") {
    Desktop desktop;
    Taskbar taskbar(desktop.own);
    Node node(desktop);
    REQUIRE(Until([&] { return taskbar.Count(NIM_ADD) == 1; }));
    const auto message = taskbar.Last(NIM_ADD).message;
    const auto window = node.Window(L"CyxWizServerNodeIcon");

    PostMessageW(window, message, 0, MAKELPARAM(NIN_SELECT, 1));  // a click
    CHECK(Until([&] { return node.Said("open") == 1; }));

    CHECK(Lines(node.Menu(message)) == Words{L"(Online and free)", L"-", L"Open CyxWiz Node", L"Go offline", L"-", L"Exit"});
    node.Type(L'g');
    CHECK(Until([&] { return node.Said("offline") == 1; }));
    // The server takes its time, and the icon does not wait for it
    CHECK(Lines(node.Menu(message)).at(3) == L"Go offline");
    PostMessageW(window, WM_CANCELMODE, 0, 0);
    REQUIRE(Until([&] { return !node.Window(L"#32768"); }));
    REQUIRE(Until([&] { return taskbar.Last(NIM_MODIFY).hint == L"CyxWiz Node: Offline, by your choice"; }));
    CHECK(taskbar.Last(NIM_MODIFY).icon != taskbar.Last(NIM_ADD).icon);  // the grey one
    CHECK(Lines(node.Menu(message)) == Words{L"(Offline, by your choice)", L"-", L"Open CyxWiz Node", L"Go online", L"-", L"Exit"});
    node.Type(L'g');
    CHECK(Until([&] { return node.Said("online") == 1; }));
}

TEST_CASE("Exit asks first, and again when somebody got the machine meanwhile", "[icon]") {
    Desktop desktop;
    Taskbar taskbar(desktop.own);
    Node node(desktop);
    REQUIRE(Until([&] { return taskbar.Count(NIM_ADD) == 1; }));
    const auto message = taskbar.Last(NIM_ADD).message;

    node.Menu(message);
    node.Type(L'e');
    SendMessageW(node.Question(), TDM_CLICK_BUTTON, IDCANCEL, 0);
    REQUIRE(Until([&] { return !node.Window(L"#32770"); }));
    CHECK(node.Said("exit") == 0);

    node.Menu(message);
    node.Type(L'e');
    const auto first = node.Question();
    std::ofstream(node.folder / "busy") << "";
    REQUIRE(Until([&] { return taskbar.Last(NIM_MODIFY).what == NIM_MODIFY; }));
    PostMessageW(first, TDM_CLICK_BUTTON, 100, 0);
    REQUIRE(Until([&] { return !IsWindow(first); }));
    const auto second = node.Question();
    CHECK(node.Said("exit") == 0);
    PostMessageW(second, TDM_CLICK_BUTTON, 100, 0);
    CHECK(node.EndsByItself());
    CHECK(node.Said("exit") == 1);
}

// A window that does not answer has Windows cut the node off, with somebody's job unsaved
TEST_CASE("The session ends while the menu or the question is open", "[icon][end]") {
    Desktop desktop;
    Taskbar taskbar(desktop.own);
    Node node(desktop);
    REQUIRE(Until([&] { return taskbar.Count(NIM_ADD) == 1; }));
    const auto message = taskbar.Last(NIM_ADD).message;
    SECTION("the menu") { node.Menu(message); }
    SECTION("the question") {
        node.Menu(message);
        node.Type(L'e');
        node.Question();
    }
    SECTION("a server that takes its time") {
        node.Menu(message);
        node.Type(L'g');
        REQUIRE(Until([&] { return node.Said("offline") == 1; }));
    }
    node.SessionEnds();
    CHECK(taskbar.Count(NIM_DELETE) == 1);
}

TEST_CASE("A node has one window", "[window]") {
    USEROBJECTFLAGS session{};
    GetUserObjectInformationW(GetProcessWindowStation(), UOI_FLAGS, &session, sizeof(session), nullptr);
    if (!(session.dwFlags & WSF_VISIBLE)) SKIP("Without a screen, as over SSH, Windows calls no window visible");
    Desktop desktop;
    const std::string address = "127.0.0.1:" + std::to_string(20000 + GetCurrentProcessId() % 20000);
    CHECK_FALSE(ShowNodeWindow(address));
    std::promise<bool> free;
    std::promise<HWND> there;
    std::promise<void> late;
    std::thread first([&, go = late.get_future()] {
        SetThreadDesktop(desktop.own);
        const NodeWindowPlace place(address);
        free.set_value(!place.Taken());
        go.wait();  // it needs a moment until its window is there
        const HWND window = CreateWindowW(L"STATIC", L"node", WS_OVERLAPPEDWINDOW, 0, 0, 100, 100, nullptr, nullptr, nullptr, nullptr);
        place.Has(window);
        ShowWindow(window, SW_MINIMIZE);
        there.set_value(window);
        for (MSG message; GetMessageW(&message, nullptr, 0, 0) > 0;) {
            if (message.message == WM_CLOSE) break;
            DispatchMessageW(&message);
        }
        DestroyWindow(window);
        std::this_thread::sleep_for(milliseconds(300));  // and to close
    });
    REQUIRE(free.get_future().get());
    auto second = std::async(std::launch::async, [&] {
        SetThreadDesktop(desktop.own);
        return NodeWindowPlace("localhost" + address.substr(address.find(':'))).Taken();
    });
    CHECK(second.wait_for(milliseconds(300)) == std::future_status::timeout);
    late.set_value();
    CHECK(second.get());
    const HWND window = there.get_future().get();
    CHECK(Until([&] { return !IsIconic(window); }));
    CHECK_FALSE(ShowNodeWindow("127.0.0.1:1"));  // of another node

    CloseNodeWindow(address);
    CHECK(Until([&] { return !ShowNodeWindow(address); }));
    CHECK_FALSE(NodeWindowPlace(address).Taken());  // after the first one's end
    first.join();
}

int main(int argc, char** argv) {
    if (const char* folder = std::getenv(kFolder)) return RunAsNode(folder);
    return Catch::Session().run(argc, argv);
}
