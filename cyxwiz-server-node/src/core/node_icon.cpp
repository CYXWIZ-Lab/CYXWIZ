#include "core/node_icon.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#undef NOGDI  // for the icon and the question
#include <windows.h>
#include <windowsx.h>

#include <commctrl.h>
#include <shellapi.h>

#include <spdlog/spdlog.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// The question in the look of this Windows
#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' " \
                        "processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace cyxwiz::servernode::core {

IconNow IconOf(const NodeStatus& node) {
    IconNow now;
    now.hint = "CyxWiz Node: " + node.title;
    now.state = node.title;
    now.offline = OfflineChoice(node);
    now.quiet = node.state != NodeState::Online && node.state != NodeState::Training;
    return now;
}

namespace {

constexpr UINT kFromIcon = WM_APP + 1, kNews = WM_APP + 2, kEnd = WM_APP + 3;
constexpr UINT_PTR kOpen = 1, kChange = 2, kExit = 3;
constexpr int kAgreed = 100;
constexpr int kProgramIcon = 101;  // see cmake/CyxWizWindowsResources.cmake

std::wstring Wide(const std::string& text) {
    std::wstring wide(static_cast<std::size_t>(MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, wide.data(), static_cast<int>(wide.size()));
    wide.resize(wide.size() - 1);
    return wide;
}

HICON Greyed(HICON icon) {
    ICONINFO parts{};
    BITMAP look{};
    if (!GetIconInfo(icon, &parts) || !GetObjectW(parts.hbmColor, sizeof(look), &look)) return nullptr;
    BITMAPINFO format{};
    format.bmiHeader = {sizeof(BITMAPINFOHEADER), look.bmWidth, look.bmHeight, 1, 32, BI_RGB};
    std::vector<RGBQUAD> dots(static_cast<std::size_t>(look.bmWidth) * look.bmHeight);
    const HDC screen = GetDC(nullptr);
    GetDIBits(screen, parts.hbmColor, 0, look.bmHeight, dots.data(), &format, DIB_RGB_COLORS);
    for (auto& dot : dots) {
        dot.rgbRed = dot.rgbGreen = dot.rgbBlue =
            static_cast<BYTE>((dot.rgbRed * 30 + dot.rgbGreen * 59 + dot.rgbBlue * 11) / 100);
    }
    SetDIBits(screen, parts.hbmColor, 0, look.bmHeight, dots.data(), &format, DIB_RGB_COLORS);
    ReleaseDC(nullptr, screen);
    const HICON grey = CreateIconIndirect(&parts);
    DeleteObject(parts.hbmColor);
    DeleteObject(parts.hbmMask);
    return grey;
}

}  // namespace

// The window that Windows tells of clicks, on a thread of its own. Windows also asks it
// about the end of the session, while the menu or the question is open too, and a program
// that does not answer is cut off after 5 s: so nothing on this thread waits for the node.
struct NodeIcon::State {
    Choices choices;

    std::mutex mutex;  // what the node says, and what is still to do
    NodeStatus node;
    bool stops = false;
    std::deque<std::function<void()>> to_do;
    bool over = false;
    std::condition_variable work;
    std::atomic<bool> shown{false};

    // The window's thread only
    HWND window = nullptr, question = nullptr;
    HICON mark = nullptr, quiet = nullptr;
    UINT taskbar_created = 0;
    bool asking = false, told = false;
    IconNow said;

    std::thread window_thread, hands_thread;

    explicit State(Choices what) : choices(std::move(what)) {
        std::promise<void> there;
        const auto ready = there.get_future();
        window_thread = std::thread([this, there = std::move(there)]() mutable { Run(there); });
        ready.wait();
        hands_thread = std::thread([this] { Work(); });
    }

    ~State() {
        if (window) PostMessageW(window, kEnd, 0, 0);
        window_thread.join();
        {
            std::lock_guard<std::mutex> lock(mutex);
            over = true;
        }
        work.notify_one();
        hands_thread.join();
    }

    void Run(std::promise<void>& there) {
        // Sharp on a screen with larger text
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        const HINSTANCE program = GetModuleHandleW(nullptr);
        const int size = GetSystemMetricsForDpi(SM_CXSMICON, GetDpiForSystem());
        mark = static_cast<HICON>(LoadImageW(program, MAKEINTRESOURCEW(kProgramIcon), IMAGE_ICON, size, size, LR_DEFAULTCOLOR));
        quiet = Greyed(mark);
        taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");

        WNDCLASSEXW kind{};
        kind.cbSize = sizeof(kind);
        kind.lpfnWndProc = [](HWND window, UINT message, WPARAM w, LPARAM l) -> LRESULT {
            auto* state = reinterpret_cast<State*>(GetWindowLongPtrW(window, GWLP_USERDATA));
            return state ? state->Answer(window, message, w, l) : DefWindowProcW(window, message, w, l);
        };
        kind.hInstance = program;
        kind.lpszClassName = L"CyxWizServerNodeIcon";
        RegisterClassExW(&kind);
        // Never shown. A message-only window would not hear that the taskbar is there again
        window = CreateWindowExW(0, kind.lpszClassName, L"CyxWiz Node", WS_OVERLAPPED, 0, 0, 0, 0, nullptr, nullptr, program, nullptr);
        const HWND own = window;
        if (own) {
            ChangeWindowMessageFilterEx(own, taskbar_created, MSGFLT_ALLOW, nullptr);  // of a node that runs as administrator
            SetWindowLongPtrW(own, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
        }
        there.set_value();
        if (!own) return;
        for (MSG message; GetMessageW(&message, nullptr, 0, 0) > 0;) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        NOTIFYICONDATAW gone = Icon();
        Shell_NotifyIconW(NIM_DELETE, &gone);  // also when not `shown`: see Put
        DestroyWindow(own);
        DestroyIcon(mark);
        DestroyIcon(quiet);
    }

    LRESULT Answer(HWND own, UINT message, WPARAM w, LPARAM l) {
        if (message == taskbar_created) {
            shown = false;
            Put();
            return 0;
        }
        switch (message) {
            case kNews:
                Put();
                return 0;
            case kFromIcon:
                if (LOWORD(l) == NIN_SELECT || LOWORD(l) == NIN_KEYSELECT) {
                    SetForegroundWindow(own);  // so that the node may bring its window to the front
                    Do(choices.open_window);
                }
                if (LOWORD(l) == WM_CONTEXTMENU) Menu({GET_X_LPARAM(w), GET_Y_LPARAM(w)});
                return 0;
            case kEnd:
                EndMenu();
                if (question) SendMessageW(question, TDM_CLICK_BUTTON, IDCANCEL, 0);
                PostQuitMessage(0);
                return 0;
        }
        return DefWindowProcW(own, message, w, l);
    }

    std::pair<IconNow, bool> Now() {
        std::lock_guard<std::mutex> lock(mutex);
        auto now = IconOf(node);
        if (stops) {
            now.state = "The node stops";
            now.hint = "CyxWiz Node: " + now.state;
        }
        return {now, stops};
    }

    NOTIFYICONDATAW Icon() const {
        NOTIFYICONDATAW icon{};
        icon.cbSize = sizeof(icon);
        icon.hWnd = window;
        icon.uID = 1;
        icon.uVersion = NOTIFYICON_VERSION_4;
        return icon;
    }

    void Put() {
        const auto now = Now().first;
        if (shown && now == said) return;
        said = now;
        auto icon = Icon();
        icon.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP;
        icon.uCallbackMessage = kFromIcon;
        icon.hIcon = now.quiet && quiet ? quiet : mark;
        wcsncpy_s(icon.szTip, Wide(now.hint).c_str(), _TRUNCATE);
        const auto done = [&](DWORD what) { return Shell_NotifyIconW(what, &icon) != FALSE; };
        // A busy taskbar does what it was asked and answers too late, which counts as no:
        // the icon can be there although it was not said
        shown = (shown && done(NIM_MODIFY)) || ((done(NIM_ADD) || done(NIM_MODIFY)) && done(NIM_SETVERSION));
        // No taskbar, or it is away: the next news tries again
        if (!shown && !std::exchange(told, true)) spdlog::debug("There is no taskbar here, so this node has no icon");
    }

    void Menu(POINT at) {
        if (asking) {
            SetForegroundWindow(question);
            return;
        }
        const auto [now, stopping] = Now();
        const HMENU menu = CreatePopupMenu();
        const auto line = [menu](UINT_PTR what, const std::string& text, UINT flags = 0) {
            AppendMenuW(menu, MF_STRING | flags, what, Wide(text).c_str());
        };
        line(0, now.state, MF_GRAYED);
        if (!stopping) {
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            if (choices.open_window) {
                line(kOpen, "Open CyxWiz Node");
                SetMenuDefaultItem(menu, kOpen, FALSE);  // what a click does
            }
            if (now.offline) line(kChange, OfflineLabel(*now.offline));
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            line(kExit, "Exit");
        }
        SetForegroundWindow(window);  // else it stays open when its user clicks elsewhere
        const auto chosen = TrackPopupMenuEx(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON, at.x, at.y,
                                             window, nullptr);
        PostMessageW(window, WM_NULL, 0, 0);
        DestroyMenu(menu);
        if (chosen == kOpen) Do(choices.open_window);
        if (chosen == kChange) Do([this, offline = *now.offline] { choices.go_offline(offline); });
        if (chosen == kExit) Exit();
    }

    // Asked again when somebody got the machine while the question was open
    void Exit() {
        asking = true;
        for (std::string agreed;;) {
            NodeStatus now;
            {
                std::lock_guard<std::mutex> lock(mutex);
                now = node;
            }
            const auto words = choices.before_exit(now);
            if (words == agreed) {
                Do(choices.exit);
                break;
            }
            if (!Agrees(words, now.state == NodeState::Training)) break;
            agreed = words;
        }
        asking = false;
    }

    bool Agrees(const std::string& words, bool danger) {
        const auto text = Wide(words);
        const TASKDIALOG_BUTTON exit{kAgreed, L"Exit"};
        TASKDIALOGCONFIG ask{};
        ask.cbSize = sizeof(ask);
        ask.hInstance = GetModuleHandleW(nullptr);
        ask.pszWindowTitle = L"CyxWiz Node";
        ask.pszMainInstruction = L"Exit CyxWiz Node?";
        ask.pszContent = text.c_str();
        if (danger) ask.pszMainIcon = TD_WARNING_ICON;
        ask.pButtons = &exit;
        ask.cButtons = 1;
        ask.dwCommonButtons = TDCBF_CANCEL_BUTTON;
        ask.nDefaultButton = danger ? IDCANCEL : kAgreed;
        ask.lpCallbackData = reinterpret_cast<LONG_PTR>(this);
        ask.pfCallback = [](HWND box, UINT what, WPARAM, LPARAM, LONG_PTR data) -> HRESULT {
            auto* state = reinterpret_cast<State*>(data);
            if (what == TDN_CREATED) {
                state->question = box;
                SendMessageW(box, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(state->mark));
                SetForegroundWindow(box);
            }
            if (what == TDN_DESTROYED) state->question = nullptr;
            return S_OK;
        };
        // Looked up here: a Windows without it still has its node
        using Ask = HRESULT(WINAPI*)(const TASKDIALOGCONFIG*, int*, int*, BOOL*);
        const auto show = reinterpret_cast<Ask>(
            reinterpret_cast<void*>(GetProcAddress(LoadLibraryW(L"comctl32.dll"), "TaskDialogIndirect")));
        int answer = 0;
        if (show && SUCCEEDED(show(&ask, &answer, nullptr, nullptr))) return answer == kAgreed;
        return MessageBoxW(nullptr, (std::wstring(ask.pszMainInstruction) + L"\n\n" + text).c_str(), ask.pszWindowTitle,
                           MB_OKCANCEL | MB_SETFOREGROUND | (danger ? MB_ICONWARNING | MB_DEFBUTTON2 : 0)) == IDOK;
    }

    void Do(std::function<void()> what) {
        if (!what) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            to_do.push_back(std::move(what));
        }
        work.notify_one();
    }

    void Work() {
        for (std::unique_lock<std::mutex> lock(mutex);;) {
            work.wait(lock, [this] { return over || !to_do.empty(); });
            if (over) return;
            const auto what = std::move(to_do.front());
            to_do.pop_front();
            lock.unlock();
            try {
                what();
            } catch (const std::exception& e) {
                spdlog::warn("What was chosen at the node's icon did not work: {}", e.what());
            }
            lock.lock();
        }
    }
};

NodeIcon::NodeIcon(Choices choices) : state_(std::make_unique<State>(std::move(choices))) {}
NodeIcon::~NodeIcon() = default;

void NodeIcon::Show(const NodeStatus& node) {
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->node = node;
    }
    if (state_->window) PostMessageW(state_->window, kNews, 0, 0);
}

void NodeIcon::NodeStops() {
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->stops = true;
    }
    if (state_->window) PostMessageW(state_->window, kNews, 0, 0);
}

bool NodeIcon::Shown() const { return state_->shown; }

}  // namespace cyxwiz::servernode::core
