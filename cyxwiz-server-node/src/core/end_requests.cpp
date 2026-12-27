#include "core/end_requests.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <thread>
#else
#include <csignal>
#endif

namespace cyxwiz::servernode::core {

namespace {

void (*g_end)() = nullptr;

#ifdef _WIN32

std::string (*g_unsaved)() = nullptr;

// Windows ends the program when its handler returns; the end of main ends the wait
void WaitForTheEnd() { Sleep(INFINITE); }

BOOL WINAPI OnConsole(DWORD event) {
    static std::atomic<bool> asked{false};
    switch (event) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
            if (asked.exchange(true)) return FALSE;  // pressed again: at once
            g_end();
            return TRUE;
        case CTRL_CLOSE_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            g_end();
            WaitForTheEnd();
            return TRUE;
        case CTRL_LOGOFF_EVENT:
            return TRUE;  // of anybody, for a node without a desktop: it goes on. The own user's: OnWindow
        default:
            return FALSE;
    }
}

// A program with user32 in it hears of the end of the session through a window only
LRESULT CALLBACK OnWindow(HWND window, UINT message, WPARAM w, LPARAM l) {
    if (message == WM_QUERYENDSESSION) {
        // Another program can still say no: nothing ends yet
        const std::string unsaved = g_unsaved();
        if (!unsaved.empty()) ShutdownBlockReasonCreate(window, std::wstring(unsaved.begin(), unsaved.end()).c_str());
        return TRUE;
    }
    if (message == WM_ENDSESSION) {
        if (w) {
            g_end();
            WaitForTheEnd();
        }
        ShutdownBlockReasonDestroy(window);
        return 0;
    }
    return DefWindowProcW(window, message, w, l);
}

void WatchTheSession() {
    WNDCLASSEXW window{};
    window.cbSize = sizeof(window);
    window.lpfnWndProc = OnWindow;
    window.hInstance = GetModuleHandleW(nullptr);
    window.lpszClassName = L"CyxWizServerNodeSession";
    RegisterClassExW(&window);
    // Never shown. A message-only window would not hear of it.
    if (!CreateWindowExW(0, window.lpszClassName, L"CyxWiz Server Node", WS_OVERLAPPED, 0, 0, 0, 0, nullptr, nullptr,
                         window.hInstance, nullptr)) {
        return;
    }
    for (MSG message; GetMessageW(&message, nullptr, 0, 0) > 0;) DispatchMessageW(&message);
}

#else

void OnSignal(int) { g_end(); }

#endif

}  // namespace

void ListenForEnd(void (*end)(), [[maybe_unused]] std::string (*unsaved)()) {
    g_end = end;
#ifdef _WIN32
    g_unsaved = unsaved;
    SetConsoleCtrlHandler(OnConsole, TRUE);
    std::thread(WatchTheSession).detach();
#else
    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);
    // The terminal closes; with nohup the node is meant to go on
    if (std::signal(SIGHUP, OnSignal) == SIG_IGN) std::signal(SIGHUP, SIG_IGN);
    // Whoever read its output is gone with the terminal: no reason to end before the jobs have saved
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

}  // namespace cyxwiz::servernode::core
