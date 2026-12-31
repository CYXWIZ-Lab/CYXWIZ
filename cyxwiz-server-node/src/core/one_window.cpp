#include "core/one_window.h"

#include "core/grpc_listen.h"

#include <algorithm>

#include <windows.h>

namespace cyxwiz::servernode::core {

namespace {

// "localhost:50054" and "127.0.0.1:50054" are one node
std::wstring NameOf(const std::string& node) {
    const std::string which = OnlyThisMachine(node) ? "here:" + std::to_string(PortOf(node)) : node;
    std::wstring name = L"CyxWiz node window " + std::wstring(which.begin(), which.end());
    std::replace(name.begin(), name.end(), L'\\', L'/');  // means a folder in such a name
    return name;
}

HWND Find(const std::string& node) {
    struct Search {
        std::wstring name;
        HWND found = nullptr;
    } search{NameOf(node)};
    EnumWindows(
        [](HWND window, LPARAM data) -> BOOL {
            auto& search = *reinterpret_cast<Search*>(data);
            if (!IsWindowVisible(window) || !GetPropW(window, search.name.c_str())) return TRUE;
            search.found = window;
            return FALSE;
        },
        reinterpret_cast<LPARAM>(&search));
    return search.found;
}

}  // namespace

bool ShowNodeWindow(const std::string& node) {
    const HWND window = Find(node);
    if (!window) return false;
    if (IsIconic(window)) ShowWindowAsync(window, SW_RESTORE);
    SetForegroundWindow(window);
    return true;
}

void CloseNodeWindow(const std::string& node) {
    if (const HWND window = Find(node)) PostMessageW(window, WM_CLOSE, 0, 0);
}

NodeWindowPlace::NodeWindowPlace(const std::string& node) : node_(node) {
    turn_ = CreateMutexW(nullptr, FALSE, (L"Local\\" + NameOf(node)).c_str());
    for (int i = 0; turn_ && i < 100; ++i) {
        taken_ = ShowNodeWindow(node);
        if (taken_) break;
        const DWORD turn = WaitForSingleObject(turn_, 100);
        if (turn == WAIT_OBJECT_0 || turn == WAIT_ABANDONED) return;
    }
    if (turn_) CloseHandle(turn_);
    turn_ = nullptr;
}

NodeWindowPlace::~NodeWindowPlace() {
    if (!turn_) return;
    ReleaseMutex(turn_);
    CloseHandle(turn_);
}

void NodeWindowPlace::Has(void* window) const { SetPropW(static_cast<HWND>(window), NameOf(node_).c_str(), window); }

}  // namespace cyxwiz::servernode::core
