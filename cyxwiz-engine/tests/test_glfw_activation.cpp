// Regression for TOFIX260.42. GLFW repairs missed Shift releases when it
// polls the active window. Only a window owned by this GLFW may be repaired.
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include <cstdio>

int main() {
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* local = glfwCreateWindow(64, 64, "Local", nullptr, nullptr);
    HWND other = CreateWindowExW(0, L"STATIC", L"Other", WS_POPUP, 0, 0, 64, 64,
                                 nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!local || !other) {
        std::fprintf(stderr, "Cannot create hidden test windows\n");
        glfwTerminate();
        return 1;
    }

    HWND hwnd = glfwGetWin32Window(local);
    // Model another instance without crossing process boundaries. Use a real,
    // live GLFW pointer so a mistaken lookup is observable without crashing.
    bool ok = SetPropW(other, L"GLFW", local) != 0;
    SetActiveWindow(other);
    glfwPollEvents();
    if (!ok || GetActiveWindow() != other || (GetKeyState(VK_LSHIFT) & 0x8000)) {
        std::fprintf(stderr, "Cannot establish the activation test state\n");
        ok = false;
    } else {
        // Queue a press only in our hidden window. The OS key stays up.
        SendMessageW(hwnd, WM_KEYDOWN, VK_SHIFT, 1 | (0x2a << 16));
        ok = glfwGetKey(local, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
        glfwPollEvents();
        if (!ok || GetActiveWindow() != other || glfwGetKey(local, GLFW_KEY_LEFT_SHIFT) != GLFW_PRESS) {
            std::fprintf(stderr, "Polling an unrelated window changed local key state\n");
            ok = false;
        }
        SetActiveWindow(hwnd);
        glfwPollEvents();
        if (GetActiveWindow() != hwnd || glfwGetKey(local, GLFW_KEY_LEFT_SHIFT) != GLFW_RELEASE) {
            std::fprintf(stderr, "Local modifier release recovery failed\n");
            ok = false;
        }
    }
    RemovePropW(other, L"GLFW");
    DestroyWindow(other);
    glfwDestroyWindow(local);
    glfwTerminate();
    if (ok) std::puts("GLFW activation isolation and local Shift recovery passed");
    return ok ? 0 : 1;
}
