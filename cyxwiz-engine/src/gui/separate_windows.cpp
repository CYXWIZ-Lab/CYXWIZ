#include "separate_windows.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <spdlog/spdlog.h>

#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// How it works: with ImGuiConfigFlags_ViewportsEnable, ImGui gives a floating
// window a window of its own as soon as it is no longer fully inside the main
// window ("late create" in Begin), and merges it back when it is dragged
// fully over the main window again. The windows that may leave say so with a
// window class; the hook below keeps every other floating window fully
// inside the main window, so ImGui never creates one for them. A window that
// left keeps ImGuiViewportFlags_NoAutoMerge until it is docked again, so it
// does not fall back inside when it happens to overlap the main window.

namespace gui {
namespace {

const ImGuiID kMayLeaveClass = ImHashStr("cyxwiz.window.may_leave");
// The windows the Engine places itself (sidebar, status bar) and overlays
// that go with their owner: they never leave, whatever the setting.
const ImGuiID kStaysClass = ImHashStr("cyxwiz.window.stays");

bool g_every = false;  // Preferences: every movable window may leave
std::unordered_set<ImGuiID> g_marked;  // windows this file gave the outside class (cleared when back)
std::unordered_set<ImGuiID> g_seen;    // windows already looked at this session (their saved place)

ImGuiID g_main_dockspace = 0;
ImGuiID g_focused = 0;                               // the window that had the focus last (not a popup)
std::unordered_set<ImGuiID> g_leaving;               // asked to move out; takes a window of its own at its next Begin
std::unordered_map<ImGuiID, ImGuiID> g_home;         // last dock node inside the main window, per window
struct Pending { ImGuiID window; bool out; };
std::vector<Pending> g_pending;                      // commands, run at the start of the next frame
struct FrontRequest { std::string name; int frames = 0; };
FrontRequest g_front;                                // the latest BringToFront (empty name: none)
constexpr int kFrontFrames = 30;                     // a window that does not come forward by then is let go

// A window the setting lets leave: a movable top-level window that asked
// nothing (no class): not a popup, menu, tooltip, child, dock host or bar.
bool EveryEligible(const ImGuiWindow* w) {
    // NoDocking: Dock back could not bring it in again (a preview window).
    constexpr ImGuiWindowFlags kNever = ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_ChildMenu |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_DockNodeHost |
                                       ImGuiWindowFlags_NoDocking;
    // A docked window is flagged a child of its dock host: it is a panel all the same.
    const bool child = (w->Flags & ImGuiWindowFlags_ChildWindow) && !w->DockIsActive;
    return w->WindowClass.ClassId == 0 && !child && !(w->Flags & kNever);
}

bool MayLeave(const ImGuiWindow* w) {
    return w->WindowClass.ClassId == kMayLeaveClass || (g_every && EveryEligible(w));
}

// A dock node (or tree) may leave when every window in it may.
bool NodeMayLeave(const ImGuiDockNode* node) {
    if (!node) return true;
    if (node->IsLeafNode()) {
        for (ImGuiWindow* w : node->Windows)
            if (!MayLeave(w)) return false;
        return true;
    }
    return NodeMayLeave(node->ChildNodes[0]) && NodeMayLeave(node->ChildNodes[1]);
}

bool InMainWindow(const ImGuiWindow* w) { return w->Viewport == ImGui::GetMainViewport(); }

void Undock(ImGuiContext& g, ImGuiWindow* w) {
    if (w->DockNode || w->DockId) ImGui::DockContextProcessUndockWindow(&g, w, true);
}

// The window has the focus and, docked, its tab shows.
bool InFront(const ImGuiContext& g, const ImGuiWindow* w) {
    if (!g.NavWindow || g.NavWindow->RootWindow != w) return false;
    return !w->DockIsActive || w->DockTabIsVisible;
}

// Start of the frame: the latest BringToFront. FocusWindow also selects a
// docked window's tab (the dock node follows the focused window). It is
// asked again until the window is in front: a window opened this frame
// exists only after its first Begin, and in the first frames a dock node
// selects the tab saved in imgui.ini. A window of its own is a window of the
// operating system, which ImGui's focus does not raise: once the main window
// was clicked it stayed behind it, so the platform focus raises it too.
void RunFront(ImGuiContext& g) {
    if (g_front.name.empty()) return;
    ImGuiWindow* w = ImGui::FindWindowByName(g_front.name.c_str());
    // Folded to its title bar it shows nothing, focused or not.
    if (w && w->Collapsed) ImGui::SetWindowCollapsed(w, false);
    // A minimized panel can still own ImGui focus. GLFW focus alone won't
    // restore it, and restoring an already maximized window would shrink it.
    ImGuiViewportP* viewport = w ? w->Viewport : nullptr;
    const bool detached = viewport && viewport != ImGui::GetMainViewport() && viewport->PlatformWindowCreated;
    auto* window = detached ? static_cast<GLFWwindow*>(viewport->PlatformHandle) : nullptr;
    const auto& platform = ImGui::GetPlatformIO();
    const bool minimized = window && platform.Platform_GetWindowMinimized &&
                           platform.Platform_GetWindowMinimized(viewport);
    const bool native_focus = !detached || !platform.Platform_GetWindowFocus ||
                              platform.Platform_GetWindowFocus(viewport);
    if (w && !minimized && native_focus && InFront(g, w)) {
        g_front = {};
        return;
    }
    if (++g_front.frames > kFrontFrames) {
        spdlog::debug("Window '{}' did not come to the front ({} has the focus{})", g_front.name,
                      g.NavWindow ? g.NavWindow->Name : "no window",
                      w && w->DockIsActive && !w->DockTabIsVisible ? ", its tab is hidden" : "");
        g_front = {};
        return;
    }
    if (!w) return;
    if (minimized) glfwRestoreWindow(window);
    ImGui::FocusWindow(w);
    if (detached && !native_focus && platform.Platform_SetWindowFocus)
        platform.Platform_SetWindowFocus(viewport);
}

// A leaf of the main dock space's tree (not a floating node of its own).
bool InMainDockSpace(ImGuiDockNode* node) {
    return node && g_main_dockspace && node->IsLeafNode() && ImGui::DockNodeGetRootNode(node)->ID == g_main_dockspace;
}

ImGuiDockNode* FirstShownLeaf(ImGuiDockNode* node) {
    if (!node) return nullptr;
    if (node->IsLeafNode()) return node->IsVisible && node->Size.x > 0.0f && node->Size.y > 0.0f ? node : nullptr;
    if (ImGuiDockNode* found = FirstShownLeaf(node->ChildNodes[0])) return found;
    return FirstShownLeaf(node->ChildNodes[1]);
}

// Where a window goes back to when its own place is gone.
ImGuiID VisibleSlot() {
    if (!g_main_dockspace) return 0;
    ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode(g_main_dockspace);
    if (central && central->IsVisible && central->Size.x > 0.0f && central->Size.y > 0.0f) return central->ID;
    if (ImGuiDockNode* leaf = FirstShownLeaf(ImGui::DockBuilderGetNode(g_main_dockspace))) return leaf->ID;
    return g_main_dockspace;
}

// Start of the frame: the commands asked for during the last one, while no
// window is between Begin and End.
void RunPending(ImGuiContext* ctx, ImGuiContextHook*) {
    ImGuiContext& g = *ctx;
    RunFront(g);
    // A window the setting let out, seen for the first time this session:
    // outside again when the last session left it outside (its saved
    // viewport). Its first frame put it inside before any hook saw it.
    for (ImGuiWindow* w : g.Windows) {
        if (!g_seen.insert(w->ID).second || !g_every || !EveryEligible(w)) continue;
        const ImGuiWindowSettings* saved = ImGui::FindWindowSettingsByID(w->ID);
        if (saved && saved->ViewportId != 0 && saved->ViewportId != g.Viewports[0]->ID) g_leaving.insert(w->ID);
    }
    for (const Pending& p : g_pending) {
        ImGuiWindow* w = ImGui::FindWindowByID(p.window);
        if (!w) continue;
        if (p.out) {
            if (w->DockId && InMainWindow(w)) g_home[w->ID] = w->DockId;
            // The window lifts off where it is, at the size it had.
            const ImVec2 pos = w->Pos, size = w->Size;
            Undock(g, w);
            ImGui::SetWindowPos(w, pos, ImGuiCond_Always);
            ImGui::SetWindowSize(w, size, ImGuiCond_Always);
            g_leaving.insert(w->ID);
            ImGui::FocusWindow(w);
            spdlog::info("Window '{}' moves to a window of its own", w->Name);
        } else {
            g_leaving.erase(w->ID);
            // Its last place when that is still a leaf of the main dock space;
            // else the central area when it shows, else the first slot that
            // shows. A window alone in its place takes that place out with it
            // (the place becomes its floating node), and the dock space's root
            // is a split node: docked there, the window was not shown.
            ImGuiID target = 0;
            if (auto it = g_home.find(w->ID); it != g_home.end())
                if (ImGuiDockNode* home = ImGui::DockContextFindNodeByID(&g, it->second); InMainDockSpace(home))
                    target = home->ID;
            if (!target) target = VisibleSlot();
            if (!target) {
                spdlog::warn("Window '{}': no dock space to return to", w->Name);
                continue;
            }
            ImGui::SetWindowDock(w, target, ImGuiCond_Always);
            ImGui::FocusWindow(w);
            spdlog::info("Window '{}' docks back into the main window", w->Name);
        }
    }
    g_pending.clear();
}

// End of NewFrame: every floating window that may not leave is kept fully
// inside the main window (ImGui only creates a window of its own for one
// that is not). Also notes where the windows that may leave are docked.
void KeepInside(ImGuiContext* ctx, ImGuiContextHook*) {
    ImGuiContext& g = *ctx;
    // The focused window, remembered here because opening a menu moves the
    // focus to the menu itself: the panel behind the focused child (a docked
    // panel is a child of its dock host, so the climb stops there), unless a
    // popup or menu has it.
    if (ImGuiWindow* nav = g.NavWindow) {
        bool popup = false;
        for (ImGuiWindow* w = nav; w; w = (w->Flags & ImGuiWindowFlags_ChildWindow) && !w->DockIsActive ? w->ParentWindow : nullptr) {
            if (w->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_ChildMenu | ImGuiWindowFlags_Tooltip)) popup = true;
            nav = w;
        }
        if (!popup && !(nav->Flags & ImGuiWindowFlags_DockNodeHost)) g_focused = nav->ID;
    }
    ImGuiViewportP* main = g.Viewports[0];
    const ImRect main_rect = main->GetMainRect();
    for (ImGuiWindow* w : g.Windows) {
        if (EveryEligible(w)) {
            // What NextWindowMayLeave asks of a big window, kept on the window
            // here (these never call it): once outside, its own window until it
            // is docked again, with the tab strip under the OS title bar.
            const bool outside = g_every && ((w->WasActive && !InMainWindow(w)) || g_leaving.count(w->ID));
            if (w->WasActive && !InMainWindow(w)) g_leaving.erase(w->ID);
            if (outside) {
                w->WindowClass.ViewportFlagsOverrideSet |= ImGuiViewportFlags_NoAutoMerge;
                w->WindowClass.DockingAlwaysTabBar = true;
                g_marked.insert(w->ID);
            } else if (g_marked.erase(w->ID)) {
                w->WindowClass.ViewportFlagsOverrideSet &= ~ImGuiViewportFlags_NoAutoMerge;
                w->WindowClass.DockingAlwaysTabBar = false;
            }
        }
        if (!w->WasActive) continue;
        if (w->Flags & (ImGuiWindowFlags_ChildWindow | ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_ChildMenu))
            continue;
        if (MayLeave(w)) {
            if (w->DockId && InMainWindow(w) && (w->DockIsActive || w->DockNode)) g_home[w->ID] = w->DockId;
            continue;
        }
        if (w->DockIsActive) continue;  // follows its host
        if (!InMainWindow(w) && !w->ViewportOwned) continue;  // placed in another window's viewport on purpose (NextWindowFollowsCurrent)
        if (w->DockNodeAsHost ? NodeMayLeave(w->DockNodeAsHost) : false) continue;
        const ImVec2 size(ImMin(w->Size.x, main->Size.x), ImMin(w->Size.y, main->Size.y));
        const ImVec2 pos(ImClamp(w->Pos.x, main_rect.Min.x, main_rect.Max.x - size.x),
                         ImClamp(w->Pos.y, main_rect.Min.y, main_rect.Max.y - size.y));
        if (size.x != w->Size.x || size.y != w->Size.y) ImGui::SetWindowSize(w, size, ImGuiCond_Always);
        if (pos.x != w->Pos.x || pos.y != w->Pos.y) ImGui::SetWindowPos(w, pos, ImGuiCond_Always);
    }
}

// The platform backend's title setter; ours strips the tab's icon glyphs
// (private-use code points, which the OS title bar cannot draw) and names
// the Engine.
void (*g_backend_set_title)(ImGuiViewport*, const char*) = nullptr;

void SetTitle(ImGuiViewport* vp, const char* name) { g_backend_set_title(vp, SeparateWindowTitle(name).c_str()); }

}  // namespace

std::string SeparateWindowTitle(const char* name) {
    std::string title;
    const char* p = name;
    const char* end = name + strlen(name);
    while (p < end) {
        unsigned int c = 0;
        const int n = ImTextCharFromUtf8(&c, p, end);
        if (n <= 0) break;
        const bool icon = (c >= 0xE000 && c <= 0xF8FF) || c >= 0xF0000;
        if (!icon) title.append(p, static_cast<size_t>(n));
        p += n;
    }
    const size_t first = title.find_first_not_of(' ');
    title = first == std::string::npos ? std::string() : title.substr(first);
    // The window's name first, as documents name their windows; the main
    // window is the one that starts with the Engine's name.
    return title + " - CyxWiz Engine";
}

void QueuePressViewport(void* platform_handle) {
    ImGuiIO& io = ImGui::GetIO();
    if (!platform_handle || !(io.BackendFlags & ImGuiBackendFlags_HasMouseHoveredViewport)) return;
    ImGuiViewport* viewport = ImGui::FindViewportByPlatformHandle(platform_handle);
    if (viewport && !(viewport->Flags & ImGuiViewportFlags_NoInputs))
        io.AddMouseViewportEvent(viewport->ID);
}

bool SeparateWindowFocused() {
    const auto& platform = ImGui::GetPlatformIO();
    if (!platform.Platform_GetWindowFocus) return false;
    for (ImGuiViewport* viewport : platform.Viewports) {
        if (viewport != ImGui::GetMainViewport() && viewport->PlatformHandle &&
            platform.Platform_GetWindowFocus(viewport)) return true;
    }
    return false;
}

void BringToFront(const std::string& name) {
    g_front = {name, 0};
}

void InstallSeparateWindows() {
    g_seen.clear();
    g_marked.clear();
    g_leaving.clear();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    io.ConfigViewportsNoDecoration = false;  // a window of its own has the OS title bar and borders
    ImGuiContext& g = *GImGui;
    ImGuiContextHook pre;
    pre.Type = ImGuiContextHookType_NewFramePre;
    pre.Callback = RunPending;
    ImGui::AddContextHook(&g, &pre);
    ImGuiContextHook post;
    post.Type = ImGuiContextHookType_NewFramePost;
    post.Callback = KeepInside;
    ImGui::AddContextHook(&g, &post);
}

void NameSeparateWindows() {
    ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
    if (!pio.Platform_SetWindowTitle || pio.Platform_SetWindowTitle == SetTitle) return;
    g_backend_set_title = pio.Platform_SetWindowTitle;
    pio.Platform_SetWindowTitle = SetTitle;
}

void NextWindowMayLeave(const char* name) {
    ImGuiWindowClass cls;
    cls.ClassId = kMayLeaveClass;
    cls.DockingAllowUnclassed = true;
    ImGuiWindow* w = ImGui::FindWindowByName(name);
    bool outside = false;
    if (w) {
        outside = w->WasActive && !InMainWindow(w);
        if (outside) g_leaving.erase(w->ID);
        outside = outside || g_leaving.count(w->ID);
    } else if (const ImGuiWindowSettings* saved = ImGui::FindWindowSettingsByID(ImHashStr(name))) {
        // Not shown yet this session: outside when the layout left it there,
        // so it does not fall back inside on its first frame.
        outside = saved->ViewportId != 0 && saved->ViewportId != ImGui::GetMainViewport()->ID;
    }
    if (outside) {
        // Outside: its own window until it is docked again, and a tab strip
        // under the OS title bar instead of a second title bar.
        cls.ViewportFlagsOverrideSet |= ImGuiViewportFlags_NoAutoMerge;
        cls.DockingAlwaysTabBar = true;
    }
    ImGui::SetNextWindowClass(&cls);
}

namespace {
void NextWindowStays() {
    ImGuiWindowClass cls;
    cls.ClassId = kStaysClass;
    cls.DockingAllowUnclassed = true;
    ImGui::SetNextWindowClass(&cls);
}
}  // namespace

void NextWindowStaysInMain() {
    NextWindowStays();
    ImGui::SetNextWindowViewport(ImGui::GetMainViewport()->ID);
}

void NextWindowFollowsCurrent() {
    NextWindowStays();
    ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
}

namespace {
std::vector<ImVec2> g_overlay_cursors;  // the owners' cursors, one per open overlay
}  // namespace

bool BeginCanvasOverlay(const char* id, float x, float y, float width, float height, int window_flags, bool padding,
                        bool border) {
    g_overlay_cursors.push_back(ImGui::GetCursorScreenPos());
    ImGui::SetCursorScreenPos(ImVec2(x, y));
    ImGuiChildFlags child_flags = ImGuiChildFlags_None;
    if (padding) child_flags |= ImGuiChildFlags_AlwaysUseWindowPadding;
    if (border) child_flags |= ImGuiChildFlags_Borders;
    if (width <= 0.0f) child_flags |= ImGuiChildFlags_AutoResizeX;
    if (height <= 0.0f) child_flags |= ImGuiChildFlags_AutoResizeY;
    return ImGui::BeginChild(id, ImVec2(width, height), child_flags, window_flags);
}

void EndCanvasOverlay() {
    ImGui::EndChild();
    if (g_overlay_cursors.empty()) return;
    ImGui::SetCursorScreenPos(g_overlay_cursors.back());
    g_overlay_cursors.pop_back();
}

void SetMainDockSpace(unsigned int dockspace_id) { g_main_dockspace = dockspace_id; }

bool WindowIsOutside(const char* name) {
    const ImGuiWindow* w = ImGui::FindWindowByName(name);
    return w && w->WasActive && !InMainWindow(w);
}

bool WindowMayLeave(const char* name) {
    const ImGuiWindow* w = ImGui::FindWindowByName(name);
    return w && MayLeave(w);
}

std::string FocusedWindowName() {
    const ImGuiWindow* w = g_focused ? ImGui::FindWindowByID(g_focused) : nullptr;
    return w && w->WasActive ? std::string(w->Name) : std::string();
}

void MoveWindowOut(const char* name) {
    if (const ImGuiWindow* w = ImGui::FindWindowByName(name)) g_pending.push_back({w->ID, true});
}

void MoveWindowBack(const char* name) {
    if (const ImGuiWindow* w = ImGui::FindWindowByName(name)) g_pending.push_back({w->ID, false});
}

void MoveAllWindowsBack() {
    ImGuiContext& g = *GImGui;
    for (ImGuiWindow* w : g.Windows)
        if (MayLeave(w) && w->WasActive && !InMainWindow(w)) g_pending.push_back({w->ID, false});
}

void TabMenu(const char* name, bool* open) {
    // After Begin, the "item" is the window's tab or title bar.
    if (!ImGui::BeginPopupContextItem("##window_home")) return;
    const bool outside = WindowIsOutside(name);
    if (ImGui::MenuItem("Move to its own window", nullptr, false, !outside)) MoveWindowOut(name);
    if (ImGui::MenuItem("Dock back into the main window", nullptr, false, outside)) MoveWindowBack(name);
    if (open) {
        ImGui::Separator();
        if (ImGui::MenuItem("Close")) *open = false;
    }
    ImGui::EndPopup();
}

void SetEveryWindowMayLeave(bool every) {
    if (g_every == every) return;
    g_every = every;
    if (!every && GImGui) {
        // Off: the windows only the setting let out come back to their place.
        for (ImGuiWindow* w : GImGui->Windows) {
            if (!w->WasActive || InMainWindow(w)) continue;
            // A restored tab belongs to a floating dock host. Use its dock
            // membership even if the tab itself is no longer movable.
            const bool outside_tab = w->WindowClass.ClassId == 0 && w->DockNode &&
                                     !ImGui::DockNodeGetRootNode(w->DockNode)->IsDockSpace();
            if (outside_tab || EveryEligible(w)) g_pending.push_back({w->ID, false});
        }
    }
    spdlog::info("{} may have a window of its own", every ? "Every window" : "Only the big windows");
}

bool EveryWindowMayLeave() { return g_every; }

void WindowMenus() {
    static std::string target;  // the window the menu is for
    ImGuiContext& g = *GImGui;
    if (g_every && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
        for (ImGuiWindow* w : g.Windows) {
            if (!w->WasActive || !EveryEligible(w)) continue;
            // Its tab when docked, its title bar when floating.
            ImRect rect;
            if (w->DockIsActive) {
                if (!w->DockNode || w->DockNode->IsHiddenTabBar() || !w->DockNode->IsVisible) continue;
                rect = w->DC.DockTabItemRect;
            }
            else if (!(w->Flags & ImGuiWindowFlags_NoTitleBar)) rect = w->TitleBarRect();
            if (rect.GetWidth() <= 0.0f || !ImGui::IsMouseHoveringRect(rect.Min, rect.Max, false)) continue;
            if (!g.HoveredWindow || g.HoveredWindow->RootWindowDockTree != w->RootWindowDockTree) continue;
            target = w->Name;
            ImGui::OpenPopup("##window_home_any");
            break;
        }
    }
    if (!ImGui::BeginPopup("##window_home_any")) return;
    const bool outside = WindowIsOutside(target.c_str());
    if (ImGui::MenuItem("Move to its own window", nullptr, false, !outside)) MoveWindowOut(target.c_str());
    if (ImGui::MenuItem("Dock back into the main window", nullptr, false, outside)) MoveWindowBack(target.c_str());
    ImGui::EndPopup();
}

}  // namespace gui
