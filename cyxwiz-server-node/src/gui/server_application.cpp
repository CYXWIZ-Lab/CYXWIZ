#include "gui/server_application.h"

#include "core/one_window.h"
#include "core/path_text.h"
#include "gui/look.h"
#include "gui/server_main_window.h"
#include "gui/texture.h"
#include "gui/ui_watchdog.h"
#include "gui/window_frame.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#endif
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <spdlog/spdlog.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_WINDOWS_UTF8  // file names are UTF-8 (FindResourceFile)
#include <stb_image.h>

#include <algorithm>
#include <utility>

namespace cyxwiz::servernode::gui {

namespace {

constexpr int kWidth = 1280, kHeight = 800, kLeastWidth = 720, kLeastHeight = 480;
// Between two frames at rest, in seconds: with the window in front, and with another one there
constexpr double kInFront = 1.0, kBehind = 5.0;

void SetIcon(GLFWwindow* window) {
#ifdef __APPLE__
    (void)window;  // macOS shows the application bundle's
#else
    const std::string file = FindResourceFile("node_mark.png");
    GLFWimage image;
    int channels = 0;
    image.pixels = file.empty() ? nullptr : stbi_load(file.c_str(), &image.width, &image.height, &channels, 4);
    if (!image.pixels) {
        spdlog::warn("The window's icon, node_mark.png, is not beside the program or in ./resources");
        return;
    }
    glfwSetWindowIcon(window, 1, &image);
    stbi_image_free(image.pixels);
#endif
}

}  // namespace

ServerApplication::ServerApplication(ipc::NodeWatch::Start node)
    : start_(std::move(node)), settings_(core::ReadWindowSettings(core::WindowSettingsFile())) {}

bool ServerApplication::Open() {
    glfwSetErrorCallback([](int error, const char* text) { spdlog::error("GLFW error {}: {}", error, text); });
    if (!glfwInit()) return false;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);  // until it has its place and its first frame
    window_ = glfwCreateWindow(kWidth, kHeight, "CyxWiz Node", nullptr, nullptr);
    if (!window_) return false;
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);
    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) return false;
    SetIcon(window_);
    FitTheScreen();

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImNodes::CreateContext();  // the Engine's theme also colours its node editor
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::GetIO().IniFilename = nullptr;
    ready_ = ImGui_ImplGlfw_InitForOpenGL(window_, true) && ImGui_ImplOpenGL3_Init("#version 330 core");
    if (!ready_) return false;
    // Windows holds the program up while its user drags an edge; this comes through
    glfwSetWindowUserPointer(window_, this);
    glfwSetWindowRefreshCallback(window_, [](GLFWwindow* window) {
        static_cast<ServerApplication*>(glfwGetWindowUserPointer(window))->Draw(true);
    });
    return true;
}

// Never larger than the screen it is on, and in its middle
void ServerApplication::FitTheScreen() {
    int left = 0, top = 0, wide = 0, high = 0;
    GLFWmonitor* const screen = glfwGetPrimaryMonitor();
    if (!screen) return;
    glfwGetMonitorWorkarea(screen, &left, &top, &wide, &high);
    int width = 0, height = 0;
    glfwGetWindowSize(window_, &width, &height);
    width = std::min(width, wide * 95 / 100);
    height = std::min(height, high * 92 / 100);
    glfwSetWindowSize(window_, width, height);
    if (glfwGetPlatform() != GLFW_PLATFORM_WAYLAND) {  // which places windows itself
        glfwSetWindowPos(window_, left + (wide - width) / 2, top + (high - height) / 2);
    }
}

// Text and distances for this screen, again when the window goes to another one
void ServerApplication::Scale() {
    float across = 1.0f, down = 1.0f;
    glfwGetWindowContentScale(window_, &across, &down);
    int wide = 0, high = 0, points = 0;
    glfwGetWindowSize(window_, &wide, &high);
    glfwGetFramebufferSize(window_, &points, &high);
    // Where a unit of the window is more than a point, as on a Retina screen, the
    // system already makes it larger
    const float density = wide > 0 && points > wide ? static_cast<float>(points) / static_cast<float>(wide) : 1.0f;
    const float scale = std::max(1.0f, across / density);
    if (scale == scale_ && density == density_) return;
    scale_ = scale;
    density_ = density;
    LoadFaces(scale, density);
    ImGui_ImplOpenGL3_DestroyFontsTexture();
    ApplyLook(settings_.light);
    frame_colour_due_ = true;
    glfwSetWindowSizeLimits(window_, static_cast<int>(kLeastWidth * scale), static_cast<int>(kLeastHeight * scale), GLFW_DONT_CARE,
                            GLFW_DONT_CARE);
}

bool ServerApplication::Focused() const { return glfwGetWindowAttrib(window_, GLFW_FOCUSED) != 0; }

void ServerApplication::Draw(bool again) {
    if (drawing_ || !main_window_) return;  // the system can ask for a frame within one
    drawing_ = true;
    Scale();
    main_window_->Update(true, Focused());
    const auto before = settings_;
    const auto begin = [] {
        ImGui_ImplOpenGL3_NewFrame();
        // The font texture is on the graphics card now. ImGui would keep its pixels too, twice.
        if (ImGui::GetIO().Fonts->TexPixelsRGBA32) ImGui::GetIO().Fonts->ClearTexData();
        ImGui_ImplGlfw_NewFrame();
    };
    MakeFrame(begin, [this] {
        // The colours of a look are there from its first frame on
        if (std::exchange(frame_colour_due_, false)) SetWindowFrameColor(CurrentSurfaces().page, settings_.light);
        main_window_->Draw();
    });
    drawn_at_ = glfwGetTime();
    const auto picture = NumberOfPicture();
    if (std::exchange(shown_, picture) != picture || again) {
        int wide = 0, high = 0;
        glfwGetFramebufferSize(window_, &wide, &high);
        glViewport(0, 0, wide, high);
        const ImVec4 ground = CurrentSurfaces().page;
        glClearColor(ground.x, ground.y, ground.z, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window_);
    }
    if (settings_ != before) {
        if (!core::WriteWindowSettings(core::WindowSettingsFile(), settings_)) {
            spdlog::warn("The window could not write what it remembers into {}", cyxwiz::PathText(core::WindowSettingsFile()));
        }
        if (settings_.light != before.light) {
            ApplyLook(settings_.light);
            frame_colour_due_ = true;
        }
    }
    drawing_ = false;
}

int ServerApplication::Run() {
#ifdef _WIN32
    const core::NodeWindowPlace place(start_.address);
    if (place.Taken()) return 0;
#endif
    if (!Open()) {
        spdlog::error("The window could not be opened");
        return 1;
    }
    start_.wake = [this] {
        answered_ = true;
        glfwPostEmptyEvent();
    };
    node_ = std::make_unique<ipc::NodeWatch>(std::move(start_));
    main_window_ = std::make_unique<ServerMainWindow>(*node_, settings_);
    Draw(true);
    glfwShowWindow(window_);
#ifdef _WIN32
    place.Has(glfwGetWin32Window(window_));
#endif

    UiWatchdog watchdog;  // says in the log what holds the window up
    watchdog.Start();
    int frames = 3;  // still to draw at once: what a frame changes, the next ones show
    double used_at = 0.0;
    while (!glfwWindowShouldClose(window_)) {
        watchdog.Frame();
        if (glfwGetWindowAttrib(window_, GLFW_ICONIFIED)) {
            main_window_->Update(false, false);
            glfwWaitEventsTimeout(1.0);
            frames = 3;
            continue;
        }
        if (frames > 0) {
            --frames;
            glfwPollEvents();
            Draw(true);
            continue;
        }
        // A text cursor blinks, and a hint waits for the mouse to rest
        const bool focused = Focused();
        const bool moves = (ImGui::GetIO().WantTextInput && focused) || (ImGui::IsAnyItemHovered() && glfwGetTime() - used_at < 2.0);
        glfwWaitEventsTimeout(moves ? 0.05 : focused ? 0.25 : 1.0);
        const double now = glfwGetTime();
        const bool answered = answered_.exchange(false);
        // An answer needs one frame, and the times on a page one a second. A frame that looks
        // as the one before is not shown: a node's window is open all day.
        if (!ImGui::GetCurrentContext()->InputEventsQueue.empty()) {
            frames = 3;
            used_at = now;
            Draw(true);  // at the pace of the screen, which showing it waits for
        } else if (answered || moves || now - drawn_at_ >= (focused ? kInFront : kBehind)) {
            Draw(false);
        } else {
            main_window_->Update(true, focused);  // asks what is due
        }
    }
    watchdog.Stop();
    glfwHideWindow(window_);  // at once; a question to a server that does not answer ends later
    return 0;
}

ServerApplication::~ServerApplication() {
    // Whoever still wakes the window up ends before it does
    main_window_.reset();
    node_.reset();
    if (ready_) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
    }
    if (ImGui::GetCurrentContext()) {
        ImNodes::DestroyContext();
        ImGui::DestroyContext();
    }
    if (window_) glfwDestroyWindow(window_);
    glfwTerminate();
}

}  // namespace cyxwiz::servernode::gui
