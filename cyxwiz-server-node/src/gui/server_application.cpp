// server_application.cpp - GUI application implementation
#include "gui/server_application.h"
#include "gui/ui_watchdog.h"
#include "gui/server_main_window.h"
#include "gui/theme.h"
#include "gui/icons.h"
#include "gui/texture.h"
#include "auth/auth_manager.h"
#include "ipc/daemon_client.h"
#include "core/backend_manager.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>
#include <spdlog/spdlog.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_WINDOWS_UTF8  // file names are UTF-8 (FindResourceFile)
#include <stb_image.h>

#include <filesystem>
#include <thread>
#include <future>

#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <windows.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi.lib")
#endif

// Load window icon from resources
static bool load_window_icon(GLFWwindow* window) {
#ifdef __APPLE__
    (void)window;
    spdlog::debug("macOS uses the application bundle icon for regular windows");
    return true;
#else
    const std::string icon_path = cyxwiz::servernode::gui::FindResourceFile("cyxwiz.png");
    if (icon_path.empty()) {
        spdlog::warn("Window icon cyxwiz.png not found beside the executable or in ./resources");
        return false;
    }

    int width, height, channels;
    unsigned char* pixels = stbi_load(icon_path.c_str(), &width, &height, &channels, 4);
    if (!pixels) {
        spdlog::warn("Failed to load window icon: {}", stbi_failure_reason());
        return false;
    }

    GLFWimage image;
    image.width = width;
    image.height = height;
    image.pixels = pixels;
    glfwSetWindowIcon(window, 1, &image);
    stbi_image_free(pixels);

    spdlog::info("Window icon loaded from: {}", icon_path);
    return true;
#endif
}

namespace cyxwiz::servernode::gui {

// Error callback for GLFW
static void glfw_error_callback(int error, const char* description) {
    spdlog::error("GLFW Error {}: {}", error, description);
}

ServerApplication::ServerApplication(int argc, char** argv,
                                     std::shared_ptr<ipc::DaemonClient> daemon_client)
    : argc_(argc), argv_(argv), daemon_client_(std::move(daemon_client)) {
}

ServerApplication::~ServerApplication() {
    Shutdown();
}

int ServerApplication::Run() {
    if (!Initialize()) {
        spdlog::error("Failed to initialize ServerApplication");
        return 1;
    }

    running_ = true;
    MainLoop();

    return 0;
}

bool ServerApplication::Initialize() {
    spdlog::info("Initializing ServerApplication GUI...");

    if (!InitializeGLFW()) {
        return false;
    }

    if (!InitializeImGui()) {
        glfwDestroyWindow(window_);
        glfwTerminate();
        return false;
    }

    LoadFonts();
    ApplyTheme();

    // Every sign-in, on whichever screen, goes on to the node: one that waits for
    // a sign-in works again without a restart. Runs on the sign-in's own thread.
    auth::AuthManager::Instance().SetOnAuthStateChanged([client = std::weak_ptr(daemon_client_)](auth::AuthState state) {
        if (state != auth::AuthState::Authenticated && state != auth::AuthState::Connected) return;
        const auto token = auth::AuthManager::Instance().GetJwtToken();
        const auto daemon = client.lock();
        if (daemon && !token.empty()) daemon->SignIn(token);
    });

    // Create main window with daemon client
    main_window_ = std::make_unique<ServerMainWindow>(daemon_client_.get());

    // Start daemon connection asynchronously (if address was set)
    if (daemon_client_ && !daemon_client_->GetAddress().empty()) {
        daemon_client_->ConnectAsync(daemon_client_->GetAddress());
    }

    // Initialize BackendManager asynchronously to avoid blocking UI
    backend_init_future_ = std::async(std::launch::async, []() {
        spdlog::info("Initializing BackendManager in background...");
        cyxwiz::servernode::core::NodeConfig node_config;
        node_config.node_id = "gui-client";
        cyxwiz::servernode::core::BackendManager::Instance().Initialize(node_config);
        spdlog::info("BackendManager initialization complete");
    });

    spdlog::info("ServerApplication initialized successfully");
    return true;
}

bool ServerApplication::InitializeGLFW() {
    glfwSetErrorCallback(glfw_error_callback);

    if (!glfwInit()) {
        spdlog::error("Failed to initialize GLFW");
        return false;
    }

    // OpenGL 3.3 Core Profile
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    // Create window
    window_ = glfwCreateWindow(window_width_, window_height_, window_title_.c_str(), nullptr, nullptr);
    if (!window_) {
        spdlog::error("Failed to create GLFW window");
        glfwTerminate();
        return false;
    }

    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);  // VSync

    // Initialize GLAD
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        spdlog::error("Failed to initialize GLAD");
        return false;
    }

#ifdef _WIN32
    // Enable dark title bar on Windows 10/11
    HWND hwnd = glfwGetWin32Window(window_);
    if (hwnd) {
        BOOL dark = TRUE;
        DwmSetWindowAttribute(hwnd, 20, &dark, sizeof(dark));  // DWMWA_USE_IMMERSIVE_DARK_MODE
    }
#endif

    // Load window icon
    load_window_icon(window_);

    spdlog::info("GLFW initialized with OpenGL {}", (const char*)glGetString(GL_VERSION));
    return true;
}

bool ServerApplication::InitializeImGui() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    // ViewportsEnable can cause issues, disable for now
    // io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;

    io.IniFilename = "imgui_server_node.ini";

    // Initialize backends
    if (!ImGui_ImplGlfw_InitForOpenGL(window_, true)) {
        spdlog::error("Failed to initialize ImGui GLFW backend");
        return false;
    }

    if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
        spdlog::error("Failed to initialize ImGui OpenGL3 backend");
        return false;
    }

    spdlog::info("ImGui initialized");
    return true;
}

void ServerApplication::LoadFonts() {
    ImGuiIO& io = ImGui::GetIO();

    // Each font by FindResourceFile: UTF-8 paths, which ImGui opens as such.
    const std::string inter_path = FindResourceFile("fonts/Inter-Regular.ttf");
    const std::string fa_path = FindResourceFile("fonts/fa-solid-900.ttf");
    const std::string mono_path = FindResourceFile("fonts/JetBrainsMono-Regular.ttf");

    if (inter_path.empty()) {
        spdlog::warn("Fonts not found beside the executable or in ./resources; using default fonts");
        font_regular_ = io.Fonts->AddFontDefault();
        font_mono_ = io.Fonts->AddFontDefault();
        font_large_ = io.Fonts->AddFontDefault();
        return;
    }

    // Font configuration
    ImFontConfig font_config;
    font_config.OversampleH = 2;
    font_config.OversampleV = 2;
    font_config.PixelSnapH = true;

    // Load regular font
    font_regular_ = io.Fonts->AddFontFromFileTTF(inter_path.c_str(), 15.0f, &font_config);

    // Merge FontAwesome icons
    ImFontConfig icon_config;
    icon_config.MergeMode = true;
    icon_config.PixelSnapH = true;
    icon_config.GlyphMinAdvanceX = 14.0f;
    static const ImWchar icon_ranges[] = { ICON_MIN_FA, ICON_MAX_FA, 0 };

    if (!fa_path.empty()) {
        io.Fonts->AddFontFromFileTTF(fa_path.c_str(), 14.0f, &icon_config, icon_ranges);
    }

    // Load mono font
    if (!mono_path.empty()) {
        font_mono_ = io.Fonts->AddFontFromFileTTF(mono_path.c_str(), 14.0f, &font_config);
        // Merge icons into mono font too
        if (!fa_path.empty()) {
            io.Fonts->AddFontFromFileTTF(fa_path.c_str(), 14.0f, &icon_config, icon_ranges);
        }
    } else {
        font_mono_ = font_regular_;
    }

    // Load large font
    font_large_ = io.Fonts->AddFontFromFileTTF(inter_path.c_str(), 24.0f, &font_config);
    if (!fa_path.empty()) {
        io.Fonts->AddFontFromFileTTF(fa_path.c_str(), 22.0f, &icon_config, icon_ranges);
    }

    io.Fonts->Build();
    spdlog::info("Fonts loaded from: {}", inter_path);
}

void ServerApplication::ApplyTheme() {
    ::gui::GetTheme().ApplyPreset(::gui::ThemePreset::CyxWizDark);
    spdlog::info("Theme applied: CyxWizDark");
}

void ServerApplication::MainLoop() {
    int last_width = 0, last_height = 0;
    glfwGetWindowSize(window_, &last_width, &last_height);

    // Logs the UI thread's stack when no frame is drawn for 3 s (TOFIX139 hang).
    UiWatchdog watchdog;
    watchdog.Start();

    while (!glfwWindowShouldClose(window_) && running_) {
        watchdog.Frame();
        // Calculate delta time
        float current_time = static_cast<float>(glfwGetTime());
        float delta_time = current_time - last_frame_time_;
        last_frame_time_ = current_time;
        (void)delta_time;  // May be used later

        // Check if window is being resized
        int current_width, current_height;
        glfwGetWindowSize(window_, &current_width, &current_height);
        bool is_resizing = (current_width != last_width || current_height != last_height);
        last_width = current_width;
        last_height = current_height;

        // Poll events - always poll during resize for smooth rendering
        if (is_idle_ && !is_resizing) {
            glfwWaitEventsTimeout(0.05);  // 20 FPS when idle (was 10)
        } else {
            glfwPollEvents();
        }

        // Detect idle state - not idle if resizing
        ImGuiIO& io = ImGui::GetIO();
        is_idle_ = !is_resizing &&
                   !io.WantCaptureMouse && !io.WantCaptureKeyboard &&
                   io.MouseDelta.x == 0 && io.MouseDelta.y == 0;

        Render();
    }
}

void ServerApplication::Render() {
    // Start new frame
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Render main window
    if (main_window_) {
        main_window_->Render();
    }

    // Render ImGui
    ImGui::Render();

    // Get framebuffer size
    int display_w, display_h;
    glfwGetFramebufferSize(window_, &display_w, &display_h);
    glViewport(0, 0, display_w, display_h);

    // Clear
    ImVec4 clear_color = ImGui::GetStyle().Colors[ImGuiCol_WindowBg];
    glClearColor(clear_color.x, clear_color.y, clear_color.z, clear_color.w);
    glClear(GL_COLOR_BUFFER_BIT);

    // Draw
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    // Swap buffers
    glfwSwapBuffers(window_);
}

void ServerApplication::Shutdown() {
    spdlog::info("Shutting down ServerApplication...");

    main_window_.reset();

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();

    if (window_) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }
    glfwTerminate();

    spdlog::info("ServerApplication shutdown complete");
}

} // namespace cyxwiz::servernode::gui
