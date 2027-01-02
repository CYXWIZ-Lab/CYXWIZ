// gRPC (network/grpc_client.h) brings winsock2.h; ArrayFire's af/timing.h,
// reached first through the device headers, brings windows.h, whose full
// form includes the old winsock.h. The lean form leaves winsock.h out.
#if defined(_WIN32) && !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif

#include "application.h"
#include "core/frame_pace.h"
#include "gui/appearance_settings.h"
#include "gui/main_window.h"
#include "gui/node_editor.h"
#include "gui/console.h"
#include "gui/display_density.h"
#include "gui/startup_window_bounds.h"
#include "gui/editor_fonts.h"
#include "gui/ui_fonts.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/panel_memory.h"
#include "gui/separate_windows.h"
#include "gui/ui_widgets.h"
#include "gui/theme.h"
#include "gui/dialogs/python_setup_dialog.h"
#include "gui/dialogs/start_page.h"
#include "auth/auth_client.h"
#include "network/grpc_client.h"
#include "network/job_manager.h"
#include "core/async_task_manager.h"
#include "core/data_budget.h"
#include "core/data_registry.h"
#include "core/dataset_catalog.h"
#include "core/project_manager.h"
#include "core/training_manager.h"
#include "plugin/engine_plugin_context.h"
#include "core/engine_config.h"
#include "core/installer_catalog_arguments.h"
#include "core/engine_instance.h"
#include "core/user_folders.h"
#include "core/project_session.h"
#include "core/python_detector.h"
#include "core/texture_manager.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>  // for _exit()
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi.lib")
#endif
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <imgui.h>
#include <imgui_internal.h>  // ErrorRecoveryStoreState / ErrorRecoveryTryToRecoverState
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>
#include <implot_internal.h>
#include <implot3d.h>
#include <implot3d_internal.h>
#include "gui/plot/plot_style.h"
#include "gui/plot/plot_capture_gl.h"
#include <imnodes.h>
#include <imnodes_internal.h>
#include <cyxwiz/device.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <algorithm>
#include <cctype>
#include <vector>

// An exception out of the window's frame skips the End calls of everything
// that was open where it was thrown: ImGui windows, children and ID scopes,
// a plot, the node editor. Close them, innermost first, so the next frame
// starts clean; ImGui alone recovers its own stacks, ImPlot and imnodes do
// not (a Dashboard widget that threw every frame left them open, TOFIX157).
static void CloseScopesLeftOpen(const ImGuiErrorRecoveryState& before) {
    if (GImNodes) {
        if (GImNodes->CurrentScope == ImNodesScope_Attribute) ImNodes::EndInputAttribute();
        if (GImNodes->CurrentScope == ImNodesScope_Node) ImNodes::EndNode();
        if (GImNodes->CurrentScope == ImNodesScope_Editor) ImNodes::EndNodeEditor();
    }
    if (ImPlot3DContext* p3 = ImPlot3D::GetCurrentContext(); p3 && p3->CurrentPlot) ImPlot3D::EndPlot();
    if (ImPlotContext* p = ImPlot::GetCurrentContext()) {
        if (p->CurrentPlot) ImPlot::EndPlot();
        if (p->CurrentSubplot) ImPlot::EndSubplots();
    }
    // Recovering here is intended: no assert and no "Message from Dear ImGui"
    // box every frame (the exception is in the log).
    ImGuiIO& io = ImGui::GetIO();
    const bool assert_on = io.ConfigErrorRecoveryEnableAssert, tooltip_on = io.ConfigErrorRecoveryEnableTooltip;
    io.ConfigErrorRecoveryEnableAssert = false;
    io.ConfigErrorRecoveryEnableTooltip = false;
    ImGui::ErrorRecoveryTryToRecoverState(&before);
    io.ConfigErrorRecoveryEnableAssert = assert_on;
    io.ConfigErrorRecoveryEnableTooltip = tooltip_on;
}

static void glfw_error_callback(int error, const char* description) {
    spdlog::error("GLFW Error {}: {}", error, description);
}

#ifdef _WIN32
// Enable dark mode for Windows title bar (Windows 10 1809+ / Windows 11)
static void enable_dark_title_bar(GLFWwindow* window) {
    HWND hwnd = glfwGetWin32Window(window);
    if (!hwnd) return;

    // DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Windows 10 20H1+)
    // For older Windows 10 builds, use undocumented value 19
    BOOL dark_mode = TRUE;

    // Try the official attribute first (Windows 10 20H1+)
    HRESULT hr = DwmSetWindowAttribute(hwnd, 20, &dark_mode, sizeof(dark_mode));

    if (FAILED(hr)) {
        // Fall back to undocumented attribute for older Windows 10 builds
        hr = DwmSetWindowAttribute(hwnd, 19, &dark_mode, sizeof(dark_mode));
    }

    if (SUCCEEDED(hr)) {
        spdlog::debug("Dark title bar enabled");
    } else {
        spdlog::debug("Dark title bar not available on this Windows version");
    }
}
#endif

// Load window icon from resources
static bool load_window_icon(GLFWwindow* window) {
#ifdef __APPLE__
    (void)window;
    spdlog::debug("macOS uses the application bundle icon for regular windows");
    return true;
#else
    // Beside the Engine. The icon is the mark alone (no wordmark).
    const auto icon_path = cyxwiz::core::ExecutableDirectory() / "resources" / "cyxwiz_icon.png";
    if (!std::filesystem::exists(icon_path)) {
        spdlog::warn("Window icon not found: {}", icon_path.string());
        return false;
    }

    int width, height, channels;
    unsigned char* pixels = stbi_load(icon_path.string().c_str(), &width, &height, &channels, 4);

    if (!pixels) {
        spdlog::error("Failed to load window icon: {}", stbi_failure_reason());
        return false;
    }

    GLFWimage image;
    image.width = width;
    image.height = height;
    image.pixels = pixels;

    glfwSetWindowIcon(window, 1, &image);
    stbi_image_free(pixels);

    spdlog::debug("Window icon loaded successfully ({}x{})", width, height);
    return true;
#endif
}

namespace {

std::optional<std::filesystem::path> ResolveProjectArg(const std::string& arg) {
    if (arg.empty()) {
        return std::nullopt;
    }

    std::filesystem::path raw(arg);
    std::vector<std::filesystem::path> attempts;

    if (raw.is_absolute()) {
        attempts.push_back(raw);
    } else {
        if (const char* launch_cwd = std::getenv("CYXWIZ_LAUNCH_CWD")) {
            attempts.push_back(std::filesystem::path(launch_cwd) / raw);
        }
        attempts.push_back(std::filesystem::current_path() / raw);
    }

    for (const auto& attempt : attempts) {
        if (auto resolved = cyxwiz::ProjectManager::ResolveProjectFilePath(attempt.string())) {
            return std::filesystem::path(*resolved);
        }
    }

    return std::nullopt;
}

} // namespace

CyxWizApp::CyxWizApp(int argc, char** argv)
    : window_(nullptr), running_(true), last_frame_time_(0.0) {

    ProcessCommandLine(argc, argv);

    if (!Initialize()) {
        throw std::runtime_error("Failed to initialize application");
    }
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4722)
#endif
CyxWizApp::~CyxWizApp() {
    // Shutdown intentionally ends the process with _exit(0) after
    // explicit resource cleanup to avoid unsafe singleton destruction.
    Shutdown();
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

void CyxWizApp::ProcessCommandLine(int argc, char** argv) {
    // A test or local add-on catalog (--metadata-root, --offline) goes to the
    // Installer the add-on buttons open; those arguments are not a project
    const std::vector<std::string> args(argv, argv + argc);
    std::vector<bool> catalog_args;
    std::string catalog_problem;
    std::error_code cwd_error;
    std::filesystem::path launch_dir = std::filesystem::current_path(cwd_error);  // empty when unknown
    if (const char* launch_cwd = std::getenv("CYXWIZ_LAUNCH_CWD")) launch_dir = launch_cwd;
    const auto catalog = cyxwiz::core::ReadInstallerCatalog(args, launch_dir, catalog_args, catalog_problem);
    if (!catalog_problem.empty()) spdlog::warn("Command line: {}", catalog_problem);
    if (!catalog.metadata_root.empty())
        spdlog::info("Add-on catalog for the Installer: {}{}", catalog.metadata_root.string(),
                     catalog.offline ? " (offline)" : "");
    cyxwiz::core::SetEngineInstallerCatalog(catalog);
    for (int i = 1; i < argc; i++) {
        if (catalog_args[static_cast<size_t>(i)]) continue;
        std::string arg = argv[i];
        spdlog::debug("Command line arg: {}", arg);
        if (startup_project_path_.empty()) {
            if (auto resolved = ResolveProjectArg(arg)) {
                startup_project_path_ = resolved->string();
                startup_project_from_command_line_ = true;
                spdlog::info("Startup project detected: {}", startup_project_path_);
                continue;
            }
        }
        // Scripts open in the Script Editor once the workspace is up
        // (cyxwiz-engine train.py, like an editor's command line).
        std::error_code ec;
        const std::filesystem::path script = std::filesystem::absolute(arg, ec);
        const std::string ext = script.extension().string();
        if (!ec && (ext == ".py" || ext == ".cyx" || ext == ".ipynb") && std::filesystem::is_regular_file(script, ec)) {
            command_line_scripts_.push_back(script.string());
            spdlog::info("Script to open: {}", command_line_scripts_.back());
        } else if (!ec && ext == ".cyxgraph" && std::filesystem::is_regular_file(script, ec)) {
            // cyxwiz-engine <project> graph.cyxgraph opens the graph in the Node Editor.
            startup_graph_path_ = script.string();
            startup_graph_from_command_line_ = true;
            spdlog::info("Startup graph: {}", startup_graph_path_);
        }
    }
}

void CyxWizApp::OpenStartupProjectIfRequested() {
    if (startup_project_path_.empty()) {
        return;
    }

    // The start page opens its pick itself; OpenProject then sees the same
    // project and does nothing. Only a command-line project is opened here.
    auto& pm = cyxwiz::ProjectManager::Instance();
    if (pm.OpenProject(startup_project_path_)) {
        if (startup_project_from_command_line_)
            spdlog::debug("Opened project from the command line: {}", startup_project_path_);
        // The last project brings back the graph that was open (a graph
        // named on the command line wins)
        if (reopening_last_project_ && startup_graph_path_.empty()) {
            const std::string graph =
                cyxwiz::project_session::ResolvedGraph(pm.GetConfig().open_graph, pm.GetProjectRoot());
            std::error_code ec;
            if (!graph.empty() && std::filesystem::is_regular_file(graph, ec)) startup_graph_path_ = graph;
        }
    } else {
        spdlog::error("Failed to open project {}", startup_project_path_);
    }
}

void CyxWizApp::OpenStartupGraphIfRequested() {
    if (startup_graph_path_.empty() || !main_window_) {
        return;
    }

    // The window is new, so its canvas holds nothing to save; `opened` runs
    // once the graph is open all the same (OpenGraphInNodeEditor).
    const auto opened = [window = main_window_.get(), path = startup_graph_path_,
                         from_command_line = startup_graph_from_command_line_,
                         last_project = reopening_last_project_]() {
        // A starter is a copy to work on: Save asks for a name instead of
        // overwriting the example next to the Engine, and its data paths keep
        // working wherever it is saved. A graph named on the command line is
        // the user's own file, and so is the last project's graph.
        if (!from_command_line && !last_project) {
            if (auto* editor = window->GetNodeEditor()) editor->DetachFromExample();
        }
        spdlog::info("Opened {} graph: {}",
                     from_command_line ? "command-line"
                     : last_project    ? "the last project's"
                                       : "starter",
                     path);
    };
    if (!main_window_->OpenGraphInNodeEditor(startup_graph_path_, opened)) {
        spdlog::error("Failed to open graph: {}", startup_graph_path_);
    }
}

void CyxWizApp::UpdateWindowTitle() {
    if (!window_) {
        return;  // Window not created yet
    }

    auto& pm = cyxwiz::ProjectManager::Instance();
    std::string title = "CyxWiz Engine";

    if (pm.HasActiveProject()) {
        // The project's own name, as the menu bar shows it; the file name
        // only when the project has none.
        std::string project_name = pm.GetProjectName();
        if (project_name.empty()) project_name = std::filesystem::path(pm.GetProjectFilePath()).stem().string();
        title = "CyxWiz Engine - " + project_name;
    }

    if (title == window_title_) return;
    window_title_ = title;
    glfwSetWindowTitle(window_, title.c_str());
    spdlog::debug("Window title updated to: {}", title);
}

#ifdef _WIN32
// The normal placement is also what Restore Down will use after a maximized
// launch. Fit the hidden window first, then let Windows activate it once.
static bool ShowStartupWindow(GLFWwindow* window) {
    HWND hwnd = glfwGetWin32Window(window);
    if (!hwnd) {
        spdlog::error("GLFW did not provide a native window");
        return false;
    }
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    if (GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &monitor)) {
        const RECT& area = monitor.rcWork;
        const auto bounds = cyxwiz::gui::RestoreBounds(area.left, area.top, area.right - area.left,
                                                       area.bottom - area.top);
        if (!SetWindowPos(hwnd, nullptr, bounds.x, bounds.y, bounds.width, bounds.height,
                          SWP_NOACTIVATE | SWP_NOZORDER)) {
            spdlog::warn("Could not place the Engine window (Windows error {})", GetLastError());
        }
    } else {
        spdlog::warn("Could not read the monitor work area (Windows error {})", GetLastError());
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    GetStartupInfoW(&startup);
    const int requested = (startup.dwFlags & STARTF_USESHOWWINDOW) ? startup.wShowWindow : SW_SHOWNORMAL;
    // A console-suppressing launcher may supply SW_HIDE for the first show.
    ShowWindow(hwnd, requested == SW_HIDE ? SW_SHOWNORMAL : requested);
    if (!IsWindowVisible(hwnd)) ShowWindow(hwnd, SW_SHOWNORMAL);
    return true;
}
#endif

bool CyxWizApp::Initialize() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    // Setup GLFW
    glfwSetErrorCallback(glfw_error_callback);
    if (!glfwInit()) {
        spdlog::error("Failed to initialize GLFW");
        return false;
    }

    const auto glfw_ready = Clock::now();

    // GL version configuration - try multiple versions for macOS compatibility
    const char* glsl_version = nullptr;

    // Window hints for resizable window (set before context hints)
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_FALSE);
    glfwWindowHint(GLFW_DECORATED, GLFW_TRUE);

#ifdef __APPLE__
    // macOS: Simplify pixel format to avoid OpenCore Patcher issues
    spdlog::info("Attempting to create OpenGL context with minimal requirements");

    // Disable features that might cause pixel format issues
    glfwWindowHint(GLFW_SAMPLES, 0);              // No multisampling
    glfwWindowHint(GLFW_DEPTH_BITS, 24);          // Standard depth buffer
    glfwWindowHint(GLFW_STENCIL_BITS, 8);         // Standard stencil buffer
    glfwWindowHint(GLFW_STEREO, GLFW_FALSE);      // No stereo
    glfwWindowHint(GLFW_SRGB_CAPABLE, GLFW_FALSE); // No sRGB
    glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_TRUE); // Double buffering

    // Try OpenGL 2.1 (most compatible)
    glsl_version = "#version 120";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);

    spdlog::info("Attempting OpenGL 2.1 with simplified pixel format");
    window_ = glfwCreateWindow(1280, 720, "CyxWiz Engine", nullptr, nullptr);

    // Try with even more minimal requirements
    if (window_ == nullptr) {
        spdlog::warn("OpenGL 2.1 failed, trying minimal configuration");
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
        glfwWindowHint(GLFW_SAMPLES, 0);
        glfwWindowHint(GLFW_STEREO, GLFW_FALSE);
        glfwWindowHint(GLFW_SRGB_CAPABLE, GLFW_FALSE);
        glsl_version = "#version 120";
        window_ = glfwCreateWindow(800, 600, "CyxWiz Engine", nullptr, nullptr);
    }
#else
    // GL 3.3 + GLSL 330 for Windows/Linux
    glsl_version = "#version 330";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // Create window
#ifdef _WIN32
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    window_ = glfwCreateWindow(1280, 720, "CyxWiz Engine", nullptr, nullptr);
    glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);
#else
    window_ = glfwCreateWindow(1920, 1080, "CyxWiz Engine", nullptr, nullptr);
#endif
#endif

    if (window_ == nullptr) {
        spdlog::error("Failed to create GLFW window with all attempted OpenGL versions");
        return false;
    }

    const auto window_created = Clock::now();
    // Load window icon
    load_window_icon(window_);

#ifdef _WIN32
    // Enable dark mode for Windows title bar
    enable_dark_title_bar(window_);
#endif

#ifndef _WIN32
    glfwShowWindow(window_);
    glfwFocusWindow(window_);
#endif

    const auto decorated = Clock::now();
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1); // Enable vsync
    const auto context_ready = Clock::now();

    // Initialize GLAD - Load OpenGL function pointers
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        spdlog::error("Failed to initialize GLAD");
        return false;
    }
    const auto gl_ready = Clock::now();
    spdlog::info("Window ready: OpenGL {}.{}", GLVersion.major, GLVersion.minor);
    using Seconds = std::chrono::duration<double>;
    spdlog::info("Window startup (s): GLFW {:.3f}, create {:.3f}, decorate/show {:.3f}, "
                 "make current and vsync {:.3f}, GL loader {:.3f}",
                 Seconds(glfw_ready - start).count(), Seconds(window_created - glfw_ready).count(),
                 Seconds(decorated - window_created).count(), Seconds(context_ready - decorated).count(),
                 Seconds(gl_ready - context_ready).count());

    // Setup Dear ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    implot_context_ = ImPlot::CreateContext();  // the one ImPlot context (TOFIX134 P0 item 1)
    ImPlot3D::CreateContext();                  // 3D plots (TOFIX134 P4)
    cyxwiz::plot::InstallPlotViewHooks();  // PNG export, save dialog, image copy (TOFIX134 P1)
    ImNodes::CreateContext();  // Initialize ImNodes for visual node editor
    ImGuiIO& io = ImGui::GetIO();

    // The layout file: the user's config folder for an installed Engine, the
    // build folder for a development build (core/user_folders.h). Absolute:
    // Python script runs change the working directory to the project root.
    // No folder known: the layout is not kept (ImGui writes nothing).
    {
        const auto ini = cyxwiz::core::CurrentRunFileLocations().imgui_ini;
        std::error_code ec;
        if (!ini.empty()) std::filesystem::create_directories(ini.parent_path(), ec);
        imgui_ini_path_ = ini.string();
    }
    // Only the first running Engine writes the layout (core/engine_instance.h):
    // a second one reads it below, once its settings handlers exist, and
    // leaves IniFilename empty so ImGui never saves over the first's.
    const bool writes_layout = cyxwiz::core::EngineInstanceWritesLayout(cyxwiz::core::EngineInstanceNumber());
    io.IniFilename = imgui_ini_path_.empty() || !writes_layout ? nullptr : imgui_ini_path_.c_str();
    // Open panels are kept in imgui.ini next to the layout (TOFIX129 0.6).
    gui::InstallPanelMemory();

    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    // The big windows may become windows of their own (TOFIX129 A8).
    gui::InstallSeparateWindows();
    if (!writes_layout && !imgui_ini_path_.empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(imgui_ini_path_, ec)) ImGui::LoadIniSettingsFromDisk(imgui_ini_path_.c_str());
    }

    // Engine-wide appearance (theme, code text size, sidebar) from the
    // Engine settings; the interface text size is used by LoadFonts.
    gui::ApplyStartupAppearance();
    spdlog::set_level(cyxwiz::core::EngineConfig::Instance().RecordDebugLogs() ? spdlog::level::debug
                                                                              : spdlog::level::info);
    cyxwiz::SetDataBudgetBytes(cyxwiz::core::EngineConfig::Instance().DataBudgetBytes());
    gui::SetEveryWindowMayLeave(cyxwiz::core::EngineConfig::Instance().EveryWindowMayLeave());

    // Setup Platform/Renderer backends
#ifdef _WIN32
    // Windows can deliver an extended navigation key without a scan code.
    // Only recover unmapped taps. GLFW still handles ordinary hardware keys.
    glfwSetKeyCallback(window_, [](GLFWwindow*, int key, int scan, int action, int) {
        constexpr int extended_without_scan = 0x100;
        if (key != GLFW_KEY_UNKNOWN || scan != extended_without_scan || action != GLFW_PRESS) return;
        const bool del = (GetKeyState(VK_DELETE) & 0x8000) != 0;
        const bool left = (GetKeyState(VK_LEFT) & 0x8000) != 0;
        const bool right = (GetKeyState(VK_RIGHT) & 0x8000) != 0;
        if (!del && left == right) return;
        const auto mapped = del ? ImGuiKey_Delete : left ? ImGuiKey_LeftArrow : ImGuiKey_RightArrow;
        auto& io = ImGui::GetIO();
        io.AddKeyEvent(mapped, true);
        io.AddKeyEvent(mapped, false);
    });
    // GLFW reports hovered viewports at NewFrame. With a queued down/up pair,
    // ImGui consumes the press one frame before that report. Submit the press
    // location and viewport first. The backend still owns the actual button
    // events, including releases captured during a drag.
    glfwSetMouseButtonCallback(window_, [](GLFWwindow* window, int, int action, int) {
        if (action != GLFW_PRESS || !glfwGetWindowAttrib(window, GLFW_HOVERED)) return;
        double x, y;
        glfwGetCursorPos(window, &x, &y);
        ImGui_ImplGlfw_CursorPosCallback(window, x, y);
        gui::QueuePressViewport(window);
    });
    // Windows can deliver a wheel tick before the pending cursor move. Queue its
    // position first so ImGui routes the tick to the panel under the pointer.
    // The GLFW backend chains this callback before submitting the wheel itself.
    glfwSetScrollCallback(window_, [](GLFWwindow* window, double, double) {
        double x, y;
        glfwGetCursorPos(window, &x, &y);
        ImGui_ImplGlfw_CursorPosCallback(window, x, y);
    });
#endif
    ImGui_ImplGlfw_InitForOpenGL(window_, true);
#ifdef _WIN32
    ImGui_ImplGlfw_SetCallbacksChainForAllWindows(true);  // Include detached panels.
#endif
    ImGui_ImplOpenGL3_Init(glsl_version);
    gui::NameSeparateWindows();
    cyxwiz::plot::CapturePlotsInSeparateWindows();
    // A window of its own gets the main window's title bar and icon.
    {
        ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
        static void (*backend_create_window)(ImGuiViewport*) = pio.Platform_CreateWindow;
        pio.Platform_CreateWindow = [](ImGuiViewport* viewport) {
            backend_create_window(viewport);
            if (auto* window = static_cast<GLFWwindow*>(viewport->PlatformHandle)) {
#ifdef _WIN32
                enable_dark_title_bar(window);
#endif
                load_window_icon(window);
            }
        };
    }

#ifdef _WIN32
    // Only expose the window once its input callbacks and renderer are installed.
    if (!ShowStartupWindow(window_)) return false;
#endif

    // Match font rasterization to the physical framebuffer while preserving
    // logical font metrics and UI layout.
    font_rasterizer_density_ = DetectFontRasterizerDensity(true);

    // Load professional fonts
    LoadFonts(io);

    GLint max_texture_size = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);
    spdlog::debug("Font atlas dimensions: {}x{} (GPU maximum texture size: {})",
                 io.Fonts->TexWidth, io.Fonts->TexHeight, max_texture_size);
    if (io.Fonts->TexWidth > max_texture_size ||
        io.Fonts->TexHeight > max_texture_size) {
        spdlog::error("Font atlas exceeds the GPU texture-size limit");
        return false;
    }
    if (!ImGui_ImplOpenGL3_CreateFontsTexture()) {
        spdlog::error("Failed to upload initial font atlas texture");
        return false;
    }
    spdlog::debug("Initial font atlas texture uploaded successfully");

#ifdef CYXWIZ_HAS_PYTHON
    // The Python scan runs on a worker while the start page is up (TOFIX129
    // A2-3); the start page chip shows its state.
    python_setup_ = std::make_unique<cyxwiz::PythonSetupDialog>();
    python_setup_->StartScan();
#else
    // Do not block the core Engine on an interpreter when scripting was not built.
    python_configured_ = true;
    spdlog::info("Python scripting support is disabled in this build; skipping interpreter setup");
#endif
    // Preferences > General: how many recent projects are kept, and whether
    // the last one opens instead of the start page (a command-line project
    // wins; a project whose folder is gone is skipped).
    {
        const auto& general = cyxwiz::core::EngineConfig::Instance();
        auto& pm = cyxwiz::ProjectManager::Instance();
        pm.SetRecentProjectsLimit(static_cast<size_t>(general.RecentProjectsKept()));
        if (startup_project_path_.empty() && general.StartWithLastProject()) {
            std::vector<std::string> paths;
            for (const auto& recent : pm.GetRecentProjects()) paths.push_back(recent.path);
            // A file that is gone or does not read as a project is skipped
            // (opening it would leave neither a project nor the start page)
            startup_project_path_ = cyxwiz::project_session::FirstExisting(paths, [](const std::string& path) {
                std::error_code ec;
                if (!std::filesystem::is_regular_file(path, ec)) return false;
                std::ifstream file(path);
                return file && nlohmann::json::accept(file);
            });
            reopening_last_project_ = !startup_project_path_.empty();
            if (reopening_last_project_) spdlog::info("Reopening the last project: {}", startup_project_path_);
        }
    }
    // A project named on the command line (or the last one) opens straight
    // away; the start page is for choosing one (its "Continue without
    // project" used to drop the command-line project).
    if (!startup_project_path_.empty()) {
        project_selected_ = true;
    } else {
        start_page_ = std::make_unique<cyxwiz::StartPage>();
    }
    return true;
}

int CyxWizApp::Run() {
    last_frame_time_ = glfwGetTime();
    const double loop_start = last_frame_time_;
    bool workspace_presented = false;
    double sample_start = loop_start, input_seconds = 0.0, frame_seconds = 0.0;
    unsigned presented = 0, early_wakes = 0, deferred_wakes = 0;
    auto sample_pace = cyxwiz::CurrentFramePace();

    while (running_) {
        // Check if user is trying to close the window
        if (glfwWindowShouldClose(window_)) {
            if (force_close_) {
                // User confirmed force close
                break;
            }

            // Anything still open (running script, unsaved scripts, loaded
            // data) is listed in one dialog; otherwise close at once.
            // Something would be lost, or Preferences > General asks every time
            if (ShouldPreventClose() || HasUnsavedWork() || HasLoadedData() ||
                (main_window_ && !main_window_->NodeStepsRunning().empty()) ||
                cyxwiz::core::EngineConfig::Instance().AskBeforeClosingAlways()) {
                glfwSetWindowShouldClose(window_, GLFW_FALSE);
                show_close_dialog_ = true;
            } else {
                break;
            }
        }

        const double current_time = glfwGetTime();
        HandleInput(deferred_wakes);
        const double after_input = glfwGetTime();
        const float delta_time = static_cast<float>(after_input - last_frame_time_);
        last_frame_time_ = after_input;
        Update(delta_time);
        // A minimised window has nothing to show: keep background work and
        // event handling going, skip the frame (TOFIX129 step 0.7).
        if (glfwGetWindowAttrib(window_, GLFW_ICONIFIED)) {
            glfwWaitEventsTimeout(MINIMISED_WAIT_TIME);
            continue;
        }
        Render();
        // Render returns after the main window's buffer swap. A toolbar
        // layout or the Python wait screen is not the first workspace frame.
        const double swapped = glfwGetTime();
        if (!workspace_presented && main_window_) {
            workspace_presented = true;
            spdlog::debug("First workspace frame swapped {:.3f} s after entering the run loop",
                          swapped - loop_start);
        }
        const auto pace = cyxwiz::CurrentFramePace();
        if (!log_idle_transitions_ || sample_pace != pace) {
            sample_pace = pace;
            sample_start = swapped;
            input_seconds = frame_seconds = 0.0;
            presented = early_wakes = deferred_wakes = 0;
        } else {
            ++presented;
            input_seconds += after_input - current_time;
            frame_seconds += swapped - after_input;
            if (pace == cyxwiz::FramePace::Idle && after_input - current_time < IDLE_FRAME_TIME * 0.9)
                ++early_wakes;
            if (swapped - sample_start >= 5.0) {
                spdlog::debug("Frame sample: {} swaps in {:.2f} s, events {:.2f} ms/frame, "
                              "update to swap {:.2f} ms/frame, {} short idle waits, {} deferred wakes",
                              presented, swapped - sample_start, 1000.0 * input_seconds / presented,
                              1000.0 * frame_seconds / presented, early_wakes, deferred_wakes);
                sample_start = swapped;
                input_seconds = frame_seconds = 0.0;
                presented = early_wakes = deferred_wakes = 0;
            }
        }
    }

    return 0;
}

bool CyxWizApp::ShouldPreventClose() {
    // Check if a script is running
    if (main_window_ && main_window_->IsScriptRunning()) {
        return true;
    }
    return false;
}

bool CyxWizApp::HasUnsavedWork() {
    // Unsaved scripts or graph
    if (main_window_ && main_window_->HasUnsavedFiles()) {
        return true;
    }
    return false;
}

bool CyxWizApp::HasLoadedData() {
    // Check for loaded datasets in memory
    auto& registry = cyxwiz::DataRegistry::Instance();
    return !registry.GetDatasetNames().empty();
}

void CyxWizApp::HandleCloseRequest() {
    // One dialog for every way of closing (File > Exit and the window's close
    // box): unsaved scripts, a running script and loaded datasets are listed
    // together, and the choice made here is final (TOFIX129 A2-2).
    if (!show_close_dialog_) return;
    using namespace cyxwiz::ui;
    const Tokens& t = CurrentTokens();
    constexpr const char* kTitle = "Close CyxWiz Engine?###close_engine";
    if (!ImGui::IsPopupOpen(kTitle)) ImGui::OpenPopup(kTitle);

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(480.0f, 0.0f), ImVec2(640.0f, viewport->WorkSize.y * 0.85f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, t.rounding_card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(t.space_xl, t.space_lg));
    const bool open = ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar(2);
    if (!open) return;

    const std::vector<std::string> unsaved = main_window_ ? main_window_->GetUnsavedFileNames() : std::vector<std::string>{};
    const bool script_running = main_window_ && main_window_->IsScriptRunning();
    const std::vector<std::string> node_steps =
        main_window_ ? main_window_->NodeStepsRunning() : std::vector<std::string>{};
    auto& registry = cyxwiz::DataRegistry::Instance();
    const std::vector<std::string> datasets = registry.GetDatasetNames();

    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 600.0f);
    const bool nothing_open = unsaved.empty() && !script_running && node_steps.empty() && datasets.empty();
    ImGui::TextUnformatted(nothing_open ? "Nothing is unsaved." : "Some work is still open. Choose what happens to it.");
    ImGui::Spacing();

    auto section = [&](const char* title, const std::vector<std::string>& lines, const char* note) {
        BeginCard(title);
        ImGui::TextColored(t.text_dim, "%s", title);
        for (const auto& line : lines) ImGui::TextUnformatted(line.c_str());
        if (note && note[0]) ImGui::TextColored(t.text_dim, "%s", note);
        EndCard();
    };
    if (!unsaved.empty()) {
        section(("Unsaved work (" + std::to_string(unsaved.size()) + ")").c_str(), unsaved, nullptr);
    }
    if (script_running) {
        section("Running script", {"A Python script is running. Closing stops it."}, nullptr);
    }
    if (!node_steps.empty()) {
        section("Making a node", node_steps,
                close_after_node_steps_ ? "Closing when it finishes..."
                                        : "A Python step cannot be stopped midway: Close waits for it to finish.");
    }
    if (!datasets.empty()) {
        const auto stats = registry.GetMemoryStats();
        std::string names;
        for (size_t i = 0; i < datasets.size() && i < 6; ++i) names += (i ? ", " : "") + datasets[i];
        if (datasets.size() > 6) names += ", and " + std::to_string(datasets.size() - 6) + " more";
        section(("Datasets in memory (" + stats.FormatBytes(stats.total_allocated) + ")").c_str(), {names},
                "Closing unloads them. Prepared data stays on disk and reloads next time.");
    }
    if (!close_error_.empty()) StatusText(Status::NotSupported, close_error_.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    auto close_now = [&]() {
        // A node step finishing writes its files: close once it is done.
        if (!node_steps.empty()) {
            close_after_node_steps_ = true;
            return;
        }
        if (script_running && main_window_) main_window_->StopRunningScript();
        registry.UnloadAll();
        show_close_dialog_ = false;
        force_close_ = true;
        running_ = false;
        ImGui::CloseCurrentPopup();
    };

    if (close_after_node_steps_ && node_steps.empty()) close_now();
    if (close_after_node_steps_) {
        StatusText(Status::Verifying, "Closing when the node step finishes...");
    } else if (!unsaved.empty()) {
        if (PrimaryButton("Save and close")) {
            main_window_->SaveAllFiles();
            if (main_window_->HasUnsavedFiles()) {
                close_error_ = "Some work was not saved (a save failed or was cancelled); it is still listed above. "
                               "Details are in the log.";
            } else {
                close_now();
            }
        }
        ImGui::SameLine(0.0f, t.space_md);
        if (DangerButton("Close without saving", true, nullptr, ButtonSize::Regular)) close_now();
    } else {
        if (PrimaryButton("Close")) close_now();
    }
    const float keep_w = ButtonWidth("Keep working", ButtonSize::Regular);
    ImGui::SameLine(ImGui::GetWindowContentRegionMax().x - keep_w);
    if (SecondaryButton("Keep working", true, nullptr, ButtonSize::Regular) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        show_close_dialog_ = false;
        close_after_node_steps_ = false;
        close_error_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

// GLFW callbacks have queued these events, but ImGui will only consume
// them at NewFrame. This includes input sent to a detached panel.
static bool PendingWindowActivity(GLFWwindow* window) {
    if (glfwWindowShouldClose(window) || glfwGetWindowAttrib(window, GLFW_ICONIFIED)) return true;
    for (const auto& event : ImGui::GetCurrentContext()->InputEventsQueue) {
        if (event.Type != ImGuiInputEventType_MouseViewport) return true;
    }
    int width, height;
    glfwGetWindowSize(window, &width, &height);
    const auto size = ImGui::GetIO().DisplaySize;
    if (size.x != width || size.y != height) return true;
    for (const auto* viewport : ImGui::GetPlatformIO().Viewports) {
        if (viewport != ImGui::GetMainViewport() &&
            (viewport->PlatformRequestClose || viewport->PlatformRequestResize || viewport->PlatformRequestMove))
            return true;
    }
    return false;
}

void CyxWizApp::HandleInput(unsigned& deferred_wakes) {
    double current_time = glfwGetTime();

    // Check for ACTUAL user activity (not just "ImGui wants input")
    ImGuiIO& io = ImGui::GetIO();

    // Check for real mouse movement (not just hovering)
    bool mouse_moved = io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f;
    bool mouse_clicked = io.MouseClicked[0] || io.MouseClicked[1] || io.MouseClicked[2];
    bool mouse_scrolled = io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f;

    // Check for any key/text input (ImGui 1.91+ compatible)
    bool key_pressed = !io.InputQueueCharacters.empty() ||
                       io.KeyCtrl || io.KeyShift || io.KeyAlt || io.KeySuper;

    bool has_activity = mouse_moved || mouse_clicked || mouse_scrolled || key_pressed;

    // Training, a plugin with something moving (a running simulation) and a
    // sound's playhead need the full frame rate without input.
    const auto needs_animation = [this] {
        return cyxwiz::TrainingManager::Instance().IsTrainingActive() ||
               cyxwiz::plugin::EnginePluginContext::FullFrameRateRequested() ||
               (main_window_ && main_window_->SoundPlaying());
    };
    const bool keep_full_rate = needs_animation();

    if (has_activity || keep_full_rate) {
        last_activity_time_ = current_time;
        is_idle_ = false;
    } else if (current_time - last_activity_time_ > IDLE_TIMEOUT) {
        is_idle_ = true;
    }

    // Pump even if rendering the last frame used the entire interval.
    // A click, resize or close must interrupt the wait before the next swap.
    if (is_idle_ && !glfwGetWindowAttrib(window_, GLFW_ICONIFIED)) {
        glfwPollEvents();
        if (cyxwiz::WaitForIdleFrame(last_frame_time_ + IDLE_FRAME_TIME, glfwGetTime, glfwWaitEventsTimeout,
                                     [&] { return PendingWindowActivity(window_) || needs_animation(); },
                                     deferred_wakes)) {
            last_activity_time_ = glfwGetTime();
            is_idle_ = false;
        }
    }

    const bool focused = glfwGetWindowAttrib(window_, GLFW_FOCUSED) != 0 || gui::SeparateWindowFocused();
    const bool minimised = glfwGetWindowAttrib(window_, GLFW_ICONIFIED) != 0;

    // One decision for the frame (core/frame_pace.h). Every change is noted
    // for Monitor > Frames and, when the switch is on, logged: idle, not in
    // front and minimised alike.
    const cyxwiz::FramePace pace = cyxwiz::PaceOf(minimised, is_idle_, keep_full_rate, focused);
    if (pace != cyxwiz::CurrentFramePace()) {
        cyxwiz::CurrentFramePaceSlot().store(pace, std::memory_order_relaxed);
        if (log_idle_transitions_) spdlog::info("Frame rate: {}", cyxwiz::PaceText(pace));
    }

    switch (pace) {
        case cyxwiz::FramePace::Idle:  // events pumped up to the idle deadline above
            break;
        case cyxwiz::FramePace::NotInFront:
            // Another window has focus: 30 frames a second is plenty for a
            // training chart in the background (TOFIX129 step 0.7).
            glfwWaitEventsTimeout(UNFOCUSED_FRAME_TIME);
            break;
        case cyxwiz::FramePace::Minimised:  // the run loop waits and skips the frame
        case cyxwiz::FramePace::Full:
            glfwPollEvents();
            break;
    }
}

void CyxWizApp::Update(float delta_time) {
    (void)delta_time;

    // Update components
    if (job_manager_) {
        job_manager_->Update();
    }

    // Process async task completion callbacks
    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    // Dataset changes (loaded, replaced, removed) to their subscribers, on this thread.
    // Each change is logged once (one subscriber for the app's lifetime), with
    // its bytes and what loaded data holds after the batch (one report a batch).
    static std::vector<cyxwiz::DatasetChange> catalog_changes;
    static const int catalog_log = cyxwiz::DatasetCatalog::Instance().Subscribe(
        {}, [](const cyxwiz::DatasetChange& c) { catalog_changes.push_back(c); });
    (void)catalog_log;
    cyxwiz::DatasetCatalog::Instance().Pump();
    if (!catalog_changes.empty()) {
        const cyxwiz::LoadedDataReport loaded = cyxwiz::DataRegistry::Instance().LoadedData();
        const cyxwiz::MemoryStats fmt;
        for (const auto& c : catalog_changes) {
            const char* what = c.kind == cyxwiz::DatasetChange::Kind::Added      ? "added"
                               : c.kind == cyxwiz::DatasetChange::Kind::Replaced ? "replaced"
                                                                                 : "removed";
            const auto it = std::find_if(loaded.entries.begin(), loaded.entries.end(),
                                         [&c](const cyxwiz::LoadedDataEntry& e) { return e.name == c.name; });
            std::string bytes;
            if (it != loaded.entries.end())
                bytes = ", " + fmt.FormatBytes(it->memory_bytes) + " in memory" +
                        (it->shared_bytes ? " (" + fmt.FormatBytes(it->shared_bytes) + " shared)" : "") +
                        (it->disk_bytes ? ", " + fmt.FormatBytes(it->disk_bytes) + " on disk" : "");
            spdlog::debug("Dataset catalog: {} '{}' ({}, {} rows{}, generation {})", what, c.name,
                          cyxwiz::StorageText(c.entry.storage), c.entry.rows, bytes, c.generation);
        }
        spdlog::debug("Loaded data: {} dataset{}, {} in memory, {} on disk; Arrow holds {} (peak {})",
                      loaded.entries.size(), loaded.entries.size() == 1 ? "" : "s", fmt.FormatBytes(loaded.memory_bytes), fmt.FormatBytes(loaded.disk_bytes),
                      fmt.FormatBytes(static_cast<size_t>(loaded.arrow_pool_bytes)),
                      fmt.FormatBytes(static_cast<size_t>(loaded.arrow_pool_peak_bytes)));
        catalog_changes.clear();
    }
}

void CyxWizApp::RenderPythonWait() {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::Begin("##python_wait", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoMove);
    cyxwiz::ui::StatusText(cyxwiz::ui::Status::Verifying, "Checking Python before opening the workspace...");
    ImGui::End();
}

void CyxWizApp::Render() {
    RefreshFontRasterizerDensity();
    // Interface text size changed in Preferences > Appearance: new fonts
    // are built between frames.
    if (gui::ConsumeFontRebuildRequest()) {
        spdlog::info("Interface text size changed; rebuilding font atlas");
        RebuildFontAtlas();
    }

    // Start ImGui frame
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    // As the window minimises or comes back it can have no size while it no
    // longer counts as minimised. A frame drawn then would fit the docked
    // panels to nothing, and that layout would be saved.
    const ImVec2 window_size = ImGui::GetIO().DisplaySize;
    if (window_size.x <= 0.0f || window_size.y <= 0.0f) return;
    ImGui::NewFrame();
    // The keyboard cursor (the outline Alt, Tab or an arrow key turns on) hides
    // on any mouse click: ImGui hides it on a left click only, so a menu opened
    // by right-click after Alt showed its first item outlined.
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) || ImGui::IsMouseClicked(ImGuiMouseButton_Middle))
        ImGui::SetNavCursorVisible(false);
    // Every chart draws in the Engine's ImPlot context. A panel that swapped
    // it (the Data Studio Visualizer once made its own and left it current)
    // is put right here, once per frame, and named in the log once.
    if (ImPlot::GetCurrentContext() != implot_context_) {
        static bool reported = false;
        if (!reported) {
            spdlog::error("ImPlot context was replaced by a panel; restoring the Engine's");
            reported = true;
        }
        ImPlot::SetCurrentContext(implot_context_);
    }
    // Plot colours follow the theme tokens (TOFIX134 P1).
    cyxwiz::plot::ApplyPlotStyle();

    // Python scan and dialog (TOFIX129 A2-3).
    if (python_setup_) {
        python_setup_->Poll();
        if (start_page_) {
            const auto view = python_setup_->View();
            cyxwiz::StartPage::PythonStatus status;
            status.text = view.chip;
            status.level = view.level;
            status.on_click = [this]() { python_setup_->Open(); };
            start_page_->SetPythonStatus(std::move(status));
        }
        python_setup_->Render();
        if (!python_configured_ && python_setup_->Settled()) python_configured_ = true;
        // A project was chosen before the scan finished: say why the
        // workspace has not opened yet.
        if (!start_page_ && project_selected_ && python_setup_->Scanning()) RenderPythonWait();
    }

    // Render start page if active
    if (start_page_) {
        bool page_still_active = start_page_->Render();

        if (!page_still_active) {
            // Start page completed or user wants to exit
            auto result = start_page_->GetResult();

            if (result == cyxwiz::StartPage::Result::ProjectSelected) {
                spdlog::debug("Project selected from start page");
                startup_project_path_ = start_page_->GetSelectedProjectPath();
                startup_project_from_command_line_ = false;
                if (!startup_graph_from_command_line_) startup_graph_path_.clear();  // as below
                project_selected_ = true;
                start_page_.reset();

            } else if (result == cyxwiz::StartPage::Result::ExampleGraphSelected) {
                spdlog::info("Starter graph selected from start page");
                startup_project_path_.clear();
                startup_graph_path_ = start_page_->GetSelectedGraphPath();
                startup_graph_from_command_line_ = false;
                project_selected_ = true;
                start_page_.reset();

            } else if (result == cyxwiz::StartPage::Result::ContinueWithout) {
                spdlog::info("User chose to continue without project");
                startup_project_path_ = "";  // No project
                // A graph named on the command line still opens (cyxwiz-engine graph.cyxgraph)
                if (!startup_graph_from_command_line_) startup_graph_path_.clear();
                project_selected_ = true;    // But allow main window to open
                start_page_.reset();

            }
        }
    }

    // Create main window once Python is configured and project is selected
    if (python_configured_ && project_selected_ && !main_window_) {
        spdlog::debug("Creating main window with project: {}", startup_project_path_);

        main_window_ = std::make_unique<gui::MainWindow>();
        OpenStartupProjectIfRequested();
        OpenStartupGraphIfRequested();
        for (const auto& script : command_line_scripts_) main_window_->OpenScriptFile(script);
        command_line_scripts_.clear();
        grpc_client_ = std::make_unique<network::GRPCClient>();
        job_manager_ = std::make_unique<network::JobManager>(grpc_client_.get());

        // Connect network components to main window
        main_window_->SetNetworkComponents(grpc_client_.get(), job_manager_.get());

        // Connect debug logging flags to main window (for View menu toggles)
        main_window_->SetIdleLogPtr(&log_idle_transitions_);

        // Set exit request callback (triggered by File > Exit menu)
        main_window_->SetExitRequestCallback([this]() {
            spdlog::info("Exit requested via menu");
            glfwSetWindowShouldClose(window_, GLFW_TRUE);
        });

        // Runtime startup evidence is already captured by the core spdlog
        // sink. The Commands transcript is reserved for interactive output.
        spdlog::debug("Console panel initialized; runtime logs available");

        // Sign in where the config says (servers.cyxwiz, else auth.api_url).
        // The Engine used to sign in at the built-in 127.0.0.1:3002 whatever
        // the config named (TOFIX168).
        auto& auth = cyxwiz::auth::AuthClient::Instance();
        auth.SetApiBaseUrl(cyxwiz::core::EngineConfig::Instance().GetAuthApiUrl());
        // Restore saved auth session
        if (auth.LoadSavedSession()) {
            spdlog::info("Auth session restored for: {}", auth.GetUserInfo().email);
        }

    }

    // Render main window (with docking)
    if (main_window_) {
        UpdateWindowTitle();
        ImGuiErrorRecoveryState before;
        ImGui::ErrorRecoveryStoreState(&before);
        std::string failure;
        try {
            main_window_->Render();
        } catch (const std::exception& e) {
            failure = e.what();
        } catch (...) {
            failure = "unknown exception";
        }
        if (!failure.empty()) {
            CloseScopesLeftOpen(before);
            // Once per message, then a count every 10 s: a widget that throws
            // throws every frame.
            const auto now = std::chrono::steady_clock::now();
            ++render_failures_;
            if (failure != render_failure_ || now - render_failure_logged_ > std::chrono::seconds(10)) {
                if (failure == render_failure_)
                    spdlog::error("Exception in main_window_->Render() again ({} frames): {}", render_failures_, failure);
                else
                    spdlog::error("Exception in main_window_->Render(): {}", failure);
                render_failure_ = failure;
                render_failure_logged_ = now;
                render_failures_ = 0;
            }
        }
    }

    // Handle close confirmation dialogs
    HandleCloseRequest();

    // Rendering
    ImGui::Render();
    int display_w, display_h;
    glfwGetFramebufferSize(window_, &display_w, &display_h);
    glViewport(0, 0, display_w, display_h);
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // Safely render ImGui draw data with null check
    ImDrawData* draw_data = ImGui::GetDrawData();
    if (draw_data != nullptr) {
        ImGui_ImplOpenGL3_RenderDrawData(draw_data);
        cyxwiz::plot::CompletePlotCaptures(ImGui::GetMainViewport());  // plot images asked for this frame
    } else {
        spdlog::error("ImGui::GetDrawData() returned nullptr - skipping render");
    }

    // Update and Render additional Platform Windows
    ImGuiIO& io = ImGui::GetIO();
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
        GLFWwindow* backup_current_context = glfwGetCurrentContext();
        ImGui::UpdatePlatformWindows();
        ImGui::RenderPlatformWindowsDefault();
        glfwMakeContextCurrent(backup_current_context);
    }

    glfwSwapBuffers(window_);
}

void CyxWizApp::Shutdown() {
    spdlog::info("Shutting down application...");

    // Stop scripts, model downloads and the inference server first; this call
    // was dropped from Shutdown in b4599389 and is restored here.
    if (main_window_) {
        main_window_->PrepareForShutdown();
    }

    // Background work stops before the UI it reports to is destroyed: queued
    // tasks retire, running tasks are asked to stop, stale main-thread
    // delivery is discarded. Bounded, so a task that ignores cancellation
    // cannot hang exit; the process ends with _exit below regardless.
    const auto tasks =
        cyxwiz::AsyncTaskManager::Instance().Shutdown(std::chrono::seconds(5));
    if (!tasks.drained) {
        spdlog::warn("Shutdown continues with {} background task(s) still running",
                     tasks.unfinished_tasks.size());
    }

    // Cleanup components
    job_manager_.reset();
    grpc_client_.reset();
    main_window_.reset();

    // Cleanup OpenGL resources BEFORE ImGui shutdown
    // TextureManager uses OpenGL calls that require valid ImGui/GL state
    cyxwiz::TextureManager::Instance().DeleteAllTextures();

    // Cleanup ImGui
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImNodes::DestroyContext();  // Cleanup ImNodes context
    ImPlot3D::DestroyContext();
    ImPlot::DestroyContext(implot_context_);  // the Engine's context, whatever is current
    implot_context_ = nullptr;
    ImGui::DestroyContext();

    // Cleanup GLFW
    if (window_) {
        glfwDestroyWindow(window_);
    }
    glfwTerminate();

    spdlog::info("Application shut down complete");

    // Use _exit() to skip static destruction - many singletons have destructors
    // that try to log or use resources that are already destroyed.
    // This is safe because all important cleanup is already done above.
    _exit(0);
}

float CyxWizApp::DetectFontRasterizerDensity(bool log_metrics) const {
    int window_width = 0;
    int window_height = 0;
    int framebuffer_width = 0;
    int framebuffer_height = 0;
    if (window_) {
        glfwGetWindowSize(window_, &window_width, &window_height);
        glfwGetFramebufferSize(window_, &framebuffer_width, &framebuffer_height);
    }

    float density = 1.0f;
#if defined(__APPLE__) || defined(__linux__)
    const bool has_valid_dimensions =
        window_width > 0 && window_height > 0 && framebuffer_width > 0 &&
        framebuffer_height > 0;
    density = has_valid_dimensions
                  ? cyxwiz::gui::CalculateFramebufferDensity(
                        window_width, window_height, framebuffer_width,
                        framebuffer_height)
                  : font_rasterizer_density_;
#endif

    if (log_metrics) {
        spdlog::debug(
            "Display metrics: logical={}x{} framebuffer={}x{} font_density={:.2f}x",
            window_width, window_height, framebuffer_width, framebuffer_height,
            density);
    }
    return density;
}

void CyxWizApp::RefreshFontRasterizerDensity() {
#if defined(__APPLE__) || defined(__linux__)
    const float detected_density = DetectFontRasterizerDensity(false);
    if (!cyxwiz::gui::HasMaterialFontDensityChange(
            font_rasterizer_density_, detected_density)) {
        return;
    }

    ImGuiIO& io = ImGui::GetIO();
    if (io.Fonts->Locked) {
        spdlog::warn("Deferring font atlas density change while atlas is locked");
        return;
    }

    spdlog::info("Display density changed from {:.2f}x to {:.2f}x; rebuilding font atlas",
                 font_rasterizer_density_, detected_density);
    font_rasterizer_density_ = detected_density;
    RebuildFontAtlas();
#endif
}

void CyxWizApp::RebuildFontAtlas() {
    ImGuiIO& io = ImGui::GetIO();
    if (io.Fonts->Locked) {
        spdlog::warn("Deferring font atlas rebuild while the atlas is locked");
        return;
    }
    ImGui_ImplOpenGL3_DestroyFontsTexture();
    io.FontDefault = nullptr;
    cyxwiz::gui::ClearEditorMonoFonts();
    cyxwiz::ui::ClearFonts();
    gui::ClearNodeIconFonts();
    font_regular_ = nullptr;
    font_medium_ = nullptr;
    font_bold_ = nullptr;
    font_mono_ = nullptr;
    font_mono_bold_ = nullptr;
    io.Fonts->Clear();
    LoadFonts(io);
    if (!ImGui_ImplOpenGL3_CreateFontsTexture()) {
        spdlog::error("Failed to upload rebuilt font atlas texture");
    }
}

void CyxWizApp::LoadFonts(ImGuiIO& io) {
    // Glyphs are pixel-snapped and every line of text starts on a whole pixel,
    // so oversampling buys nothing: at 3 x 2 the atlas was 4096 x 8192 (128 MB
    // on the GPU), at 1 x 1 it is 2048 x 4096 with the same text (owner
    // decision 2026-11-12, compared side by side). High-DPI screens raise
    // RasterizerDensity instead.
    ImFontConfig font_config;
    font_config.OversampleH = 1;
    font_config.OversampleV = 1;
    font_config.PixelSnapH = true;
    font_config.RasterizerDensity = font_rasterizer_density_;
    // The text the Engine writes: Latin, Greek (σ λ), then punctuation (… – — ‘ ’ “ ”),
    // superscripts (⁻¹), arrows (→) and maths signs (≤ ≥ ≈ − ∞). ImGui's default stops
    // at Latin-1, which drew those as "?".
    static const ImWchar text_ranges[] = {0x0020, 0x017F, 0x0370, 0x03FF, 0x2000, 0x209F, 0x2190, 0x21FF, 0x2200, 0x22FF, 0};
    font_config.GlyphRanges = text_ranges;

    // The fonts ship beside the Engine; a macOS app bundle keeps them in
    // Contents/Resources, a Linux build tree in the source folder. Never the
    // working folder (Python script runs move it to the project).
    const auto exe_dir = cyxwiz::core::ExecutableDirectory();
    std::vector<std::string> font_paths;
    for (const auto& dir : {exe_dir / "resources" / "fonts", exe_dir / ".." / "Resources" / "fonts",
                            exe_dir / ".." / "resources" / "fonts",
                            exe_dir / ".." / ".." / ".." / "cyxwiz-engine" / "resources" / "fonts"}) {
        font_paths.push_back(dir.lexically_normal().string() + "/");
    }

    std::string font_base_path;
    if (!resolved_font_base_path_.empty() &&
        std::filesystem::exists(resolved_font_base_path_ + "Inter-Regular.ttf")) {
        font_base_path = resolved_font_base_path_;
    }
    for (const auto& path : font_paths) {
        if (!font_base_path.empty()) break;
        std::string test_path = path + "Inter-Regular.ttf";
        spdlog::debug("Checking font path: {}", test_path);
        if (std::filesystem::exists(test_path)) {
            std::error_code ec;
            const auto absolute = std::filesystem::absolute(path, ec);
            font_base_path = ec ? path : absolute.string();
            if (!font_base_path.empty() && font_base_path.back() != '/' &&
                font_base_path.back() != '\\') {
                font_base_path += '/';
            }
            resolved_font_base_path_ = font_base_path;
            spdlog::debug("Found fonts at: {}", font_base_path);
            break;
        }
    }

    if (font_base_path.empty()) {
        spdlog::warn("Custom fonts not found beside the Engine ({}), using default ImGui font", exe_dir.string());
        io.Fonts->AddFontDefault(&font_config);
        return;
    }

    spdlog::debug("Loading fonts from: {}", font_base_path);

    // Define font sizes (scaled for high DPI)
    // Interface text size (Preferences > Appearance): 13, 15, 17 or 20 px.
    const float base_font_size = static_cast<float>(gui::UiTextPixels());
    const float mono_font_size = 14.0f;

    // Load Inter font family (UI font)
    std::string inter_regular = font_base_path + "Inter-Regular.ttf";
    std::string inter_medium = font_base_path + "Inter-Medium.ttf";
    std::string inter_bold = font_base_path + "Inter-Bold.ttf";

    // Load JetBrains Mono (code font)
    std::string mono_regular = font_base_path + "JetBrainsMono-Regular.ttf";
    std::string mono_bold = font_base_path + "JetBrainsMono-Bold.ttf";

    std::string terminal_symbol_fallback;
#ifdef _WIN32
    wchar_t windows_directory[MAX_PATH]{};
    const UINT windows_directory_length =
        GetWindowsDirectoryW(windows_directory, MAX_PATH);
    if (windows_directory_length > 0 && windows_directory_length < MAX_PATH) {
        const auto candidate = std::filesystem::path(windows_directory) /
                               "Fonts" / "seguisym.ttf";
        if (std::filesystem::is_regular_file(candidate))
            terminal_symbol_fallback = candidate.string();
    }
#endif

    // FontAwesome icon font
    std::string fa_solid = font_base_path + "fa-solid-900.ttf";

    // Icon font glyph ranges (FontAwesome 6)
    static const ImWchar icon_ranges[] = { 0xe000, 0xf8ff, 0 };

    // Icon font config (for merging), pixel-snapped like the text
    ImFontConfig icon_config;
    icon_config.MergeMode = true;
    icon_config.PixelSnapH = true;
    icon_config.OversampleH = 1;
    icon_config.OversampleV = 1;
    icon_config.RasterizerDensity = font_rasterizer_density_;
    icon_config.GlyphMinAdvanceX = base_font_size;  // Make icons monospaced

    // Arabic letters and their joined forms (Noto Sans Arabic, OFL), merged
    // into each interface font: Inter has none, so Arabic data was drawn as
    // "?". core::DisplayText gives the joined forms and the right-to-left
    // order; the ranges are the letters and the forms it uses.
    static const ImWchar arabic_ranges[] = {0x0600, 0x06FF, 0x0750, 0x077F, 0xFB50, 0xFBFF, 0xFE70, 0xFEFF, 0};
    const std::string arabic_font = font_base_path + "NotoSansArabic-Regular.ttf";
    const bool has_arabic_font = std::filesystem::exists(arabic_font);
    ImFontConfig arabic_config;
    arabic_config.MergeMode = true;
    arabic_config.PixelSnapH = true;
    arabic_config.OversampleH = 1;
    arabic_config.OversampleV = 1;
    arabic_config.RasterizerDensity = font_rasterizer_density_;
    // A font's pixel size is its ascent plus descent: 1.21 em for Inter, 2.11
    // for Noto Sans Arabic, so at the same size Arabic was drawn at 57% of
    // Inter's scale (small on screen). Its letters span -0.42 to 1.01 em, more
    // than Inter's line (-0.24 to 0.97): 1.48 times the size fits them in the
    // line, lifted by 0.095 of the size, so nothing is cut at the bottom.
    const auto merge_arabic = [&](float font_size) {
        if (!has_arabic_font) return;
        arabic_config.GlyphOffset.y = -std::round(font_size * 0.095f);
        io.Fonts->AddFontFromFileTTF(arabic_font.c_str(), std::round(font_size * 1.48f), &arabic_config, arabic_ranges);
    };
    if (!has_arabic_font) spdlog::warn("Arabic font not found ({}): Arabic text is drawn as '?'", arabic_font);

    // Load regular font (this becomes the default)
    if (std::filesystem::exists(inter_regular)) {
        font_regular_ = io.Fonts->AddFontFromFileTTF(inter_regular.c_str(), base_font_size, &font_config);
        if (font_regular_) {
            spdlog::debug("Loaded Inter-Regular ({}px)", base_font_size);

            // Merge FontAwesome icons into regular font
            if (std::filesystem::exists(fa_solid)) {
                io.Fonts->AddFontFromFileTTF(fa_solid.c_str(), base_font_size - 1.0f, &icon_config, icon_ranges);
                spdlog::debug("Merged FontAwesome icons into regular font");
            }
            merge_arabic(base_font_size);
        }
    }

    // Load medium font
    if (std::filesystem::exists(inter_medium)) {
        font_medium_ = io.Fonts->AddFontFromFileTTF(inter_medium.c_str(), base_font_size, &font_config);
        if (font_medium_) {
            spdlog::debug("Loaded Inter-Medium ({}px)", base_font_size);

            // Merge FontAwesome icons
            if (std::filesystem::exists(fa_solid)) {
                io.Fonts->AddFontFromFileTTF(fa_solid.c_str(), base_font_size - 1.0f, &icon_config, icon_ranges);
            }
            merge_arabic(base_font_size);
        }
    }

    // Heading font: Inter-Medium at a larger size, for section and dialog
    // titles (TOFIX129). Screens get it through cyxwiz::ui::GetFont.
    const float heading_font_size = std::round(base_font_size * 1.35f);
    if (std::filesystem::exists(inter_medium)) {
        ImFont* heading = io.Fonts->AddFontFromFileTTF(inter_medium.c_str(), heading_font_size, &font_config);
        if (heading) {
            spdlog::debug("Loaded Inter-Medium heading ({}px)", heading_font_size);
            if (std::filesystem::exists(fa_solid)) {
                icon_config.GlyphMinAdvanceX = heading_font_size;
                io.Fonts->AddFontFromFileTTF(fa_solid.c_str(), heading_font_size - 1.0f, &icon_config, icon_ranges);
                icon_config.GlyphMinAdvanceX = base_font_size;
            }
            merge_arabic(heading_font_size);
            cyxwiz::ui::RegisterFont(cyxwiz::ui::Font::Heading, heading);
        }
    }

    // Load bold font
    if (std::filesystem::exists(inter_bold)) {
        font_bold_ = io.Fonts->AddFontFromFileTTF(inter_bold.c_str(), base_font_size, &font_config);
        if (font_bold_) {
            spdlog::debug("Loaded Inter-Bold ({}px)", base_font_size);

            // Merge FontAwesome icons
            if (std::filesystem::exists(fa_solid)) {
                io.Fonts->AddFontFromFileTTF(fa_solid.c_str(), base_font_size - 1.0f, &icon_config, icon_ranges);
            }
            merge_arabic(base_font_size);
        }
    }

    // Load monospace editor fonts as real atlas sizes. Runtime scaling blurs text.
    auto merge_code_icons = [&](float font_size) {
        if (std::filesystem::exists(fa_solid)) {
            icon_config.GlyphMinAdvanceX = font_size;
            io.Fonts->AddFontFromFileTTF(fa_solid.c_str(), font_size - 1.0f, &icon_config, icon_ranges);
            icon_config.GlyphMinAdvanceX = base_font_size;
        }
    };

    if (std::filesystem::exists(mono_regular)) {
        for (size_t i = 0; i < cyxwiz::gui::kEditorFontScales.size(); ++i) {
            const float scale = cyxwiz::gui::kEditorFontScales[i];
            const float pixel_size = cyxwiz::gui::kEditorMonoFontPixels[i];
            ImFont* mono_font = cyxwiz::gui::AddTerminalCapableMonoFont(
                io.Fonts, mono_regular.c_str(),
                terminal_symbol_fallback.empty()
                    ? nullptr
                    : terminal_symbol_fallback.c_str(),
                pixel_size, &font_config);
            if (mono_font) {
                cyxwiz::gui::RegisterEditorMonoFont(scale, mono_font);
                if (i == 0) {
                    font_mono_ = mono_font;
                }
                spdlog::debug("Loaded JetBrainsMono-Regular ({}px) for editor scale {}", pixel_size, scale);
                merge_code_icons(pixel_size);
            }
        }
    }

    // Load monospace bold font
    if (std::filesystem::exists(mono_bold)) {
        font_mono_bold_ = io.Fonts->AddFontFromFileTTF(mono_bold.c_str(), mono_font_size, &font_config);
        if (font_mono_bold_) {
            spdlog::debug("Loaded JetBrainsMono-Bold ({}px)", mono_font_size);

            // Merge FontAwesome icons
            if (std::filesystem::exists(fa_solid)) {
                icon_config.GlyphMinAdvanceX = mono_font_size;
                io.Fonts->AddFontFromFileTTF(fa_solid.c_str(), mono_font_size - 1.0f, &icon_config, icon_ranges);
            }
        }
    }

    // If no fonts were loaded, add default
    if (!font_regular_) {
        spdlog::warn("Failed to load Inter-Regular, using default font");
        io.Fonts->AddFontDefault(&font_config);
    }

    io.FontDefault = font_regular_;
    cyxwiz::ui::RegisterFont(cyxwiz::ui::Font::Regular, font_regular_);
    cyxwiz::ui::RegisterFont(cyxwiz::ui::Font::Medium, font_medium_);
    cyxwiz::ui::RegisterFont(cyxwiz::ui::Font::Bold, font_bold_);

    // The other icon packs (the Studio's Node Icon Pack choice) draw only the
    // canvas's node icons, each with a font of its own: merged into the
    // interface font after Font Awesome, every codepoint the two share showed
    // Font Awesome's glyph. The atlas keeps the few dozen glyphs a pack's node
    // icons use, not its whole range; the ranges live until the atlas is built.
    static const std::array<gui::IconPack, 5> extra_packs = {
        gui::IconPack::Tabler, gui::IconPack::Remix, gui::IconPack::Lucide,
        gui::IconPack::Iconoir, gui::IconPack::Phosphor};
    static std::array<std::vector<ImWchar>, extra_packs.size()> pack_ranges;
    ImFontConfig pack_config = icon_config;
    pack_config.MergeMode = false;
    for (size_t i = 0; i < extra_packs.size(); ++i) {
        const gui::IconPack pack = extra_packs[i];
        const std::string file = font_base_path + gui::NodeIconFontFile(pack);
        if (!std::filesystem::exists(file)) continue;
        if (pack_ranges[i].empty()) pack_ranges[i] = gui::NodeIconGlyphRanges(pack);
        ImFont* pack_font = io.Fonts->AddFontFromFileTTF(file.c_str(), base_font_size - 1.0f, &pack_config,
                                                         pack_ranges[i].data());
        gui::RegisterNodeIconFont(pack, pack_font);
        if (pack_font) spdlog::debug("Loaded node icon pack font {}", gui::NodeIconFontFile(pack));
    }

    // Build font atlas
    spdlog::debug("Building font atlas...");
    spdlog::default_logger()->flush();  // Force flush before potential crash
    io.Fonts->Build();
    spdlog::debug("Font atlas built: {} x {} px ({:.1f} MB as RGBA), {} fonts, {:.2f}x rasterizer density",
                  io.Fonts->TexWidth, io.Fonts->TexHeight,
                  static_cast<double>(io.Fonts->TexWidth) * io.Fonts->TexHeight * 4.0 / (1024.0 * 1024.0),
                  io.Fonts->Fonts.Size, font_rasterizer_density_);
}
