#pragma once

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "core/app_activity.h"

struct GLFWwindow;
struct ImPlotContext;
struct ImGuiIO;
struct ImFont;

namespace cyxwiz {
    class PythonSetupDialog;
    class StartPage;
}

namespace gui {
    class MainWindow;
}

namespace network {
    class GRPCClient;
    class JobManager;
}

class CyxWizApp {
public:
    CyxWizApp(int argc, char** argv);
    ~CyxWizApp();

    int Run();
    [[noreturn]] void Shutdown();

private:
    bool Initialize();
    void ReleaseGraphics();
    void ProcessCommandLine(int argc, char** argv);
    void OpenStartupProjectIfRequested();
    void OpenStartupGraphIfRequested();
    // Every frame: the title follows the open project (set only on a change).
    void UpdateWindowTitle();
    void RenderPythonWait();
    void MainLoop();
    void HandleInput();
    void Update(float delta_time);
    void Render();
    void LoadFonts(ImGuiIO& io);
    float DetectFontRasterizerDensity(bool log_metrics) const;
    void RefreshFontRasterizerDensity();
    void RebuildFontAtlas();

    GLFWwindow* window_;
    // The Engine's one ImPlot context (TOFIX134 P0 item 1): every chart
    // draws in it; it is the one destroyed at shutdown.
    ImPlotContext* implot_context_ = nullptr;
    std::unique_ptr<gui::MainWindow> main_window_;
    // The last exception out of a frame, logged once and then counted.
    std::string render_failure_;
    std::chrono::steady_clock::time_point render_failure_logged_{};
    int render_failures_ = 0;
    std::unique_ptr<network::GRPCClient> grpc_client_;
    std::unique_ptr<network::JobManager> job_manager_;

    bool running_;
    double last_frame_time_;
    std::string resolved_font_base_path_;  // absolute, found on first load
    std::string imgui_ini_path_;  // Store ini file path

    // Python scan on a worker plus the Python dialog (TOFIX129 A2-3).
    std::unique_ptr<cyxwiz::PythonSetupDialog> python_setup_;
    bool python_configured_ = false;

    // Start page (shown when no project was specified)
    std::unique_ptr<cyxwiz::StartPage> start_page_;
    bool project_selected_ = false;

    // Close confirmation state
    bool show_close_dialog_ = false;  // the one close dialog (TOFIX129 A2-2)
    std::string close_error_;
    bool force_close_ = false;
    // Close was chosen while a node step ran: the app closes when it ends.
    bool close_after_node_steps_ = false;

    // Close confirmation handling
    void HandleCloseRequest();
    bool ShouldPreventClose();
    bool HasUnsavedWork();
    // Preferences > General > When the Engine starts: the last project
    bool reopening_last_project_ = false;
    bool HasLoadedData();

    // Fonts
    ImFont* font_regular_ = nullptr;
    ImFont* font_medium_ = nullptr;
    ImFont* font_bold_ = nullptr;
    ImFont* font_mono_ = nullptr;
    ImFont* font_mono_bold_ = nullptr;
    float font_rasterizer_density_ = 1.0f;

    // On while a run or a task is active (Update)
    cyxwiz::AppActivity work_activity_;

    // Idle detection for GPU power saving
    double last_activity_time_ = 0.0;
    bool is_idle_ = false;
    static constexpr double IDLE_TIMEOUT = 1.0;  // Seconds before entering idle mode
    static constexpr double IDLE_FRAME_TIME = 0.1;  // 10 FPS when idle
    static constexpr double UNFOCUSED_FRAME_TIME = 1.0 / 30.0;  // 30 FPS when another window has focus
    static constexpr double MINIMISED_WAIT_TIME = 0.25;  // no frames while minimised; wake 4x a second

    // Debug logging flags (can be toggled via console commands)
    bool log_idle_transitions_ = false;  // Tools > Diagnostics > Log Frame-rate Changes (saved in MonitorConfig)

    // Startup project path (from command line)
    std::string window_title_;  // as last set
    std::string startup_project_path_;
    std::string startup_graph_path_;
    std::vector<std::string> command_line_scripts_;  // .py / .cyx files named on the command line
    // A .cyxgraph named on the command line opens attached to its file (Save
    // writes it); a start-page starter opens detached.
    bool startup_graph_from_command_line_ = false;
    bool startup_project_from_command_line_ = false;  // Else the start page opened it.
};
