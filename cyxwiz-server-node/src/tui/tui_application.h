// tui_application.h - FTXUI-based terminal user interface with tab navigation
#pragma once

#include "core/node_status.h"

#include <atomic>
#include <thread>
#include <memory>
#include <vector>
#include <string>
#include <deque>
#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>

namespace cyxwiz::servernode::ipc {
    class DaemonClient;
}

namespace cyxwiz::servernode::tui {

// View tabs matching GUI sidebar
enum class TUIView {
    Dashboard = 0,
    Jobs,
    Settings,
    Logs,
    COUNT
};

// Per-device metrics for multi-GPU display
struct DeviceMetrics {
    int id = 0;
    std::string name;
    float utilization = 0.0f;
    size_t vram_used = 0;
    size_t vram_total = 0;
    float temperature = 0.0f;
    bool in_use = false;
    std::string assigned_job;
};

// Job info for display
struct TUIJobInfo {
    std::string id;
    std::string type;
    std::string status;
    float progress = 0.0f;
    int current_epoch = 0;
    int total_epochs = 0;
    double loss = 0.0;
    double accuracy = 0.0;
    std::string device;
};

// Log entry
struct LogEntry {
    std::string timestamp;
    std::string level;
    std::string message;
};

class TUIApplication {
public:
    TUIApplication(int argc, char** argv,
                   std::shared_ptr<ipc::DaemonClient> daemon_client = nullptr);
    ~TUIApplication();

    void Run();
    void Stop();

private:
    // Main UI creation
    ftxui::Component CreateUI();
    ftxui::Component CreateTabBar();
    ftxui::Component CreateStatusBar();

    // View creators (now return interactive components)
    ftxui::Component CreateDashboardView();
    ftxui::Component CreateJobsView();
    ftxui::Component CreateSettingsView();
    ftxui::Component CreateLogsView();

    // Dashboard components
    ftxui::Element RenderResourceGauges();
    ftxui::Element RenderDeviceList();
    ftxui::Element RenderActiveJobs();

    // Jobs components
    ftxui::Element RenderJobsList();
    ftxui::Element RenderJobDetails();

    // Actions
    void CancelSelectedJob();
    void TestConnection();
    void ClearLogs();
    void Reconnect();

    // Data refresh
    void RefreshLoop();
    void RefreshMetrics();
    void RefreshJobs();
    void RefreshLogs();

    // Input handling
    bool HandleGlobalInput(ftxui::Event event);

    // State
    std::atomic<bool> running_{false};
    std::thread refresh_thread_;
    int argc_;
    char** argv_;

    // Daemon client
    std::shared_ptr<ipc::DaemonClient> daemon_client_;

    // Current view
    int current_view_ = 0;
    std::vector<std::string> view_names_ = {
        "Dashboard", "Jobs", "Settings", "Logs"
    };

    // Cached metrics
    float cpu_usage_ = 0.0f;
    float gpu_usage_ = 0.0f;
    float ram_usage_ = 0.0f;
    float ram_used_gb_ = 0.0f;
    float ram_total_gb_ = 0.0f;
    float vram_usage_ = 0.0f;
    bool connected_ = false;
    core::NodeStatus node_status_;  // written and read on the screen's thread
    std::string node_id_ = "unknown";

    // Multi-GPU data
    std::vector<DeviceMetrics> devices_;

    // Jobs data
    std::vector<TUIJobInfo> jobs_;
    int selected_job_ = 0;

    // Logs data
    std::deque<LogEntry> logs_;
    static constexpr size_t MAX_LOGS = 500;
    int log_scroll_ = 0;
    int log_level_filter_ = 0;  // 0=All, 1=Error, 2=Warn, 3=Info, 4=Debug

    // Settings, as shown
    std::string daemon_address_ = "localhost:50054";
    std::string node_name_ = "";
    int max_concurrent_jobs_ = 4;
    std::string central_server_address_ = "localhost:50051";

    // UI state
    std::string status_message_;
    std::string error_message_;

    // Screen reference for refresh
    ftxui::ScreenInteractive* screen_ = nullptr;
};

} // namespace cyxwiz::servernode::tui
