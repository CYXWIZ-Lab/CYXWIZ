// tui_application.h - FTXUI-based terminal user interface with tab navigation
#pragma once

#include "core/node_status.h"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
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
    std::int64_t at = 0;
    std::uint64_t number = 0;  // counts up while the node runs
    std::string timestamp;     // `at`, to read
    std::string level;
    std::string message;
};

// What the screen shows, as the node last said it
struct Shown {
    float cpu_usage = 0.0f;
    float gpu_usage = 0.0f;
    float ram_usage = 0.0f;
    float vram_usage = 0.0f;
    bool node_answers = false;
    bool connected = false;  // to the central server
    std::string central_server;
    core::NodeStatus node_status;
    std::string node_id;
    std::vector<DeviceMetrics> devices;
    std::vector<TUIJobInfo> jobs;
    std::vector<LogEntry> logs;
};

// Two threads: the screen's draws and takes the keys; the node's is the only one
// that talks to the node. They meet in OnScreen and Ask.
class TUIApplication {
public:
    explicit TUIApplication(std::shared_ptr<ipc::DaemonClient> daemon_client = nullptr);
    ~TUIApplication();

    void Run();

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

    void Stop();

    // On the node's thread
    void NodeLoop();
    void Refresh();
    void OnScreen(std::function<void()> change);  // a change of what is shown
    void Say(bool good, const std::string& words);

    // On the screen's thread: a task for the node, and a refresh after it
    void Ask(std::function<void()> task);

    // Input handling
    bool HandleGlobalInput(ftxui::Event event);

    std::thread node_thread_;
    std::mutex mutex_;  // running_, asked_
    std::condition_variable asked_or_over_;
    bool running_ = false;
    std::deque<std::function<void()>> asked_;

    // Daemon client
    std::shared_ptr<ipc::DaemonClient> daemon_client_;

    // Current view
    int current_view_ = 0;
    std::vector<std::string> view_names_ = {
        "Dashboard", "Jobs", "Settings", "Logs"
    };

    Shown shown_;  // the screen's thread only, as all below
    int selected_job_ = 0;
    std::string asked_to_stop_;  // the job whose end needs one more press
    std::uint64_t cleared_number_ = 0;  // log lines up to this one are not shown any more
    std::int64_t cleared_at_ = 0;       // when it came, by the node's clock
    int log_level_filter_ = 0;     // 0=All, 1=Error, 2=Warn, 3=Info, 4=Debug

    // Settings, as shown
    std::string daemon_address_ = "localhost:50054";
    std::string node_name_ = "";
    int max_concurrent_jobs_ = 4;
    std::string central_server_address_ = "localhost:50051";

    // UI state
    std::string status_message_;
    std::string error_message_;

    // While Run() runs
    ftxui::ScreenInteractive* screen_ = nullptr;
};

} // namespace cyxwiz::servernode::tui
