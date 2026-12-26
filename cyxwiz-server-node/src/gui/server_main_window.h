// server_main_window.h - Main window with sidebar navigation
#pragma once

#include <memory>
#include <string>

namespace cyxwiz::servernode::ipc {
    class DaemonClient;
}

namespace cyxwiz::servernode::gui {

// Forward declarations for panels
class DashboardPanel;
class JobMonitorPanel;
class SettingsPanel;
class LogsPanel;
class LoginPanel;
class AccountSettingsPanel;
class HardwarePanel;
class AllocationPanel;

class ServerMainWindow {
public:
    explicit ServerMainWindow(ipc::DaemonClient* daemon_client = nullptr);
    ~ServerMainWindow();

    void Render();
    void ResetDockLayout();

private:
    void RenderDockSpace();
    void RenderSidebar();
    void RenderStatusBar();
    void RenderCurrentPanel();
    void BuildInitialDockLayout();

    // Sidebar items
    enum class SidebarItem {
        Dashboard = 0,
        Hardware,
        Allocation,
        Jobs,
        Settings,
        Logs,
        Account,
        COUNT
    };

    struct SidebarEntry {
        SidebarItem item;
        const char* icon;
        const char* label;
        const char* tooltip;
    };

    static const SidebarEntry sidebar_entries_[];

    // Panels
    std::unique_ptr<LoginPanel> login_;
    std::unique_ptr<DashboardPanel> dashboard_;
    std::unique_ptr<HardwarePanel> hardware_;
    std::unique_ptr<AllocationPanel> allocation_;
    std::unique_ptr<JobMonitorPanel> job_monitor_;
    std::unique_ptr<SettingsPanel> settings_;
    std::unique_ptr<LogsPanel> logs_;
    std::unique_ptr<AccountSettingsPanel> account_settings_;

    // State
    SidebarItem selected_item_ = SidebarItem::Dashboard;
    bool first_frame_ = true;
    bool show_about_dialog_ = false;

    // Daemon client (for dual-process mode)
    ipc::DaemonClient* daemon_client_ = nullptr;
};

} // namespace cyxwiz::servernode::gui
