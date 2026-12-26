// tui_application.cpp - Enhanced FTXUI-based TUI with tab navigation
#include "tui/tui_application.h"
#include "core/backend_manager.h"
#include "core/config_manager.h"
#include "core/metrics_collector.h"
#include "ipc/daemon_client.h"

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/table.hpp>
#include <spdlog/spdlog.h>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <ctime>

namespace cyxwiz::servernode::tui {

using namespace ftxui;

// Helper to format bytes
static std::string FormatBytes(int64_t bytes) {
    const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    int unit = 0;
    double size = static_cast<double>(bytes);
    while (size >= 1024.0 && unit < 4) {
        size /= 1024.0;
        unit++;
    }
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1) << size << " " << units[unit];
    return ss.str();
}

// Helper to format time
// A loss or an accuracy that is not known yet is not a number
static std::string Number(double value) { return std::isfinite(value) ? std::to_string(value) : "-"; }

static std::string GetCurrentTime() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::ostringstream ss;
    ss << std::put_time(std::localtime(&time), "%H:%M:%S");
    return ss.str();
}

TUIApplication::TUIApplication(int argc, char** argv,
                               std::shared_ptr<ipc::DaemonClient> daemon_client)
    : argc_(argc), argv_(argv), daemon_client_(std::move(daemon_client)) {

    // Load addresses from config file first
    core::ConfigManager config_manager;
    std::string config_path = core::ConfigManager::FindConfigFile();
    if (config_manager.Load(config_path)) {
        const auto& cfg = config_manager.GetConfig();
        daemon_address_ = cfg.ipc_address;
        central_server_address_ = cfg.CentralAddress();
        max_concurrent_jobs_ = cfg.max_concurrent_jobs;
        node_name_ = cfg.node_name;
        spdlog::debug("TUI loaded config from: {}", config_path);
    }

    // The command line's --daemon comes before the file
    if (daemon_client_ && !daemon_client_->GetAddress().empty()) daemon_address_ = daemon_client_->GetAddress();
}

TUIApplication::~TUIApplication() {
    Stop();
}

void TUIApplication::Run() {
    spdlog::info("Starting TUI application");

    running_.store(true);

    // Start background refresh thread
    refresh_thread_ = std::thread(&TUIApplication::RefreshLoop, this);

    // Create screen and store reference
    auto screen = ScreenInteractive::Fullscreen();
    screen_ = &screen;

    // Create main UI
    auto ui = CreateUI();

    // Run the event loop
    screen.Loop(ui);

    screen_ = nullptr;
    running_.store(false);

    if (refresh_thread_.joinable()) {
        refresh_thread_.join();
    }

    spdlog::info("TUI application stopped");
}

void TUIApplication::Stop() {
    running_.store(false);
}

void TUIApplication::RefreshLoop() {
    // A daemon that is not there yet is found later: the client keeps trying
    if (daemon_client_) daemon_client_->Connect(daemon_address_);
    while (running_.load()) {
        RefreshMetrics();
        RefreshJobs();
        RefreshLogs();

        // Trigger screen refresh if available
        if (screen_) {
            screen_->Post(Event::Custom);
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

void TUIApplication::RefreshMetrics() {
    if (daemon_client_ && daemon_client_->IsConnected()) {
        ipc::DaemonStatus status;
        const bool answered = daemon_client_->GetStatus(status);
        if (screen_) screen_->Post([this, node = status.node] { node_status_ = node; });
        if (answered) {
            cpu_usage_ = status.metrics.cpu_usage;
            gpu_usage_ = status.metrics.gpu_usage;
            ram_usage_ = status.metrics.ram_usage;
            vram_usage_ = status.metrics.vram_usage;
            connected_ = status.connected_to_central;
            node_id_ = status.node_id;
            ram_used_gb_ = static_cast<float>(status.metrics.ram_used) / (1024.0f * 1024.0f * 1024.0f);
            ram_total_gb_ = static_cast<float>(status.metrics.ram_total) / (1024.0f * 1024.0f * 1024.0f);

            // Single GPU info from status
            if (status.gpu_count > 0) {
                devices_.clear();
                DeviceMetrics dm;
                dm.id = 0;
                dm.name = status.gpu_name;
                dm.utilization = status.metrics.gpu_usage;
                dm.vram_used = status.metrics.vram_used;
                dm.vram_total = status.metrics.vram_total;
                devices_.push_back(dm);
            }
        }
    } else {
        // Single-process mode fallback
        auto& backend = core::BackendManager::Instance();
        if (auto* metrics = backend.GetMetricsCollector()) {
            auto m = metrics->GetCurrentMetrics();
            cpu_usage_ = m.cpu_usage;
            gpu_usage_ = m.gpu_usage;
            ram_usage_ = m.ram_usage;
            vram_usage_ = m.vram_usage;
        }
    }
}

void TUIApplication::RefreshJobs() {
    jobs_.clear();
    std::vector<core::NodeJob> daemon_jobs;
    if (!daemon_client_ || !daemon_client_->IsConnected() || !daemon_client_->ListJobs(daemon_jobs)) return;
    for (const auto& j : daemon_jobs) {
        TUIJobInfo job;
        job.id = j.id;
        job.type = "training";
        job.status = core::JobPhaseName(j.phase);
        job.progress = static_cast<float>(j.progress);
        job.current_epoch = j.last.epoch;
        job.total_epochs = j.epochs;
        job.loss = j.last.loss;
        job.accuracy = j.last.accuracy;
        job.device = j.device;
        jobs_.push_back(job);
    }
}

// The daemon's level names as this screen's filter and colours know them.
static const char* ShownLevel(const std::string& level) {
    if (level == "error" || level == "critical") return "ERROR";
    if (level == "warning") return "WARN";
    if (level == "debug" || level == "trace") return "DEBUG";
    return "INFO";
}

void TUIApplication::RefreshLogs() {
    if (daemon_client_ && daemon_client_->IsConnected()) {
        std::vector<ipc::LogEntry> daemon_logs;
        if (daemon_client_->GetLogs(daemon_logs, 100)) {
            logs_.clear();
            for (const auto& log : daemon_logs) {
                // Convert timestamp to readable format
                auto time = std::chrono::system_clock::from_time_t(log.timestamp);
                auto time_t = std::chrono::system_clock::to_time_t(time);
                std::ostringstream ss;
                ss << std::put_time(std::localtime(&time_t), "%H:%M:%S");

                LogEntry entry;
                entry.timestamp = ss.str();
                entry.level = ShownLevel(log.level);
                entry.message = log.message;
                logs_.push_back(entry);

                // Keep only MAX_LOGS entries
                while (logs_.size() > MAX_LOGS) {
                    logs_.pop_front();
                }
            }
        }
    }
}

// ============================================================================
// Action Methods
// ============================================================================

void TUIApplication::CancelSelectedJob() {
    if (selected_job_ >= static_cast<int>(jobs_.size())) {
        error_message_ = "No job selected";
        return;
    }

    const auto& job = jobs_[selected_job_];
    if (daemon_client_ && daemon_client_->IsConnected()) {
        std::string error;
        if (daemon_client_->CancelJob(job.id, error)) {
            status_message_ = "Job " + job.id.substr(0, 8) + " cancelled";
            RefreshJobs();
        } else {
            error_message_ = error.empty() ? "Failed to cancel job" : error;
        }
    } else {
        error_message_ = "Daemon not connected";
    }
}

void TUIApplication::TestConnection() {
    if (daemon_client_ && daemon_client_->IsConnected()) {
        ipc::DaemonStatus status;
        if (daemon_client_->GetStatus(status)) {
            status_message_ = "Connection test successful - Node: " + status.node_id;
            connected_ = status.connected_to_central;
        } else {
            error_message_ = "Connection test failed";
        }
    } else {
        error_message_ = "Daemon not connected";
    }
}

void TUIApplication::ClearLogs() {
    logs_.clear();
    status_message_ = "Logs cleared";
}

void TUIApplication::Reconnect() {
    if (daemon_client_) {
        daemon_client_->Disconnect();
        if (daemon_client_->Connect(daemon_address_)) {
            status_message_ = "Reconnected to daemon";
            RefreshMetrics();
            RefreshJobs();
        } else {
            error_message_ = "Failed to reconnect to " + daemon_address_;
        }
    } else {
        error_message_ = "No daemon client configured";
    }
}

Component TUIApplication::CreateUI() {
    // Create tab bar
    auto tab_bar = CreateTabBar();

    // Create views
    auto dashboard = CreateDashboardView();
    auto jobs_view = CreateJobsView();
    auto settings_view = CreateSettingsView();
    auto logs_view = CreateLogsView();

    auto content = Container::Tab({
        dashboard,
        jobs_view,
        settings_view,
        logs_view,
    }, &current_view_);

    auto status_bar = CreateStatusBar();

    auto main_container = Container::Vertical({
        tab_bar,
        content,
        status_bar,
    });

    auto main_renderer = Renderer(main_container, [=] {
        return vbox({
            // Header
            hbox({
                text(" CyxWiz Server Node ") | bold | color(Color::Cyan) | bgcolor(Color::Blue),
                filler(),
                text(" " + node_id_ + " ") | dim,
                text(" " + (node_status_.title.empty() ? "Node not running" : node_status_.title) + " ") |
                    (connected_ ? color(Color::Green) : color(Color::Yellow)),
                text(" " + GetCurrentTime() + " "),
            }) | bgcolor(Color::GrayDark),

            // Tab bar
            tab_bar->Render(),

            separator(),

            // Content
            content->Render() | flex,

            separator(),

            // Status bar
            status_bar->Render(),
        });
    });

    // Handle keyboard input
    return CatchEvent(main_renderer, [this](Event event) {
        return HandleGlobalInput(event);
    });
}

Component TUIApplication::CreateTabBar() {
    return Renderer([this] {
        Elements tabs;
        for (size_t i = 0; i < view_names_.size(); i++) {
            bool selected = (static_cast<int>(i) == current_view_);
            std::string label = " " + std::to_string(i + 1) + ":" + view_names_[i] + " ";

            if (selected) {
                tabs.push_back(text(label) | bold | inverted);
            } else {
                tabs.push_back(text(label) | dim);
            }
            if (i < view_names_.size() - 1) {
                tabs.push_back(text("|") | dim);
            }
        }
        return hbox(tabs) | center;
    });
}

Component TUIApplication::CreateStatusBar() {
    return Renderer([this] {
        return hbox({
            text(" [1-4] Switch tabs") | dim,
            text(" | ") | dim,
            text("[Q]uit") | bold,
            text(" | ") | dim,
            text("[R]efresh") | dim,
            filler(),
            text(" CPU: ") | dim,
            text(std::to_string(static_cast<int>(cpu_usage_ * 100)) + "%") |
                (cpu_usage_ > 0.8f ? color(Color::Red) : color(Color::Green)),
            text(" | GPU: ") | dim,
            text(std::to_string(static_cast<int>(gpu_usage_ * 100)) + "%") |
                (gpu_usage_ > 0.8f ? color(Color::Red) : color(Color::Green)),
            text(" "),
        }) | bgcolor(Color::GrayDark);
    });
}

// ============================================================================
// Dashboard View
// ============================================================================

Component TUIApplication::CreateDashboardView() {
    return Renderer([this] {
        return vbox({
            // Resource gauges
            RenderResourceGauges() | border,

            // Device list
            RenderDeviceList() | border | flex,

            // Active jobs summary
            RenderActiveJobs() | border,
        });
    });
}

Element TUIApplication::RenderResourceGauges() {
    auto make_gauge = [](const std::string& label, float value, Color c) {
        int pct = static_cast<int>(value * 100);
        return hbox({
            text(label) | size(WIDTH, EQUAL, 6),
            gauge(value) | flex | color(c),
            text(" " + std::to_string(pct) + "%") | size(WIDTH, EQUAL, 5),
        });
    };

    return vbox({
        text(" System Resources ") | bold | center,
        separator(),
        hbox({
            make_gauge("CPU", cpu_usage_, Color::Blue) | flex,
            separator(),
            make_gauge("GPU", gpu_usage_, Color::Green) | flex,
        }),
        hbox({
            make_gauge("RAM", ram_usage_, Color::Yellow) | flex,
            separator(),
            make_gauge("VRAM", vram_usage_, Color::Magenta) | flex,
        }),
    });
}

Element TUIApplication::RenderDeviceList() {
    Elements rows;
    rows.push_back(text(" GPU Devices ") | bold | center);
    rows.push_back(separator());

    if (devices_.empty()) {
        // Show placeholder if no device data
        rows.push_back(hbox({
            text(" 0: ") | bold,
            text("GPU") | flex,
            text(" ") | size(WIDTH, EQUAL, 8),
            gauge(gpu_usage_) | size(WIDTH, EQUAL, 20),
            text(" " + std::to_string(static_cast<int>(gpu_usage_ * 100)) + "%"),
        }));
    } else {
        for (const auto& dev : devices_) {
            Color status_color = dev.in_use ? Color::Yellow : Color::Green;
            std::string status = dev.in_use ? "BUSY" : "IDLE";

            rows.push_back(hbox({
                text(" " + std::to_string(dev.id) + ": ") | bold,
                text(dev.name.substr(0, 25)) | size(WIDTH, EQUAL, 26),
                text(status) | color(status_color) | size(WIDTH, EQUAL, 6),
                gauge(dev.utilization) | size(WIDTH, EQUAL, 15) | color(Color::Green),
                text(" " + FormatBytes(dev.vram_used) + "/" + FormatBytes(dev.vram_total)),
            }));
        }
    }

    return vbox(rows);
}

Element TUIApplication::RenderActiveJobs() {
    Elements rows;
    rows.push_back(hbox({
        text(" Active Jobs ") | bold,
        text("(" + std::to_string(jobs_.size()) + ")") | dim,
    }));
    rows.push_back(separator());

    if (jobs_.empty()) {
        rows.push_back(text("  No active jobs") | dim | center);
    } else {
        // Header
        rows.push_back(hbox({
            text("ID") | bold | size(WIDTH, EQUAL, 12),
            text("Type") | bold | size(WIDTH, EQUAL, 10),
            text("Progress") | bold | flex,
            text("Epoch") | bold | size(WIDTH, EQUAL, 10),
            text("Loss") | bold | size(WIDTH, EQUAL, 10),
        }));

        for (size_t i = 0; i < std::min(jobs_.size(), size_t(5)); i++) {
            const auto& job = jobs_[i];
            rows.push_back(hbox({
                text(job.id.substr(0, 10)) | size(WIDTH, EQUAL, 12),
                text(job.type) | size(WIDTH, EQUAL, 10),
                gauge(job.progress) | flex | color(Color::Cyan),
                text(std::to_string(job.current_epoch) + "/" + std::to_string(job.total_epochs)) | size(WIDTH, EQUAL, 10),
                text(Number(job.loss).substr(0, 8)) | size(WIDTH, EQUAL, 10),
            }));
        }
    }

    return vbox(rows);
}

// ============================================================================
// Jobs View
// ============================================================================

Component TUIApplication::CreateJobsView() {
    // Action buttons
    auto cancel_button = Button(" Cancel Job ", [this] { CancelSelectedJob(); });
    auto refresh_button = Button(" Refresh ", [this] { RefreshJobs(); });

    auto button_container = Container::Horizontal({
        cancel_button,
        refresh_button,
    });

    return Renderer(button_container, [=, this] {
        return vbox({
            text(" Job Monitor ") | bold | center,
            separator(),
            RenderJobsList() | flex,
            separator(),
            RenderJobDetails(),
            separator(),
            hbox({
                cancel_button->Render() | color(Color::Red),
                text(" "),
                refresh_button->Render() | color(Color::Blue),
                filler(),
                text(" [Up/Down] Select | [C] Cancel | [R] Refresh ") | dim,
            }),
            // Status/Error messages
            (!status_message_.empty() ? text(" " + status_message_ + " ") | color(Color::Green) | center : text("")),
            (!error_message_.empty() ? text(" " + error_message_ + " ") | color(Color::Red) | center : text("")),
        });
    });
}

Element TUIApplication::RenderJobsList() {
    if (jobs_.empty()) {
        return vbox({
            filler(),
            text("No jobs running") | center | dim,
            text("Jobs will appear here when training starts") | center | dim,
            filler(),
        });
    }

    Elements rows;
    // Header
    rows.push_back(hbox({
        text(" ") | size(WIDTH, EQUAL, 2),
        text("Job ID") | bold | size(WIDTH, EQUAL, 14),
        text("Type") | bold | size(WIDTH, EQUAL, 12),
        text("Status") | bold | size(WIDTH, EQUAL, 10),
        text("Progress") | bold | size(WIDTH, EQUAL, 20),
        text("Epoch") | bold | size(WIDTH, EQUAL, 10),
        text("Loss") | bold | size(WIDTH, EQUAL, 12),
        text("Accuracy") | bold | flex,
    }));
    rows.push_back(separator());

    for (size_t i = 0; i < jobs_.size(); i++) {
        const auto& job = jobs_[i];
        bool selected = (static_cast<int>(i) == selected_job_);

        Color status_color = Color::Yellow;
        if (job.status == "finished") status_color = Color::Green;
        else if (job.status == "failed") status_color = Color::Red;

        auto row = hbox({
            text(selected ? ">" : " ") | size(WIDTH, EQUAL, 2),
            text(job.id.substr(0, 12)) | size(WIDTH, EQUAL, 14),
            text(job.type) | size(WIDTH, EQUAL, 12),
            text(job.status) | color(status_color) | size(WIDTH, EQUAL, 10),
            gauge(job.progress) | size(WIDTH, EQUAL, 20) | color(Color::Cyan),
            text(std::to_string(job.current_epoch) + "/" + std::to_string(job.total_epochs)) | size(WIDTH, EQUAL, 10),
            text(Number(job.loss).substr(0, 10)) | size(WIDTH, EQUAL, 12),
            text(Number(job.accuracy).substr(0, 8)) | flex,
        });

        if (selected) {
            rows.push_back(row | inverted);
        } else {
            rows.push_back(row);
        }
    }

    return vbox(rows);
}

Element TUIApplication::RenderJobDetails() {
    if (jobs_.empty() || selected_job_ >= static_cast<int>(jobs_.size())) {
        return text(" Select a job to view details ") | dim | center;
    }

    const auto& job = jobs_[selected_job_];
    return vbox({
        text(" Job Details ") | bold,
        hbox({
            vbox({
                hbox({text("ID: ") | bold, text(job.id)}),
                hbox({text("Type: ") | bold, text(job.type)}),
                hbox({text("Device: ") | bold, text(job.device.empty() ? "Auto" : job.device)}),
            }) | flex,
            separator(),
            vbox({
                hbox({text("Progress: ") | bold, text(std::to_string(static_cast<int>(job.progress * 100)) + "%")}),
                hbox({text("Epoch: ") | bold, text(std::to_string(job.current_epoch) + "/" + std::to_string(job.total_epochs))}),
                hbox({text("Loss: ") | bold, text(Number(job.loss))}),
            }) | flex,
        }),
    }) | border;
}

// ============================================================================
// Settings View
// ============================================================================

Component TUIApplication::CreateSettingsView() {
    // Use only Buttons - no Input/Dropdown (they crash on Windows terminals)
    // Settings are displayed as read-only text

    auto test_button = Button(" Test Connection ", [this] { TestConnection(); });
    auto reconnect_button = Button(" Reconnect ", [this] { Reconnect(); });

    // Container for focus navigation - only buttons
    auto container = Container::Horizontal({
        test_button,
        reconnect_button,
    });

    return Renderer(container, [=, this] {
        std::string conn_status = (daemon_client_ && daemon_client_->IsConnected())
            ? "Connected" : "Disconnected";
        Color status_color = (daemon_client_ && daemon_client_->IsConnected())
            ? Color::Green : Color::Red;

        return vbox({
            text(" Settings ") | bold | center,
            separator(),

            // Connection Settings (read-only)
            vbox({
                text(" Connection Settings ") | bold,
                separator(),
                hbox({
                    text("Daemon Address: ") | size(WIDTH, EQUAL, 20),
                    text(daemon_address_) | color(Color::Cyan),
                }),
                hbox({
                    text("Status: ") | size(WIDTH, EQUAL, 20),
                    text(conn_status) | color(status_color),
                }),
            }) | border,

            // Node Configuration (read-only)
            vbox({
                text(" Node Configuration ") | bold,
                separator(),
                hbox({
                    text("Node Name: ") | size(WIDTH, EQUAL, 20),
                    text(node_name_.empty() ? "(not set)" : node_name_) | color(Color::Cyan),
                }),
                hbox({
                    text("Node ID: ") | size(WIDTH, EQUAL, 20),
                    text(node_id_.empty() ? "(not assigned)" : node_id_) | dim,
                }),
                hbox({
                    text("Max Jobs: ") | size(WIDTH, EQUAL, 20),
                    text(std::to_string(max_concurrent_jobs_)) | color(Color::Cyan),
                }),
            }) | border,

            // Central Server (read-only)
            vbox({
                text(" Central Server ") | bold,
                separator(),
                hbox({
                    text("Server Address: ") | size(WIDTH, EQUAL, 20),
                    text(central_server_address_) | color(Color::Cyan),
                }),
                hbox({
                    text("Status: ") | size(WIDTH, EQUAL, 20),
                    text(connected_ ? "Connected" : "Not connected") |
                        (connected_ ? color(Color::Green) : color(Color::Yellow)),
                }),
                paragraph(node_status_.text),
                paragraph(node_status_.next_step),
            }) | border,

            // Action Buttons
            hbox({
                test_button->Render() | color(Color::Blue),
                text("  "),
                reconnect_button->Render() | color(Color::Yellow),
            }) | center,

            // Status/Error messages
            (!status_message_.empty() ? text(" " + status_message_ + " ") | color(Color::Green) | center : text("")),
            (!error_message_.empty() ? text(" " + error_message_ + " ") | color(Color::Red) | center : text("")),

            filler(),

            // Help
            hbox({
                text(" [Tab] Switch | [Enter] Activate | Edit via config file ") | dim,
            }) | center,
        });
    });
}

// ============================================================================
// Logs View
// ============================================================================

Component TUIApplication::CreateLogsView() {
    // Use only Buttons - no Dropdown (it crashes on Windows terminals)
    auto clear_button = Button(" Clear Logs ", [this] { ClearLogs(); });
    auto refresh_button = Button(" Refresh ", [this] { RefreshLogs(); });

    // Filter cycle button instead of dropdown
    auto filter_button = Button(" Filter: All ", [this] {
        log_level_filter_ = (log_level_filter_ + 1) % 5;
    });

    auto controls = Container::Horizontal({
        filter_button,
        clear_button,
        refresh_button,
    });

    return Renderer(controls, [=, this] {
        Elements log_lines;

        // Get current filter name
        std::string filter_names[] = {"All", "Error", "Warn", "Info", "Debug"};
        std::string current_filter = filter_names[log_level_filter_];

        if (logs_.empty()) {
            log_lines.push_back(filler());
            log_lines.push_back(text("No logs available") | center | dim);
            log_lines.push_back(text("Logs will appear here as events occur") | center | dim);
            log_lines.push_back(filler());
        } else {
            // Filter logs based on selected level
            std::string filter_level;
            switch (log_level_filter_) {
                case 1: filter_level = "ERROR"; break;
                case 2: filter_level = "WARN"; break;
                case 3: filter_level = "INFO"; break;
                case 4: filter_level = "DEBUG"; break;
                default: filter_level = ""; break;
            }

            int shown_count = 0;
            for (const auto& log : logs_) {
                // Apply filter
                if (!filter_level.empty() && log.level != filter_level) {
                    continue;
                }

                Color level_color = Color::White;
                if (log.level == "ERROR") level_color = Color::Red;
                else if (log.level == "WARN") level_color = Color::Yellow;
                else if (log.level == "INFO") level_color = Color::Green;
                else if (log.level == "DEBUG") level_color = Color::GrayLight;

                log_lines.push_back(hbox({
                    text(log.timestamp) | dim | size(WIDTH, EQUAL, 10),
                    text(" [" + log.level + "] ") | color(level_color) | size(WIDTH, EQUAL, 9),
                    text(log.message) | flex,
                }));
                shown_count++;
            }

            if (shown_count == 0) {
                log_lines.push_back(text("No logs matching filter") | center | dim);
            }
        }

        return vbox({
            text(" System Logs ") | bold | center,
            separator(),
            vbox(log_lines) | flex | frame,
            separator(),
            hbox({
                text("Filter: " + current_filter + " ") | dim,
                filter_button->Render() | color(Color::Cyan),
                text(" "),
                clear_button->Render() | color(Color::Red),
                text(" "),
                refresh_button->Render() | color(Color::Blue),
                filler(),
                text("Total: " + std::to_string(logs_.size()) + " entries") | dim,
            }),
            // Status/Error messages
            (!status_message_.empty() ? text(" " + status_message_ + " ") | color(Color::Green) | center : text("")),
        });
    });
}

// ============================================================================
// Input Handling
// ============================================================================

bool TUIApplication::HandleGlobalInput(Event event) {
    // Clear messages on any input
    if (!status_message_.empty() || !error_message_.empty()) {
        status_message_.clear();
        error_message_.clear();
    }

    // Quit
    if (event == Event::Character('q') || event == Event::Character('Q')) {
        running_.store(false);
        if (screen_) screen_->Exit();
        return true;
    }

    // Tab switching with number keys
    if (event == Event::Character('1')) { current_view_ = 0; return true; }
    if (event == Event::Character('2')) { current_view_ = 1; return true; }
    if (event == Event::Character('3')) { current_view_ = 2; return true; }
    if (event == Event::Character('4')) { current_view_ = 3; return true; }

    // Arrow keys for list navigation (only when not in Settings view)
    if (current_view_ != 2) {  // Not Settings view
        if (event == Event::ArrowUp) {
            if (current_view_ == 1 && selected_job_ > 0) selected_job_--;
            return true;
        }
        if (event == Event::ArrowDown) {
            if (current_view_ == 1 && selected_job_ < static_cast<int>(jobs_.size()) - 1) selected_job_++;
            return true;
        }
    }

    // View-specific shortcuts
    switch (current_view_) {
        case 1:  // Jobs view
            if (event == Event::Character('c') || event == Event::Character('C')) {
                CancelSelectedJob();
                return true;
            }
            break;

        case 3:  // Logs view
            if (event == Event::Character('c') || event == Event::Character('C')) {
                ClearLogs();
                return true;
            }
            break;
    }

    // Tab key cycles through views
    if (event == Event::Tab) {
        current_view_ = (current_view_ + 1) % static_cast<int>(view_names_.size());
        return true;
    }

    // Refresh
    if (event == Event::Character('r') || event == Event::Character('R')) {
        RefreshMetrics();
        RefreshJobs();
        RefreshLogs();
        status_message_ = "Data refreshed";
        return true;
    }

    return false;
}

} // namespace cyxwiz::servernode::tui
