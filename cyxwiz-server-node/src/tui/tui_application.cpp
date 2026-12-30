// tui_application.cpp - Enhanced FTXUI-based TUI with tab navigation
#include "tui/tui_application.h"
#include "core/backend_manager.h"
#include "core/config_manager.h"
#include "core/metrics_collector.h"
#include "core/node_questions.h"
#include "ipc/daemon_client.h"

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/table.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <utility>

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

// A loss or an accuracy that is not known yet is not a number
static std::string Number(double value) { return std::isfinite(value) ? std::to_string(value) : "-"; }

static std::string GetCurrentTime() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::ostringstream ss;
    ss << std::put_time(std::localtime(&time), "%H:%M:%S");
    return ss.str();
}

TUIApplication::TUIApplication(std::shared_ptr<ipc::DaemonClient> daemon_client)
    : daemon_client_(std::move(daemon_client)) {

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

    auto screen = ScreenInteractive::Fullscreen();
    screen_ = &screen;
    running_ = true;
    node_thread_ = std::thread(&TUIApplication::NodeLoop, this);

    screen.Loop(CreateUI());

    Stop();
    screen_ = nullptr;
    spdlog::info("TUI application stopped");
}

void TUIApplication::Stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
    }
    asked_or_over_.notify_all();
    if (node_thread_.joinable()) node_thread_.join();
}

void TUIApplication::OnScreen(std::function<void()> change) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) return;  // the screen is closing
    screen_->Post(std::move(change));
    screen_->Post(Event::Custom);  // and draws anew
}

void TUIApplication::Say(bool good, const std::string& words) {
    OnScreen([this, good, words] {
        status_message_ = good ? words : "";
        error_message_ = good ? "" : words;
    });
}

void TUIApplication::Ask(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        asked_.push_back(std::move(task));
    }
    asked_or_over_.notify_all();
}

void TUIApplication::NodeLoop() {
    // A daemon that is not there yet is found later: the client keeps trying
    if (daemon_client_) daemon_client_->Connect(daemon_address_);
    std::unique_lock<std::mutex> lock(mutex_);
    while (running_) {
        while (running_ && !asked_.empty()) {
            const auto task = std::move(asked_.front());
            asked_.pop_front();
            lock.unlock();
            task();
            lock.lock();
        }
        lock.unlock();
        Refresh();
        lock.lock();
        asked_or_over_.wait_for(lock, std::chrono::milliseconds(500), [this] { return !running_ || !asked_.empty(); });
    }
}

// The daemon's level names as this screen's filter and colours know them.
static const char* ShownLevel(const std::string& level) {
    if (level == "error" || level == "critical") return "ERROR";
    if (level == "warning") return "WARN";
    if (level == "debug" || level == "trace") return "DEBUG";
    return "INFO";
}

void TUIApplication::Refresh() {
    Shown now;
    ipc::DaemonStatus status;
    if (daemon_client_ && daemon_client_->IsConnected() && daemon_client_->GetStatus(status)) {
        now.cpu_usage = status.metrics.cpu_usage;
        now.gpu_usage = status.metrics.gpu_usage;
        now.ram_usage = status.metrics.ram_usage;
        now.vram_usage = status.metrics.vram_usage;
        now.node_answers = true;
        now.connected = status.connected_to_central;
        now.central_server = status.central_server;
        now.node_status = status.node;
        now.node_id = status.node_id;
        if (status.gpu_count > 0) {
            DeviceMetrics device;
            device.name = status.gpu_name;
            device.utilization = status.metrics.gpu_usage;
            device.vram_used = status.metrics.vram_used;
            device.vram_total = status.metrics.vram_total;
            now.devices.push_back(device);
        }

        std::vector<core::NodeJob> jobs;
        daemon_client_->ListJobs(jobs);
        for (const auto& j : jobs) {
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
            now.jobs.push_back(job);
        }

        std::vector<ipc::LogEntry> logs;
        daemon_client_->GetLogs(logs, 100);
        for (const auto& log : logs) {
            const auto time = static_cast<std::time_t>(log.timestamp);
            std::ostringstream ss;
            ss << std::put_time(std::localtime(&time), "%H:%M:%S");
            now.logs.push_back({log.timestamp, log.number, ss.str(), ShownLevel(log.level), log.message});
        }
    } else if (auto* metrics = core::BackendManager::Instance().GetMetricsCollector()) {
        const auto m = metrics->GetCurrentMetrics();  // this machine's, while no node answers
        now.cpu_usage = m.cpu_usage;
        now.gpu_usage = m.gpu_usage;
        now.ram_usage = m.ram_usage;
        now.vram_usage = m.vram_usage;
    }

    OnScreen([this, now = std::move(now)]() mutable {
        // A node that started since counts from 1 again, and its lines are younger
        std::erase_if(now.logs, [this](const LogEntry& log) { return log.number <= cleared_number_ && log.at <= cleared_at_; });
        shown_ = std::move(now);
        selected_job_ = std::clamp(selected_job_, 0, std::max(0, static_cast<int>(shown_.jobs.size()) - 1));
    });
}

// ============================================================================
// Action Methods
// ============================================================================

void TUIApplication::CancelSelectedJob() {
    if (selected_job_ >= static_cast<int>(shown_.jobs.size())) {
        error_message_ = "No job selected";
        return;
    }
    const std::string id = shown_.jobs[selected_job_].id;
    if (std::exchange(asked_to_stop_, id) != id) {
        error_message_ = core::ReputationCost("Stopping somebody's job") + " Once more, and it stops.";
        return;
    }
    asked_to_stop_.clear();
    Ask([this, id] {
        std::string error;
        const bool stopped = daemon_client_ && daemon_client_->CancelJob(id, error);
        Say(stopped, stopped         ? "Job " + id.substr(0, 8) + " is stopped"
                     : error.empty() ? "The node did not stop the job"
                                     : error);
    });
}

void TUIApplication::TestConnection() {
    Ask([this] {
        ipc::DaemonStatus status;
        const bool answers = daemon_client_ && daemon_client_->IsConnected() && daemon_client_->GetStatus(status);
        Say(answers, answers ? "The node answers: " + status.node_id : "No node answers at " + daemon_address_);
    });
}

void TUIApplication::ClearLogs() {
    if (!shown_.logs.empty()) {
        cleared_at_ = shown_.logs.back().at;
        cleared_number_ = shown_.logs.back().number;
    }
    shown_.logs.clear();
    status_message_ = "Logs cleared";
}

void TUIApplication::Reconnect() {
    status_message_ = "Connecting to " + daemon_address_ + "...";
    Ask([this] {
        if (!daemon_client_) return;
        daemon_client_->Disconnect();
        const bool connected = daemon_client_->Connect(daemon_address_);
        Say(connected, connected ? "Connected to the node" : "No node answers at " + daemon_address_);
    });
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
                text(" " + shown_.node_id + " ") | dim,
                text(" " + (shown_.node_status.title.empty() ? "Node not running" : shown_.node_status.title) + " ") |
                    (shown_.connected ? color(Color::Green) : color(Color::Yellow)),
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
            text(std::to_string(static_cast<int>(shown_.cpu_usage * 100)) + "%") |
                (shown_.cpu_usage > 0.8f ? color(Color::Red) : color(Color::Green)),
            text(" | GPU: ") | dim,
            text(std::to_string(static_cast<int>(shown_.gpu_usage * 100)) + "%") |
                (shown_.gpu_usage > 0.8f ? color(Color::Red) : color(Color::Green)),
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
            make_gauge("CPU", shown_.cpu_usage, Color::Blue) | flex,
            separator(),
            make_gauge("GPU", shown_.gpu_usage, Color::Green) | flex,
        }),
        hbox({
            make_gauge("RAM", shown_.ram_usage, Color::Yellow) | flex,
            separator(),
            make_gauge("VRAM", shown_.vram_usage, Color::Magenta) | flex,
        }),
    });
}

Element TUIApplication::RenderDeviceList() {
    Elements rows;
    rows.push_back(text(" GPU Devices ") | bold | center);
    rows.push_back(separator());

    if (shown_.devices.empty()) {
        // Show placeholder if no device data
        rows.push_back(hbox({
            text(" 0: ") | bold,
            text("GPU") | flex,
            text(" ") | size(WIDTH, EQUAL, 8),
            gauge(shown_.gpu_usage) | size(WIDTH, EQUAL, 20),
            text(" " + std::to_string(static_cast<int>(shown_.gpu_usage * 100)) + "%"),
        }));
    } else {
        for (const auto& dev : shown_.devices) {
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
        text("(" + std::to_string(shown_.jobs.size()) + ")") | dim,
    }));
    rows.push_back(separator());

    if (shown_.jobs.empty()) {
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

        for (size_t i = 0; i < std::min(shown_.jobs.size(), size_t(5)); i++) {
            const auto& job = shown_.jobs[i];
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
    auto refresh_button = Button(" Refresh ", [this] { Ask([] {}); });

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
    if (shown_.jobs.empty()) {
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

    for (size_t i = 0; i < shown_.jobs.size(); i++) {
        const auto& job = shown_.jobs[i];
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
    if (shown_.jobs.empty() || selected_job_ >= static_cast<int>(shown_.jobs.size())) {
        return text(" Select a job to view details ") | dim | center;
    }

    const auto& job = shown_.jobs[selected_job_];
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
        const std::string conn_status = shown_.node_answers ? "Connected" : "Disconnected";
        const Color status_color = shown_.node_answers ? Color::Green : Color::Red;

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
                text(" Node Configuration (this machine's settings file) ") | bold,
                separator(),
                hbox({
                    text("Node Name: ") | size(WIDTH, EQUAL, 20),
                    text(node_name_.empty() ? "(not set)" : node_name_) | color(Color::Cyan),
                }),
                hbox({
                    text("Node ID: ") | size(WIDTH, EQUAL, 20),
                    text(shown_.node_id.empty() ? "(not assigned)" : shown_.node_id) | dim,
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
                    text(shown_.central_server.empty() ? central_server_address_ : shown_.central_server) | color(Color::Cyan),
                }),
                hbox({
                    text("Status: ") | size(WIDTH, EQUAL, 20),
                    text(shown_.connected ? "Connected" : "Not connected") |
                        (shown_.connected ? color(Color::Green) : color(Color::Yellow)),
                }),
                paragraph(shown_.node_status.text),
                paragraph(core::StepInTerminal(shown_.node_status.step, shown_.node_status.next_step)),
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
    auto refresh_button = Button(" Refresh ", [this] { Ask([] {}); });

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

        if (shown_.logs.empty()) {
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
            for (const auto& log : shown_.logs) {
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
                text("Total: " + std::to_string(shown_.logs.size()) + " entries") | dim,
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
    if (event == Event::Custom || event.is_mouse()) return false;  // new data or the mouse, not a key

    // Clear messages on any input
    if (!status_message_.empty() || !error_message_.empty()) {
        status_message_.clear();
        error_message_.clear();
    }
    // The same press once more stops the job; any other takes the question back
    if (event != Event::Return && event != Event::Character('c') && event != Event::Character('C')) asked_to_stop_.clear();

    // Quit
    if (event == Event::Character('q') || event == Event::Character('Q')) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_ = false;  // from here on nothing more is posted
        }
        screen_->Exit();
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
            if (current_view_ == 1 && selected_job_ < static_cast<int>(shown_.jobs.size()) - 1) selected_job_++;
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
        Ask([] {});  // the loop refreshes after each task
        return true;
    }

    return false;
}

} // namespace cyxwiz::servernode::tui
