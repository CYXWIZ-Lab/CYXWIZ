// gui_main.cpp - Entry point for cyxwiz-server-gui
// The node's window, or its view in a terminal: both ask a running daemon over gRPC
// (Windows: CMake defines NOMINMAX and WIN32_LEAN_AND_MEAN for this target.)

#include <cyxwiz/engine.h>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/spdlog.h>
#include <cstring>
#include <iostream>
#include <memory>

#include "core/config_manager.h"
#include "node_data_dir.h"

#ifdef CYXWIZ_HAS_GUI
#include "core/grpc_listen.h"
#include "core/start_by_hand.h"
#include "core/user_folders.h"
#include "gui/server_application.h"
#endif

#ifdef CYXWIZ_HAS_TUI
#include "core/backend_manager.h"
#include "ipc/daemon_client.h"
#include "tui/tui_application.h"
#endif

#ifdef _WIN32
#include <windows.h>
#endif

using cyxwiz::servernode::core::NodeConfig;

// Interface mode selection
enum class InterfaceMode {
    GUI,       // ImGui-based graphical interface (default)
    TUI        // FTXUI-based terminal interface
};

void PrintUsage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "\nOptions:\n"
              << "  --daemon=ADDR    Daemon address to connect to (default: the settings file's)\n"
              << "  --mode=gui|tui   Interface mode (default: gui)\n"
              << "  --gui            Use GUI mode\n"
              << "  --tui            Use TUI mode\n"
              << "  --help           Show this help message\n"
              << "\nThis client connects to a running cyxwiz-server-daemon to manage:\n"
              << "  - What this machine lends, and to whom it is registered\n"
              << "  - Training jobs\n"
              << "  - Node configuration\n"
              << std::endl;
}

struct GUIConfig {
    std::string daemon_address;  // empty: the settings file's
    InterfaceMode mode = InterfaceMode::GUI;
};

GUIConfig ParseArgs(int argc, char** argv) {
    GUIConfig config;

    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--daemon=", 9) == 0) {
            config.daemon_address = argv[i] + 9;
        } else if (std::strncmp(argv[i], "--mode=", 7) == 0) {
            const char* mode = argv[i] + 7;
            if (std::strcmp(mode, "gui") == 0) {
                config.mode = InterfaceMode::GUI;
            } else if (std::strcmp(mode, "tui") == 0) {
                config.mode = InterfaceMode::TUI;
            } else {
                spdlog::warn("Unknown mode '{}', using GUI", mode);
            }
        } else if (std::strcmp(argv[i], "--gui") == 0) {
            config.mode = InterfaceMode::GUI;
        } else if (std::strcmp(argv[i], "--tui") == 0) {
            config.mode = InterfaceMode::TUI;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            PrintUsage(argv[0]);
            std::exit(0);
        }
    }

    // Check compile-time availability
#ifndef CYXWIZ_HAS_GUI
    if (config.mode == InterfaceMode::GUI) {
        spdlog::warn("GUI mode not compiled in, falling back to TUI");
        config.mode = InterfaceMode::TUI;
    }
#endif

#ifndef CYXWIZ_HAS_TUI
    if (config.mode == InterfaceMode::TUI) {
        spdlog::warn("TUI mode not compiled in, falling back to GUI");
        config.mode = InterfaceMode::GUI;
    }
#endif

    return config;
}

// From here on the log goes into this file of the node's folder
void LogToFile(const char* name, const char* file) {
    std::shared_ptr<spdlog::sinks::sink> sink = std::make_shared<spdlog::sinks::null_sink_mt>();
    if (const auto folder = cyxwiz::servernode::NodeUserDir(); !folder.empty()) {
        try {
            sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>((folder / "logs" / file).string(), 1024 * 1024, 1);
        } catch (const spdlog::spdlog_ex&) {
            // Without a file nothing is kept; the screen matters more
        }
    }
    const auto logger = std::make_shared<spdlog::logger>(name, std::move(sink));
    logger->flush_on(spdlog::level::info);
    spdlog::set_default_logger(logger);
    cyxwiz::UseHostLogger(logger);  // the compute library's lines too
}

#ifdef CYXWIZ_HAS_GUI
int RunWindow(const std::string& daemon_address, const NodeConfig& settings) {
#ifdef _WIN32
    // Started from the desktop it has a console window of its own, which only stands in the way
    DWORD one = 0;
    if (GetConsoleProcessList(&one, 1) == 1) FreeConsole();
#endif
    LogToFile("window", "server-node-window.log");
    namespace core = cyxwiz::servernode::core;
    cyxwiz::servernode::ipc::NodeWatch::Start node;
    node.address = daemon_address;
    // Only the node of this machine, and only where the window then finds it
    if (core::OnlyThisMachine(daemon_address) && core::PortOf(daemon_address) == core::PortOf(settings.ipc_address)) {
        node.start_node = [] {
            const auto entry = core::StartOfThisSystem();
            const auto log = core::StartInBackground(cyxwiz::core::ExecutableDirectory(), entry.get());
            spdlog::info("The node was started; its log is {}", log.string());
        };
        node.starts = [] {
            const auto entry = core::StartOfThisSystem();
            const auto now = entry ? entry->Now() : core::StartEntry{};
            return now.problem.empty() ? now.when : core::StartEntry::When::ByHand;
        };
    }
    return cyxwiz::servernode::gui::ServerApplication(std::move(node)).Run();
}
#endif

#ifdef CYXWIZ_HAS_TUI
int RunTerminal(const std::string& daemon_address, const NodeConfig& settings) {
    namespace core = cyxwiz::servernode::core;
    LogToFile("terminal", "server-node-terminal.log");  // the screen is the terminal version's from here on
    // What this machine does, while no daemon says it
    NodeConfig own = settings;
    own.node_id = "gui-standalone";
    own.deployment_enabled = false;
    if (!core::BackendManager::Instance().Initialize(own)) {
        spdlog::warn("Failed to initialize BackendManager - metrics may not be available in standalone mode");
    }
    auto daemon_client = std::make_shared<cyxwiz::servernode::ipc::DaemonClient>();
    daemon_client->SetTargetAddress(daemon_address);
    cyxwiz::servernode::tui::TUIApplication(daemon_client).Run();
    daemon_client->Disconnect();
    return 0;
}
#endif

int main(int argc, char** argv) {
    const GUIConfig config = ParseArgs(argc, argv);

    cyxwiz::servernode::core::ConfigManager config_manager;
    config_manager.Load(cyxwiz::servernode::core::ConfigManager::FindConfigFile());
    const NodeConfig settings = config_manager.GetConfig();
    const std::string daemon_address = config.daemon_address.empty() ? settings.ipc_address : config.daemon_address;

#ifdef CYXWIZ_HAS_GUI
    if (config.mode == InterfaceMode::GUI) return RunWindow(daemon_address, settings);
#endif
#ifdef CYXWIZ_HAS_TUI
    if (config.mode == InterfaceMode::TUI) return RunTerminal(daemon_address, settings);
#endif
    spdlog::error("No interface mode available");
    return 1;
}
