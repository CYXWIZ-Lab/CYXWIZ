// gui_main.cpp - Entry point for cyxwiz-server-gui
// GUI/TUI client that connects to the daemon via gRPC IPC
// (Windows: CMake defines NOMINMAX and WIN32_LEAN_AND_MEAN for this target.)

#include <cyxwiz/engine.h>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/spdlog.h>
#include <iostream>
#include <memory>
#include <cstring>

#include "ipc/daemon_client.h"
#include "core/backend_manager.h"
#include "core/config_manager.h"
#include "node_data_dir.h"

#ifdef CYXWIZ_HAS_GUI
#include "gui/server_application.h"
#endif

#ifdef CYXWIZ_HAS_TUI
#include "tui/tui_application.h"
#endif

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

#ifdef CYXWIZ_HAS_TUI
void LogToFile() {
    std::shared_ptr<spdlog::sinks::sink> sink = std::make_shared<spdlog::sinks::null_sink_mt>();
    if (const auto folder = cyxwiz::servernode::NodeUserDir(); !folder.empty()) {
        try {
            sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
                (folder / "logs" / "server-node-terminal.log").string(), 1024 * 1024, 1);
        } catch (const spdlog::spdlog_ex&) {
            // Without a file nothing is kept; the screen matters more
        }
    }
    const auto logger = std::make_shared<spdlog::logger>("terminal", std::move(sink));
    spdlog::set_default_logger(logger);
    cyxwiz::UseHostLogger(logger);  // the compute library's lines too
}
#endif

int main(int argc, char** argv) {
    spdlog::info("CyxWiz Server GUI v0.3.0");

    // Load config file first
    cyxwiz::servernode::core::ConfigManager config_manager;
    std::string config_path = cyxwiz::servernode::core::ConfigManager::FindConfigFile();
    config_manager.Load(config_path);
    const auto& node_config = config_manager.GetConfig();
    spdlog::info("Config loaded from: {}", config_path);

    // Parse arguments (may override config)
    GUIConfig config = ParseArgs(argc, argv);

    // Use config file value if CLI didn't specify a different address
    if (config.daemon_address.empty()) {
        config.daemon_address = node_config.ipc_address;
    }

    const char* mode_name = (config.mode == InterfaceMode::GUI) ? "GUI" : "TUI";
    spdlog::info("Interface mode: {}", mode_name);
    spdlog::info("Daemon address: {}", config.daemon_address);

#ifdef CYXWIZ_HAS_TUI
    if (config.mode == InterfaceMode::TUI) LogToFile();  // the screen is the terminal version's from here on
#endif

    // Initialize BackendManager for standalone/single-process mode
    // This enables metrics collection even when daemon is not connected
    cyxwiz::servernode::core::NodeConfig backend_config = node_config;
    backend_config.node_id = "gui-standalone";
    backend_config.deployment_enabled = false;
    if (!cyxwiz::servernode::core::BackendManager::Instance().Initialize(backend_config)) {
        spdlog::warn("Failed to initialize BackendManager - metrics may not be available in standalone mode");
    }

    // Create daemon client (connection will happen in background)
    auto daemon_client = std::make_shared<cyxwiz::servernode::ipc::DaemonClient>();
    daemon_client->SetTargetAddress(config.daemon_address);

    // Start GUI immediately - daemon connection happens asynchronously
    int result = 0;

    switch (config.mode) {
#ifdef CYXWIZ_HAS_GUI
        case InterfaceMode::GUI: {
            spdlog::info("Starting GUI...");
            cyxwiz::servernode::gui::ServerApplication app(argc, argv, daemon_client);
            app.Run();
            break;
        }
#endif

#ifdef CYXWIZ_HAS_TUI
        case InterfaceMode::TUI: {
            spdlog::info("Starting TUI...");
            cyxwiz::servernode::tui::TUIApplication app(daemon_client);
            app.Run();
            break;
        }
#endif

        default:
            spdlog::error("No interface mode available");
            result = 1;
            break;
    }

    // Disconnect from daemon
    daemon_client->Disconnect();

    return result;
}
