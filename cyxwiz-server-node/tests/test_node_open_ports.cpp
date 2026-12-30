// Model deployment, inference and the HTTP API check no caller, so a node nobody
// configured, and the config file that ships with it, open them to this machine only.
#include "core/config_manager.h"
#include "core/grpc_listen.h"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>

using namespace cyxwiz::servernode::core;

static void CheckClosed(const NodeConfig& config) {
    CHECK(OnlyThisMachine(config.deployment_address));
    CHECK(OnlyThisMachine(config.inference_address));
    CHECK(OnlyThisMachine(config.http_api_address));
    CHECK(OnlyThisMachine(config.ipc_address));
}

TEST_CASE("Services that check no caller answer this machine only", "[open_ports]") {
    CheckClosed(NodeConfig{});

    NodeConfig shipped;
    shipped.deployment_address = shipped.inference_address = shipped.http_api_address = "set by the file";
    REQUIRE(ConfigManager{}.LoadConfig(CYXWIZ_NODE_CONFIG_DIR "/server_config.yaml", shipped));
    CheckClosed(shipped);

    // The log names these values to whoever wants to close a service again, so
    // the gRPC ones carry their port: without it gRPC takes 443.
    CHECK(NodeConfig{}.deployment_address == "127.0.0.1:50056");
    CHECK(NodeConfig{}.inference_address == "127.0.0.1:50057");
}

TEST_CASE("An opened service stays open when the settings are saved", "[open_ports]") {
    const auto path = std::filesystem::temp_directory_path() / "cyxwiz_test_node_open_ports.yaml";
    NodeConfig config;
    config.http_api_address = "192.0.2.7";
    REQUIRE(ConfigManager{}.SaveConfig(config, path.string()));
    NodeConfig read;
    REQUIRE(ConfigManager{}.LoadConfig(path.string(), read));
    CHECK(read.http_api_address == "192.0.2.7");
    std::filesystem::remove(path);
}

TEST_CASE("Which addresses only this machine reaches", "[open_ports]") {
    for (const char* closed : {"127.0.0.1", "127.0.0.1:50056", "localhost", "localhost:50054", "[::1]:8082", "[::1]", "::1", "127.8.0.1:1"}) {
        INFO(closed);
        CHECK(OnlyThisMachine(closed));
    }
    for (const char* open : {"0.0.0.0:50056", "[::]:50056", "192.0.2.7:8082", "localhost.example.com:1", "127.example.com:50054",
                             "127.0.0.1.example.com", "", "1127.0.0.1"}) {
        INFO(open);
        CHECK_FALSE(OnlyThisMachine(open));
    }
}
