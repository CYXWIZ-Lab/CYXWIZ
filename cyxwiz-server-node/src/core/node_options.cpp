#include "core/node_options.h"

#include <cstdlib>
#include <string_view>

namespace cyxwiz::servernode::core {

bool NodeOptions::Take(const std::string& argument) {
    const auto value = [&](std::string_view name) {
        return argument.rfind(name, 0) == 0 ? argument.c_str() + name.size() : nullptr;
    };
    if (const char* address = value("--server=")) {
        server = address;
    } else if (const char* central = value("--central-server=")) {
        central_server = central;
    } else if (const char* port = value("--http-port=")) {
        http_port = std::atoi(port);
    } else {
        return false;
    }
    return true;
}

NodeConfig WithOptions(NodeConfig settings, const NodeOptions& options) {
    const NodeConfig standard;
    if (!options.server.empty()) settings.cyxwiz_server = options.server;
    settings.auth_api_url = settings.AuthApiUrl();
    settings.central_server = options.central_server.empty() ? settings.CentralAddress() : options.central_server;
    settings.cyxwiz_server.clear();
    if (settings.auth_api_url.empty()) settings.auth_api_url = standard.auth_api_url;
    if (settings.central_server.empty()) settings.central_server = standard.central_server;
    if (options.http_port > 0) settings.http_api_port = options.http_port;
    return settings;
}

std::string ServerDecidedBy(const NodeOptions& options) {
    if (!options.server.empty()) return "This node was started with --server=, and that decides its server.";
    if (!options.central_server.empty()) return "This node was started with --central-server=, and that decides its central server.";
    return {};
}

std::string PortDecidedBy(const NodeOptions& options) {
    return options.http_port > 0 ? "This node was started with --http-port=, and that decides the port of its models." : "";
}

std::string DecidedByOption(const NodeConfig& before, const NodeConfig& after, const NodeOptions& options) {
    const bool accounts = !options.server.empty() && before.auth_api_url != after.auth_api_url;
    std::string decided;
    if (accounts || before.cyxwiz_server != after.cyxwiz_server || before.central_server != after.central_server) {
        decided = ServerDecidedBy(options);
    }
    if (decided.empty() && before.http_api_port != after.http_api_port) decided = PortDecidedBy(options);
    return decided.empty() ? "" : decided + " Nothing was changed. Start the node without this option to choose here.";
}

}  // namespace cyxwiz::servernode::core
