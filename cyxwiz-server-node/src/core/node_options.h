// node_options.h - the options of the daemon that decide over its settings file:
// the daemon obeys them, and the window says that they do
#pragma once

#include "core/backend_manager.h"

#include <string>

namespace cyxwiz::servernode::core {

struct NodeOptions {
    std::string server;          // --server=
    std::string central_server;  // --central-server=
    int http_port = 0;           // --http-port=; 0: not given
    bool DecidesServer() const { return !server.empty() || !central_server.empty(); }

    // Takes one word of the command line; false: it is none of these. The last one counts.
    bool Take(const std::string& argument);
};

template <class Arguments>
NodeOptions OptionsOf(const Arguments& arguments) {
    NodeOptions options;
    for (const auto& argument : arguments) options.Take(argument);
    return options;
}

// What a node with these settings and options runs with. The addresses are the
// ones it uses: `central_server` and `auth_api_url`, without a `cyxwiz_server`.
NodeConfig WithOptions(NodeConfig settings, const NodeOptions& options);

// Which option decides, for the owner; empty: the settings do
std::string ServerDecidedBy(const NodeOptions& options);
std::string PortDecidedBy(const NodeOptions& options);

// Why a change of the settings would do nothing: an option decides. Empty: it counts.
std::string DecidedByOption(const NodeConfig& before, const NodeConfig& after, const NodeOptions& options);

}  // namespace cyxwiz::servernode::core
