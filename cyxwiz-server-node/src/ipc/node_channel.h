// node_channel.h - the way to the node, one for its window, its terminal and its commands
#pragma once

#include <grpcpp/grpcpp.h>

#include <memory>
#include <string>

namespace cyxwiz::servernode::ipc {

// Finds a node that starts within a few seconds. Left to itself gRPC tries less and less
// often, in the end every two minutes. GRPC_ARG_MIN_RECONNECT_BACKOFF_MS stays as it is: it
// is the time a node has to answer a new connection, and a busy one can take a while.
inline std::shared_ptr<grpc::Channel> ChannelToNode(const std::string& address) {
    grpc::ChannelArguments arguments;
    arguments.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, 500);
    arguments.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, 2000);
    return grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), arguments);
}

}  // namespace cyxwiz::servernode::ipc
