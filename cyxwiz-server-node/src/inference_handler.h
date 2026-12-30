// inference_handler.h - gRPC InferenceService implementation
#pragma once

#include <grpcpp/grpcpp.h>
#include "inference.grpc.pb.h"
#include <memory>
#include <string>

namespace cyxwiz::servernode {

class DeploymentManager;

// gRPC InferenceService implementation
class InferenceServiceImpl final : public protocol::InferenceService::Service {
public:
    explicit InferenceServiceImpl(DeploymentManager& models) : models_(models) {}
    ~InferenceServiceImpl() override = default;

    // Run inference on a deployed model
    grpc::Status Infer(
        grpc::ServerContext* context,
        const protocol::InferRequest* request,
        protocol::InferResponse* response) override;

    // Get model input/output specifications
    grpc::Status GetModelInfo(
        grpc::ServerContext* context,
        const protocol::GetModelInfoRequest* request,
        protocol::GetModelInfoResponse* response) override;

private:
    DeploymentManager& models_;
};

// Server wrapper for easy lifecycle management
class InferenceServer {
public:
    InferenceServer(std::string address, DeploymentManager& models) : address_(std::move(address)), models_(models) {}
    ~InferenceServer() { Stop(); }

    // Start the gRPC server (non-blocking)
    bool Start();

    // Stop the server
    void Stop();

    // The one it listens on, once started: ":0" takes a free one
    int GetPort() const { return port_; }

private:
    const std::string address_;
    int port_ = 0;
    DeploymentManager& models_;
    std::unique_ptr<InferenceServiceImpl> service_;
    std::unique_ptr<grpc::Server> server_;
};

} // namespace cyxwiz::servernode
