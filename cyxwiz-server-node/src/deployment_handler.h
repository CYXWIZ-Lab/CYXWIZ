#pragma once

#include <memory>
#include <string>
#include <grpcpp/grpcpp.h>
#include "deployment.grpc.pb.h"

namespace cyxwiz {
namespace servernode {

class DeploymentManager;

// What the Engine asks: to serve a model, which ones are served, and to stop one.
// `http_address`: where programs ask them, for the Engine to show.
class DeploymentServiceImpl final : public protocol::DeploymentService::Service {
public:
    DeploymentServiceImpl(DeploymentManager& models, std::string http_address)
        : models_(models), http_address_(std::move(http_address)) {}

    grpc::Status CreateDeployment(
        grpc::ServerContext* context,
        const protocol::CreateDeploymentRequest* request,
        protocol::CreateDeploymentResponse* response) override;

    grpc::Status StopDeployment(
        grpc::ServerContext* context,
        const protocol::StopDeploymentRequest* request,
        protocol::StopDeploymentResponse* response) override;

    grpc::Status GetDeployment(
        grpc::ServerContext* context,
        const protocol::GetDeploymentRequest* request,
        protocol::GetDeploymentResponse* response) override;

    grpc::Status ListDeployments(
        grpc::ServerContext* context,
        const protocol::ListDeploymentsRequest* request,
        protocol::ListDeploymentsResponse* response) override;

    // The same as to stop it: a model that is not served is not kept
    grpc::Status DeleteDeployment(
        grpc::ServerContext* context,
        const protocol::DeleteDeploymentRequest* request,
        protocol::DeleteDeploymentResponse* response) override;

private:
    DeploymentManager& models_;
    const std::string http_address_;
};

// Main handler class that manages the gRPC server lifecycle
class DeploymentHandler {
public:
    DeploymentHandler(std::string listen_address, DeploymentManager& models)
        : listen_address_(std::move(listen_address)), models_(models) {}
    ~DeploymentHandler() { Stop(); }

    bool Start(const std::string& http_address);
    void Stop();

    int GetPort() const { return port_; }  // the one it listens on, once started: ":0" takes a free one

private:
    const std::string listen_address_;
    int port_ = 0;
    DeploymentManager& models_;
    std::unique_ptr<DeploymentServiceImpl> service_;
    std::unique_ptr<grpc::Server> server_;
};

} // namespace servernode
} // namespace cyxwiz
