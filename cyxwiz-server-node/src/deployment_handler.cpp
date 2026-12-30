#include "deployment_handler.h"
#include "deployment_manager.h"
#include "core/grpc_listen.h"
#include <spdlog/spdlog.h>
#include <grpcpp/ext/proto_server_reflection_plugin.h>
#include <grpcpp/health_check_service_interface.h>

namespace cyxwiz {
namespace servernode {

namespace {

void Fill(protocol::Deployment* deployment, const ServedModelInfo& info, const std::string& http_address) {
    deployment->set_deployment_id(info.model.id);
    auto* config = deployment->mutable_config();
    config->set_type(protocol::DEPLOYMENT_TYPE_LOCAL_NODE);
    config->set_gpu_layers(info.model.gpu_layers);
    config->set_context_size(info.model.context_size);
    config->mutable_model()->set_name(info.model.name);
    config->mutable_model()->set_local_path(info.model.path);
    config->mutable_model()->set_size_bytes(static_cast<int64_t>(info.model.file_bytes));
    config->mutable_model()->set_format(info.model.format == "cyxmodel" ? protocol::MODEL_FORMAT_CYXMODEL
                                        : info.model.format == "onnx"   ? protocol::MODEL_FORMAT_ONNX
                                        : info.model.format == "gguf"   ? protocol::MODEL_FORMAT_GGUF
                                                                        : protocol::MODEL_FORMAT_TORCHSCRIPT);
    deployment->set_status(info.state == ModelState::Answers   ? protocol::DEPLOYMENT_STATUS_RUNNING
                           : info.state == ModelState::Loading ? protocol::DEPLOYMENT_STATUS_LOADING
                                                               : protocol::DEPLOYMENT_STATUS_FAILED);
    deployment->set_status_message(info.problem);
    deployment->set_started_at(info.since);
    deployment->set_endpoint_url(http_address);
    deployment->set_total_requests(static_cast<int64_t>(info.requests));
    deployment->set_avg_latency_ms(info.mean_ms);
}

template <class Response>
grpc::Status Stop(DeploymentManager& models, const std::string& id, Response* response) {
    if (models.Stop(id).found) {
        response->set_status(protocol::STATUS_SUCCESS);
    } else {
        response->set_status(protocol::STATUS_FAILED);
        response->mutable_error()->set_message("The node does not serve this model any more.");
    }
    return grpc::Status::OK;
}

}  // namespace

grpc::Status DeploymentServiceImpl::CreateDeployment(
    grpc::ServerContext* /*context*/,
    const protocol::CreateDeploymentRequest* request,
    protocol::CreateDeploymentResponse* response) {

    const auto& config = request->config();
    core::ServedModel model;
    model.name = config.model().name();
    model.path = config.model().local_path();
    model.gpu_layers = config.gpu_layers();
    model.context_size = config.context_size();
    const auto taken = models_.Serve(std::move(model));
    if (taken.id.empty()) {
        response->set_status(protocol::STATUS_FAILED);
        response->mutable_error()->set_message(taken.problem);
        return grpc::Status::OK;
    }
    response->set_status(protocol::STATUS_SUCCESS);
    for (const auto& info : models_.List()) {
        if (info.model.id == taken.id) Fill(response->mutable_deployment(), info, http_address_);
    }
    return grpc::Status::OK;
}

grpc::Status DeploymentServiceImpl::StopDeployment(
    grpc::ServerContext* /*context*/,
    const protocol::StopDeploymentRequest* request,
    protocol::StopDeploymentResponse* response) {
    return Stop(models_, request->deployment_id(), response);
}

grpc::Status DeploymentServiceImpl::DeleteDeployment(
    grpc::ServerContext* /*context*/,
    const protocol::DeleteDeploymentRequest* request,
    protocol::DeleteDeploymentResponse* response) {
    return Stop(models_, request->deployment_id(), response);
}

grpc::Status DeploymentServiceImpl::GetDeployment(
    grpc::ServerContext* /*context*/,
    const protocol::GetDeploymentRequest* request,
    protocol::GetDeploymentResponse* response) {

    for (const auto& info : models_.List()) {
        if (info.model.id != request->deployment_id()) continue;
        Fill(response->mutable_deployment(), info, http_address_);
        return grpc::Status::OK;
    }
    return grpc::Status(grpc::StatusCode::NOT_FOUND, "The node does not serve this model any more.");
}

grpc::Status DeploymentServiceImpl::ListDeployments(
    grpc::ServerContext* /*context*/,
    const protocol::ListDeploymentsRequest* /*request*/,
    protocol::ListDeploymentsResponse* response) {

    for (const auto& info : models_.List()) Fill(response->add_deployments(), info, http_address_);
    response->set_total_count(response->deployments_size());
    return grpc::Status::OK;
}

bool DeploymentHandler::Start(const std::string& http_address) {
    if (server_) return true;
    service_ = std::make_unique<DeploymentServiceImpl>(models_, http_address);
    grpc::EnableDefaultHealthCheckService(true);
    grpc::reflection::InitProtoReflectionServerBuilderPlugin();
    grpc::ServerBuilder builder;
    core::ListenExclusively(builder, listen_address_, grpc::InsecureServerCredentials(), &port_);
    builder.RegisterService(service_.get());
    server_ = builder.BuildAndStart();
    if (!server_) spdlog::error("The deployment service cannot listen on {}", listen_address_);
    return server_ != nullptr;
}

void DeploymentHandler::Stop() {
    if (!server_) return;
    server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(2));  // an idle connection can stay open
    server_.reset();
    service_.reset();
}

} // namespace servernode
} // namespace cyxwiz
