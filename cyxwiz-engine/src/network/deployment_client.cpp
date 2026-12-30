// deployment_client.cpp - gRPC client for Server Node deployment
#include "deployment_client.h"
#include "../core/path_text.h"
#include <spdlog/spdlog.h>
#include <filesystem>
#include <chrono>

namespace network {

namespace fs = std::filesystem;

DeploymentClient::DeploymentClient() = default;

void DeploymentClient::AddAuthMetadata(grpc::ClientContext& context) {
    if (!auth_token_.empty()) {
        // Add Bearer token to authorization header
        context.AddMetadata("authorization", "Bearer " + auth_token_);
        spdlog::debug("Added auth token to deployment request");
    }
}

DeploymentClient::~DeploymentClient() { Disconnect(); }

bool DeploymentClient::Connect(const std::string& server_address) {
    spdlog::info("Connecting to Server Node: {}", server_address);

    try {
        // Create channel
        channel_ = grpc::CreateChannel(server_address, grpc::InsecureChannelCredentials());

        // Create stub
        stub_ = cyxwiz::protocol::DeploymentService::NewStub(channel_);

        // Actually wait for connection with timeout (3 seconds)
        // gRPC channels are lazy - they don't connect until an RPC is made
        // GetState(true) triggers a connection attempt
        channel_->GetState(true);

        // Wait for the channel to be connected or fail
        auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(3);
        bool connected = channel_->WaitForConnected(deadline);

        if (!connected) {
            auto state = channel_->GetState(false);
            if (state == GRPC_CHANNEL_TRANSIENT_FAILURE) {
                last_error_ = "Connection refused - Server Node not running";
            } else if (state == GRPC_CHANNEL_CONNECTING) {
                last_error_ = "Connection timed out - Server Node unreachable";
            } else {
                last_error_ = "Failed to connect: Channel state " + std::to_string(state);
            }
            spdlog::error("{}", last_error_);
            stub_.reset();
            channel_.reset();
            return false;
        }

        server_address_ = server_address;
        connected_ = true;
        spdlog::info("Connected to Server Node: {}", server_address);
        return true;

    } catch (const std::exception& e) {
        last_error_ = std::string("Connection error: ") + e.what();
        spdlog::error("{}", last_error_);
        connected_ = false;
        stub_.reset();
        channel_.reset();
        return false;
    }
}

void DeploymentClient::Disconnect() {
    if (connected_) {
        spdlog::info("Disconnecting from Server Node");
        stub_.reset();
        channel_.reset();
        connected_ = false;
        server_address_.clear();
    }
}

DeploymentResult DeploymentClient::Deploy(const DeploymentConfig& config) {
    DeploymentResult result;

    if (!connected_ || !stub_) {
        result.error_message = "Not connected to Server Node";
        spdlog::error("{}", result.error_message);
        return result;
    }

    // Validate model path exists
    const auto file = cyxwiz::PathFromText(config.model_path);
    std::error_code ec;
    if (!fs::exists(file, ec)) {
        result.error_message = "Model file not found: " + config.model_path;
        spdlog::error("{}", result.error_message);
        return result;
    }

    spdlog::info("Deploying model: {}", config.model_path);

    try {
        // Build request
        cyxwiz::protocol::CreateDeploymentRequest request;
        auto* deploy_config = request.mutable_config();

        // Set deployment type to local server node
        deploy_config->set_type(cyxwiz::protocol::DEPLOYMENT_TYPE_LOCAL_NODE);

        // The model has its name from the package, or from its file
        auto* model_info = deploy_config->mutable_model();
        model_info->set_local_path(cyxwiz::PathText(fs::absolute(file)));

        // Detect format from extension
        const std::string ext = cyxwiz::PathText(file.extension());
        if (ext == ".cyxmodel") {
            model_info->set_format(cyxwiz::protocol::MODEL_FORMAT_CYXMODEL);
        } else if (ext == ".onnx") {
            model_info->set_format(cyxwiz::protocol::MODEL_FORMAT_ONNX);
        } else if (ext == ".gguf") {
            model_info->set_format(cyxwiz::protocol::MODEL_FORMAT_GGUF);
        } else if (ext == ".safetensors") {
            model_info->set_format(cyxwiz::protocol::MODEL_FORMAT_SAFETENSORS);
        } else {
            model_info->set_format(cyxwiz::protocol::MODEL_FORMAT_UNKNOWN);
        }

        model_info->set_source(cyxwiz::protocol::MODEL_SOURCE_LOCAL);
        if (fs::is_regular_file(file, ec)) model_info->set_size_bytes(static_cast<int64_t>(fs::file_size(file)));

        deploy_config->set_gpu_layers(config.gpu_layers);
        deploy_config->set_context_size(config.context_size);

        // Make RPC call
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(60));
        AddAuthMetadata(context);

        cyxwiz::protocol::CreateDeploymentResponse response;
        grpc::Status status = stub_->CreateDeployment(&context, request, &response);

        if (!status.ok()) {
            result.error_message = "gRPC error: " + status.error_message();
            spdlog::error("{}", result.error_message);
            return result;
        }

        if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
            result.error_message = response.has_error() ?
                response.error().message() : "Deployment failed";
            spdlog::error("{}", result.error_message);
            return result;
        }

        // Success
        const auto& deployment = response.deployment();
        result.success = true;
        result.deployment_id = deployment.deployment_id();
        result.endpoint_url = deployment.endpoint_url();

        spdlog::info("Deployment created: id={}, endpoint={}", result.deployment_id, result.endpoint_url);
        return result;

    } catch (const std::exception& e) {
        result.error_message = std::string("Exception: ") + e.what();
        spdlog::error("{}", result.error_message);
        return result;
    }
}

bool DeploymentClient::ListDeployments(std::vector<DeploymentSummary>& deployments) {
    deployments.clear();

    if (!connected_ || !stub_) {
        last_error_ = "Not connected to Server Node";
        spdlog::error("{}", last_error_);
        return false;
    }

    try {
        cyxwiz::protocol::ListDeploymentsRequest request;
        request.set_page_size(100);

        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        AddAuthMetadata(context);

        cyxwiz::protocol::ListDeploymentsResponse response;
        grpc::Status status = stub_->ListDeployments(&context, request, &response);

        if (!status.ok()) {
            last_error_ = "gRPC error: " + status.error_message();
            spdlog::error("{}", last_error_);
            return false;
        }

        for (const auto& deployment : response.deployments()) {
            DeploymentSummary summary;
            summary.id = deployment.deployment_id();
            summary.model_name = deployment.config().model().name();
            summary.model_path = deployment.config().model().local_path();
            summary.status = static_cast<int>(deployment.status());
            summary.status_message = deployment.status_message();
            summary.endpoint_url = deployment.endpoint_url();
            summary.request_count = deployment.total_requests();

            deployments.push_back(summary);
        }

        spdlog::debug("Listed {} deployments", deployments.size());
        return true;

    } catch (const std::exception& e) {
        last_error_ = std::string("Exception: ") + e.what();
        spdlog::error("{}", last_error_);
        return false;
    }
}

bool DeploymentClient::StopDeployment(const std::string& deployment_id) {
    if (!connected_ || !stub_) {
        last_error_ = "Not connected to Server Node";
        spdlog::error("{}", last_error_);
        return false;
    }

    spdlog::info("Stopping deployment: {}", deployment_id);

    try {
        cyxwiz::protocol::StopDeploymentRequest request;
        request.set_deployment_id(deployment_id);

        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(30));
        AddAuthMetadata(context);

        cyxwiz::protocol::StopDeploymentResponse response;
        grpc::Status status = stub_->StopDeployment(&context, request, &response);

        if (!status.ok()) {
            last_error_ = "gRPC error: " + status.error_message();
            spdlog::error("{}", last_error_);
            return false;
        }

        if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
            last_error_ = response.has_error() ?
                response.error().message() : "Stop failed";
            spdlog::error("{}", last_error_);
            return false;
        }

        spdlog::info("Deployment stopped: {}", deployment_id);
        return true;

    } catch (const std::exception& e) {
        last_error_ = std::string("Exception: ") + e.what();
        spdlog::error("{}", last_error_);
        return false;
    }
}

} // namespace network
