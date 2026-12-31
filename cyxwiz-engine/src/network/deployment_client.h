// deployment_client.h - gRPC client for deploying models to Server Node
#pragma once

#include <string>
#include <memory>
#include <vector>

// Fix Windows macro conflict with protobuf DeviceCapabilities message
#ifdef _WIN32
#ifdef DeviceCapabilities
#undef DeviceCapabilities
#endif
#endif

#include <grpcpp/grpcpp.h>
#include "deployment.grpc.pb.h"

namespace network {

/**
 * Configuration for model deployment
 */
struct DeploymentConfig {
    std::string model_path;         // UTF-8; the node opens this file, so both run on one computer
    int gpu_layers = 0;             // GPU layers of a language model (0 = CPU only)
    int context_size = 2048;        // Context window size of a language model
};

/**
 * Result of a deployment operation
 */
struct DeploymentResult {
    bool success = false;
    std::string deployment_id;
    std::string endpoint_url;
    std::string error_message;
};

/**
 * Summary of an active deployment
 */
struct DeploymentSummary {
    std::string id;
    std::string model_name;
    std::string model_path;
    int status = 0;              // DeploymentStatus enum
    std::string status_message;  // why it could not be loaded
    std::string endpoint_url;
    uint64_t request_count = 0;
};

/**
 * DeploymentClient - Connect to Server Node and manage deployments
 *
 * Uses gRPC to communicate with the Server Node's DeploymentService
 * on port 50056 (default).
 */
class DeploymentClient {
public:
    DeploymentClient();
    ~DeploymentClient();

    // Non-copyable
    DeploymentClient(const DeploymentClient&) = delete;
    DeploymentClient& operator=(const DeploymentClient&) = delete;

    /**
     * Connect to Server Node
     * @param server_address Address in format "host:port" (e.g., "localhost:50056")
     * @return true if connected successfully
     */
    bool Connect(const std::string& server_address);

    /**
     * Disconnect from Server Node
     */
    void Disconnect();

    /**
     * Check if connected
     */
    bool IsConnected() const { return connected_; }

    /**
     * Get server address
     */
    const std::string& GetServerAddress() const { return server_address_; }

    /**
     * Deploy a model (blocking)
     * @param config Deployment configuration
     * @return Result with deployment_id and endpoint_url on success
     */
    DeploymentResult Deploy(const DeploymentConfig& config);

    /**
     * List active deployments
     * @param deployments Output vector of deployment summaries
     * @return true if successful
     */
    bool ListDeployments(std::vector<DeploymentSummary>& deployments);

    /**
     * Stop a deployment
     * @param deployment_id Deployment ID to stop
     * @return true if stopped successfully
     */
    bool StopDeployment(const std::string& deployment_id);

    /**
     * Get last error message
     */
    const std::string& GetLastError() const { return last_error_; }

    /**
     * Set JWT authentication token
     * @param token JWT token to include in requests
     */
    void SetAuthToken(const std::string& token) { auth_token_ = token; }

    /**
     * Clear authentication token
     */
    void ClearAuthToken() { auth_token_.clear(); }

    /**
     * Check if auth token is set
     */
    bool HasAuthToken() const { return !auth_token_.empty(); }

private:
    // Add authorization header to gRPC context
    void AddAuthMetadata(grpc::ClientContext& context);

    bool connected_ = false;
    std::string server_address_;
    std::string last_error_;
    std::string auth_token_;  // JWT token for authentication

    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<cyxwiz::protocol::DeploymentService::Stub> stub_;
};

} // namespace network
