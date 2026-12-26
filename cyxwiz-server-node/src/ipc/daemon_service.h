// daemon_service.h - gRPC service for daemon management (IPC)
#pragma once

#include "core/node_status.h"

#include <grpcpp/grpcpp.h>
#include <daemon.grpc.pb.h>
#include <memory>
#include <string>
#include <atomic>
#include <mutex>
#include <vector>
#include <functional>

namespace cyxwiz::servernode {

class JobExecutor;
class DeploymentManager;
class NodeClient;

namespace core {
    class MetricsCollector;
    class StateManager;
    class ConfigManager;
}

namespace ipc {

// Ends the daemon, and with `again` starts it anew
using EndDaemon = std::function<void(bool again)>;
// Stops a job for the node's owner; false: there is no such job
using StopJob = std::function<bool(const std::string& job_id)>;
// When the last running reservation ends (Unix time); 0: none runs
using ReservedUntil = std::function<std::int64_t()>;

class DaemonServiceImpl final : public cyxwiz::daemon::DaemonService::Service {
public:
    DaemonServiceImpl(
        const std::string& node_id,
        StopJob stop_job,
        ReservedUntil reserved_until,
        DeploymentManager* deployment_manager,
        NodeClient* node_client,
        core::MetricsCollector* metrics,
        core::StateManager* state,
        core::ConfigManager* config
    );

    ~DaemonServiceImpl();

    void SetEndDaemon(EndDaemon end);

    // How the node is doing now
    core::NodeStatus Status() const;

    // Start the gRPC server
    bool Start(const std::string& address);
    void Stop();
    bool IsRunning() const { return running_.load(); }

    // gRPC Service Methods - Status & Metrics
    grpc::Status GetStatus(grpc::ServerContext* context,
        const cyxwiz::daemon::GetStatusRequest* request,
        cyxwiz::daemon::GetStatusResponse* response) override;

    grpc::Status GetMetrics(grpc::ServerContext* context,
        const cyxwiz::daemon::GetMetricsRequest* request,
        cyxwiz::daemon::GetMetricsResponse* response) override;

    grpc::Status StreamMetrics(grpc::ServerContext* context,
        const cyxwiz::daemon::StreamMetricsRequest* request,
        grpc::ServerWriter<cyxwiz::daemon::MetricsUpdate>* writer) override;

    // Jobs
    grpc::Status ListJobs(grpc::ServerContext* context,
        const cyxwiz::daemon::ListJobsRequest* request,
        cyxwiz::daemon::ListJobsResponse* response) override;

    grpc::Status GetJob(grpc::ServerContext* context,
        const cyxwiz::daemon::GetJobRequest* request,
        cyxwiz::daemon::GetJobResponse* response) override;

    grpc::Status CancelJob(grpc::ServerContext* context,
        const cyxwiz::daemon::CancelJobRequest* request,
        cyxwiz::daemon::CancelJobResponse* response) override;

    grpc::Status StreamJobUpdates(grpc::ServerContext* context,
        const cyxwiz::daemon::StreamJobUpdatesRequest* request,
        grpc::ServerWriter<cyxwiz::daemon::JobUpdate>* writer) override;

    // Deployments
    grpc::Status ListDeployments(grpc::ServerContext* context,
        const cyxwiz::daemon::ListDeploymentsRequest* request,
        cyxwiz::daemon::ListDeploymentsResponse* response) override;

    grpc::Status DeployModel(grpc::ServerContext* context,
        const cyxwiz::daemon::DeployModelRequest* request,
        cyxwiz::daemon::DeployModelResponse* response) override;

    grpc::Status UndeployModel(grpc::ServerContext* context,
        const cyxwiz::daemon::UndeployModelRequest* request,
        cyxwiz::daemon::UndeployModelResponse* response) override;

    grpc::Status GetDeploymentStatus(grpc::ServerContext* context,
        const cyxwiz::daemon::GetDeploymentStatusRequest* request,
        cyxwiz::daemon::GetDeploymentStatusResponse* response) override;

    // Models
    grpc::Status ListLocalModels(grpc::ServerContext* context,
        const cyxwiz::daemon::ListLocalModelsRequest* request,
        cyxwiz::daemon::ListLocalModelsResponse* response) override;

    grpc::Status ScanModels(grpc::ServerContext* context,
        const cyxwiz::daemon::ScanModelsRequest* request,
        cyxwiz::daemon::ScanModelsResponse* response) override;

    grpc::Status DeleteModel(grpc::ServerContext* context,
        const cyxwiz::daemon::DeleteModelRequest* request,
        cyxwiz::daemon::DeleteModelResponse* response) override;

    // API Keys
    grpc::Status ListAPIKeys(grpc::ServerContext* context,
        const cyxwiz::daemon::ListAPIKeysRequest* request,
        cyxwiz::daemon::ListAPIKeysResponse* response) override;

    grpc::Status CreateAPIKey(grpc::ServerContext* context,
        const cyxwiz::daemon::CreateAPIKeyRequest* request,
        cyxwiz::daemon::CreateAPIKeyResponse* response) override;

    grpc::Status RevokeAPIKey(grpc::ServerContext* context,
        const cyxwiz::daemon::RevokeAPIKeyRequest* request,
        cyxwiz::daemon::RevokeAPIKeyResponse* response) override;

    // Configuration
    grpc::Status GetConfig(grpc::ServerContext* context,
        const cyxwiz::daemon::GetConfigRequest* request,
        cyxwiz::daemon::GetConfigResponse* response) override;

    grpc::Status SetConfig(grpc::ServerContext* context,
        const cyxwiz::daemon::SetConfigRequest* request,
        cyxwiz::daemon::SetConfigResponse* response) override;

    // Earnings
    grpc::Status GetEarnings(grpc::ServerContext* context,
        const cyxwiz::daemon::GetEarningsRequest* request,
        cyxwiz::daemon::GetEarningsResponse* response) override;

    // Logs
    grpc::Status GetLogs(grpc::ServerContext* context,
        const cyxwiz::daemon::GetLogsRequest* request,
        cyxwiz::daemon::GetLogsResponse* response) override;

    grpc::Status StreamLogs(grpc::ServerContext* context,
        const cyxwiz::daemon::StreamLogsRequest* request,
        grpc::ServerWriter<cyxwiz::daemon::LogEntry>* writer) override;

    // Daemon Control
    grpc::Status Shutdown(grpc::ServerContext* context,
        const cyxwiz::daemon::ShutdownRequest* request,
        cyxwiz::daemon::ShutdownResponse* response) override;

    grpc::Status Restart(grpc::ServerContext* context,
        const cyxwiz::daemon::RestartRequest* request,
        cyxwiz::daemon::RestartResponse* response) override;

    // Resource Allocation & Central Server Connection
    grpc::Status SignIn(grpc::ServerContext* context,
        const daemon::SignInRequest* request,
        daemon::SignInResponse* response) override;

    grpc::Status SetAllocations(grpc::ServerContext* context,
        const cyxwiz::daemon::SetAllocationsRequest* request,
        cyxwiz::daemon::SetAllocationsResponse* response) override;

    grpc::Status DisconnectFromCentral(grpc::ServerContext* context,
        const cyxwiz::daemon::DisconnectFromCentralRequest* request,
        cyxwiz::daemon::DisconnectFromCentralResponse* response) override;

private:
    std::string node_id_;
    StopJob stop_job_;
    ReservedUntil reserved_until_;
    DeploymentManager* deployment_manager_;
    NodeClient* node_client_;
    core::MetricsCollector* metrics_;
    core::StateManager* state_;
    core::ConfigManager* config_;

    std::unique_ptr<grpc::Server> server_;
    std::atomic<bool> running_{false};
    int64_t start_time_;

    EndDaemon end_daemon_;
    std::mutex callback_mutex_;

    // One at a time: signing in, registering and leaving the central server.
    std::mutex account_mutex_;
};

} // namespace ipc
} // namespace cyxwiz::servernode
