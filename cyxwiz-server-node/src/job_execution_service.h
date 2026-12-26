#pragma once

#include <grpcpp/grpcpp.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <condition_variable>
#include <mutex>
#include <atomic>

#include "execution.grpc.pb.h"
#include "auth/p2p_jwt_validator.h"
#include "core/job_admission.h"

// Forward declarations - JobExecutor is in servernode namespace
namespace cyxwiz {
namespace servernode {
class JobExecutor;
class NodeClient;  // For communicating with Central Server
}
namespace server_node {
class RemoteDatasetFetcher;
class CloudDatasetFetcher;
}
}

namespace cyxwiz {
namespace server_node {

/**
 * JobExecutionService - P2P service for direct Engine→Node communication
 *
 * This service runs on port 50052 and handles:
 * - Direct connections from Engines with auth tokens
 * - Job acceptance and execution
 * - Real-time streaming of training metrics
 * - Model weights transfer
 */
class JobExecutionServiceImpl final : public cyxwiz::protocol::JobExecutionService::Service {
public:
    JobExecutionServiceImpl();
    ~JobExecutionServiceImpl();

    // Initialize the service with dependencies
    void Initialize(std::shared_ptr<cyxwiz::servernode::JobExecutor> executor,
                   const std::string& central_server_address,
                   const std::string& node_id,
                   const std::string& p2p_secret);

    // Set the NodeClient for Central Server communication
    // Call before StartServer: job outcomes and the reservation end reach
    // the Central Server through it (TOFIX118 gap 1).
    void SetNodeClient(std::shared_ptr<cyxwiz::servernode::NodeClient> client) {
        node_client_ = std::move(client);
    }

    // Start the P2P server on the specified port (":0" picks a free one;
    // BoundPort() then says which)
    bool StartServer(const std::string& listen_address = "0.0.0.0:50052");

    // The port the running server listens on; 0 when it is not running.
    int BoundPort() const { return bound_port_; }

    // Stop the P2P server: running jobs stop with a checkpoint, their Engines
    // are told, and no reservation is reported as over.
    void StopServer();

    // Starts a job the central server assigned, if there is room for it beside
    // the reservations; else says why not.
    std::string StartAssignedJob(const cyxwiz::protocol::JobConfig& config);

    // ========== gRPC Service Methods ==========

    /**
     * ConnectToNode - Engine establishes connection with auth token
     */
    grpc::Status ConnectToNode(
        grpc::ServerContext* context,
        const cyxwiz::protocol::ConnectRequest* request,
        cyxwiz::protocol::ConnectResponse* response) override;

    /**
     * DisconnectFromNode - Engine disconnects from node (cleanup)
     */
    grpc::Status DisconnectFromNode(
        grpc::ServerContext* context,
        const cyxwiz::protocol::DisconnectRequest* request,
        cyxwiz::protocol::DisconnectResponse* response) override;

    /**
     * SendJob - Engine sends job details and dataset
     */
    grpc::Status SendJob(
        grpc::ServerContext* context,
        const cyxwiz::protocol::SendJobRequest* request,
        cyxwiz::protocol::SendJobResponse* response) override;

    /**
     * StreamTrainingMetrics - Bidirectional streaming for real-time updates
     */
    grpc::Status StreamTrainingMetrics(
        grpc::ServerContext* context,
        grpc::ServerReaderWriter<cyxwiz::protocol::TrainingUpdate,
                                cyxwiz::protocol::TrainingCommand>* stream) override;

    /**
     * DownloadWeights - Engine downloads final model weights
     */
    grpc::Status DownloadWeights(
        grpc::ServerContext* context,
        const cyxwiz::protocol::DownloadRequest* request,
        grpc::ServerWriter<cyxwiz::protocol::WeightsChunk>* writer) override;

    // ========== P2P Training Control RPCs ==========

    /**
     * PauseTraining - Pause training and save checkpoint
     */
    grpc::Status PauseTraining(
        grpc::ServerContext* context,
        const cyxwiz::protocol::PauseTrainingRequest* request,
        cyxwiz::protocol::PauseTrainingResponse* response) override;

    /**
     * ResumeTraining - Resume training from checkpoint
     */
    grpc::Status ResumeTraining(
        grpc::ServerContext* context,
        const cyxwiz::protocol::ResumeTrainingRequest* request,
        cyxwiz::protocol::ResumeTrainingResponse* response) override;

    /**
     * CancelTraining - Cancel training and optionally save partial model
     */
    grpc::Status CancelTraining(
        grpc::ServerContext* context,
        const cyxwiz::protocol::CancelTrainingRequest* request,
        cyxwiz::protocol::CancelTrainingResponse* response) override;

private:
    // Connection tracking
    struct ConnectionInfo {
        std::string job_id;
        std::string engine_address;
        std::string auth_token;
        int64_t connected_at;
        bool is_authenticated;
        // From the Central Server's token (TOFIX118 gap 2).
        std::string reservation_id;
        int64_t reservation_expires = 0;  // Unix time
    };

    // Reservation limits (minimal - user paid for time, can use it freely)
    static constexpr int MIN_EPOCHS_PER_JOB = 1;             // Minimum epochs per job
    // NO max jobs limit - user paid for time, can submit unlimited jobs

    // Job tracking
    struct JobSession {
        std::string job_id;
        std::string reservation_id;
        std::string engine_address;
        cyxwiz::protocol::JobConfig job_config;
        std::atomic<bool> is_running{false};
        std::atomic<bool> is_paused{false};
        std::atomic<bool> should_stop{false};
        std::atomic<bool> stream_started{false};  // True when StreamTrainingMetrics is called
        std::string final_weights_path;
        std::mutex metrics_mutex;
        cyxwiz::protocol::TrainingProgress latest_progress;

        // Timestamp for stale job detection
        std::chrono::steady_clock::time_point created_at{std::chrono::steady_clock::now()};
        // The last job's time split and environment, reported to the central
        // server with its completion (TOFIX118 P3).
        cyxwiz::protocol::JobTiming last_job_timing;
        cyxwiz::protocol::EnvironmentFingerprint last_job_environment;

        // Dataset download of a remote:// job (runs before training)
        std::shared_ptr<RemoteDatasetFetcher> dataset_fetcher;
        std::shared_ptr<CloudDatasetFetcher> cloud_fetcher;  // CyxCloud sources (TOFIX164)
        std::mutex dataset_fetcher_mutex;

        // Checkpoint state for pause/resume
        std::string checkpoint_path;
        std::atomic<int> paused_at_epoch{0};
        std::atomic<int> paused_at_batch{0};
        std::atomic<int> completed_epochs{0};

        // Condition variable for pause/resume synchronization
        std::condition_variable pause_cv;
        std::mutex pause_mutex;

        // Reservation-based tracking (multiple jobs per reservation)
        std::atomic<int> jobs_completed_in_reservation{0};
        std::atomic<bool> waiting_for_new_job{false};
        std::chrono::steady_clock::time_point reservation_start;
        // When the reservation ends (Unix time), from the Central Server's
        // token; an extension token moves it (TOFIX118 gaps 2, 5).
        std::atomic<int64_t> reservation_expires{0};
        // The reservation ran out while this session was open (gap 6).
        std::atomic<bool> reservation_expired{false};

        // HOTEL ROOM MODEL: Track engine connection status
        std::atomic<bool> engine_connected{true};
        std::chrono::steady_clock::time_point engine_disconnect_time;

        // The reservation's Engine is back and sent a job: another session has
        // the reservation now, and this one's stream only has to end.
        std::atomic<bool> replaced{false};
        std::mutex end_mutex;
        std::condition_variable end_cv;
        std::shared_ptr<JobSession> earlier;    // the session this one replaced; guarded by jobs_mutex_
        std::vector<std::string> earlier_runs;  // jobs of the replaced sessions, which may still stop; the same
        grpc::ServerContext* stream_context = nullptr;  // while its stream is open; guarded by end_mutex
    };

    // Why this node does not take a job; no reason: it takes it.
    struct Refusal {
        cyxwiz::TrainingFailureKind kind = cyxwiz::TrainingFailureKind::None;
        std::string reason;
        explicit operator bool() const { return !reason.empty(); }
        std::string Text() const;
    };
    enum class Moment { Accept, Start };
    // The one check of every job, whoever sends it: the owner's limits, the
    // device jobs train on and its memory. At the start of a job that was
    // accepted: the device again, for what the owner lends may have changed.
    // Call with jobs_mutex_ held.
    Refusal RefusalNow(const cyxwiz::protocol::JobConfig& config, const std::string& reservation_id,
                       Moment moment) const;
    // The token's claims if it is valid for this job on this node.
    std::optional<cyxwiz::P2PAuthClaims> VerifyAuthToken(const std::string& token, const std::string& job_id);
    // `only`: nothing is done when the job has another session by now.
    void CleanupJob(const std::string& job_id, const JobSession* only = nullptr);
    // Its jobs, or only those whose stream never started: another one may still train.
    void CleanupJobsFromEngine(const std::string& engine_address, bool only_never_streamed);
    void CleanupStaleJobs();  // Cleanup jobs that were created but never started
    // Waits until the runs that `session` replaced have ended: they use the job's
    // folders. False: one still runs after a minute.
    bool WaitForEarlierRuns(JobSession& session, const std::string& job_id);
    // What admission judges a job against (TOFIX118 P4b).
    cyxwiz::AdmissionFacts GatherAdmissionFacts(const cyxwiz::protocol::JobConfig& config, std::uint64_t in_use) const;

    // Reservation-based job management
    void ResetJobSession(JobSession* session);
    void ReportJobComplete(const JobSession& session, const std::string& job_id, bool success);
    void ReportReservationEnd(const std::string& reservation_id, int jobs_completed);
    std::string SaveDatasetToFile(const std::string& job_id,
                                  const std::string& dataset_data);

    // Checkpoint helpers
    std::string SaveCheckpoint(const std::string& job_id, int epoch, int batch);
    bool LoadCheckpoint(const std::string& job_id, const std::string& checkpoint_path);
    std::string SavePartialModel(const std::string& job_id);

    // Server management
    std::unique_ptr<grpc::Server> server_;
    std::atomic<bool> is_running_{false};
    int bound_port_ = 0;

    // Dependencies
    std::shared_ptr<cyxwiz::servernode::JobExecutor> job_executor_;
    std::string central_server_address_;

    // Connection and job tracking
    std::mutex connections_mutex_;
    std::unordered_map<std::string, ConnectionInfo> connections_;  // context_id -> info

    mutable std::mutex jobs_mutex_;
    std::unordered_map<std::string, std::shared_ptr<JobSession>> active_jobs_;  // job_id -> session
    // Each reservation's latest session, also when it left the list above and
    // only waits for the reservation's end. Guarded by jobs_mutex_.
    std::unordered_map<std::string, std::weak_ptr<JobSession>> reservations_;
    std::atomic<bool> node_stops_{false};

    // Completed job weights (for download after job cleanup)
    std::mutex completed_models_mutex_;
    std::unordered_map<std::string, std::string> completed_model_paths_;  // job_id -> weights_path

    // Node information
    std::string node_id_;  // local id from Initialize; see CurrentNodeId
    // The Central Server's id once the node registered, else node_id_. P2P
    // tokens name the Central Server's id (TOFIX118 gap 3).
    std::string CurrentNodeId() const;
    static int64_t UnixNow();
    cyxwiz::protocol::NodeCapabilities capabilities_;

    // P2P JWT validator
    std::unique_ptr<P2PJwtValidator> jwt_validator_;

    // Central Server communication client
    std::shared_ptr<cyxwiz::servernode::NodeClient> node_client_;
};

} // namespace server_node
} // namespace cyxwiz