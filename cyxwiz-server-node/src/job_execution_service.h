#pragma once

#include <grpcpp/grpcpp.h>
#include <chrono>
#include <filesystem>
#include <memory>
#include <functional>
#include <string>
#include <unordered_map>
#include <condition_variable>
#include <mutex>
#include <atomic>

#include "execution.grpc.pb.h"
#include "reservation.pb.h"
#include "auth/p2p_jwt_validator.h"
#include "core/job_admission.h"
#include "core/lent_memory.h"
#include "stop_reason.h"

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

// Whether a job that nobody stopped failed by its own doing or the node's.
// `ran`: it got as far as training.
cyxwiz::protocol::JobEnd WhoseFailure(cyxwiz::TrainingFailureKind failure, bool ran);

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
                   const std::string& node_id);

    // What tickets are checked with: the central server's public keys (P2PJwtValidator). Without
    // any, no Engine gets in.
    void SetTicketKeys(std::vector<std::string> keys) { tickets_.SetKeys(std::move(keys)); }

    // The CyxCloud that jobs' data comes from: the one of this node's own server. What a job names
    // as its address is not asked, or its sender could make this computer call any other.
    void SetCloudGateway(std::string address) { cloud_gateway_ = std::move(address); }

    // Set the NodeClient for Central Server communication
    // Call before StartServer: job outcomes and the reservation end reach
    // the Central Server through it (TOFIX118 gap 1).
    void SetNodeClient(std::shared_ptr<cyxwiz::servernode::NodeClient> client) {
        node_client_ = std::move(client);
    }

    // Start the P2P server on the specified port (":0" picks a free one;
    // BoundPort() then says which). `before_jobs` runs once the port is this
    // node's own; no job is taken before it is done.
    bool StartServer(const std::string& listen_address = "0.0.0.0:50052",
                     const std::function<void()>& before_jobs = {});

    // The port the running server listens on; 0 when it is not running.
    int BoundPort() const { return bound_port_; }

    // Stop the P2P server: running jobs stop with a checkpoint, their Engines
    // are told, and no reservation is reported as over.
    void StopServer();

    // When the last running reservation ends (Unix time); 0: none runs. With
    // `wait` also one that gets in this moment. Without, it never waits: while
    // the jobs are busy it is the answer of the last time.
    std::int64_t ReservedUntil(bool wait) const;

    // Calls `look` with what the jobs take of their device, and when the last running
    // reservation ends. With `wait` no job comes or goes until it returns; without,
    // it never waits, and both can be those of the last time.
    void HoldJobs(bool wait, const std::function<void(const cyxwiz::servernode::core::JobsNow&)>& look) const;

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

    /**
     * The node's owner stops a job, wherever it came from. It keeps a
     * checkpoint; its Engine hears who stopped it. False: no such job.
     */
    bool StopForOwner(const std::string& job_id);

    // Lets go of what nobody can come back for: a job whose Engine sent it and did
    // not start it, and the models whose Engine's ticket has run out. The daemon
    // calls it every minute.
    void CleanUp(int64_t now = UnixNow());

    // For tests: the clock of a computer that slept is ahead of the time its
    // programs ran.
    void SetClockAhead(std::chrono::seconds ahead) { clock_ahead_ = ahead.count(); }
    // For tests: a reservation whose Engine has gone ends this soon, not at its time.
    void SetLongestAbsence(std::chrono::seconds longest) { longest_absence_ = longest; }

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
        int64_t reserved_at = 0;          // when it was made; Unix time
    };

    // Reservation limits (minimal - user paid for time, can use it freely)
    static constexpr int MIN_EPOCHS_PER_JOB = 1;             // Minimum epochs per job
    // NO max jobs limit - user paid for time, can submit unlimited jobs

    // Job tracking
    struct JobSession {
        std::string job_id;
        std::string reservation_id;
        std::string engine_address;
        cyxwiz::protocol::JobConfig job_config;  // of the present job; guarded by jobs_mutex_
        std::atomic<bool> is_running{false};
        std::atomic<bool> should_stop{false};
        std::atomic<bool> stopped_by_owner{false};  // with should_stop
        std::atomic<bool> stream_started{false};  // True when StreamTrainingMetrics is called
        std::filesystem::path final_weights_path;  // guarded by jobs_mutex_

        int64_t created_at = UnixNow();
        // The present job's; its time counts from here
        std::chrono::steady_clock::time_point job_accepted_at{std::chrono::steady_clock::now()};
        // The last job's time split and environment, reported to the central
        // server with its completion (TOFIX118 P3).
        cyxwiz::protocol::JobTiming last_job_timing;
        cyxwiz::protocol::EnvironmentFingerprint last_job_environment;

        // Dataset download of a remote:// job (runs before training)
        std::shared_ptr<RemoteDatasetFetcher> dataset_fetcher;
        std::shared_ptr<CloudDatasetFetcher> cloud_fetcher;  // CyxCloud sources (TOFIX164)
        std::mutex dataset_fetcher_mutex;

        // Reservation-based tracking (multiple jobs per reservation)
        std::atomic<int> jobs_completed_in_reservation{0};
        std::atomic<bool> waiting_for_new_job{false};
        // When the reservation ends (Unix time), from the Central Server's
        // token; an extension token moves it (TOFIX118 gaps 2, 5).
        std::atomic<int64_t> reservation_expires{0};
        // The reservation ran out while this session was open (gap 6).
        std::atomic<bool> reservation_expired{false};

        // HOTEL ROOM MODEL: Track engine connection status
        std::atomic<bool> engine_connected{true};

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
    // `reserved_at`: only needed until the reservation has had a job here.
    Refusal RefusalNow(const cyxwiz::protocol::JobConfig& config, const std::string& reservation_id,
                       Moment moment, std::int64_t reserved_at = 0) const;
    // Counts this much memory for the job when it was sent with less. Returns why it may not
    // train here then; empty: it may.
    std::string CountMemory(JobSession& session, const std::string& job_id, std::uint64_t bytes);
    // Why this session's job stops; no text: it does not.
    cyxwiz::servernode::StopReason WhyStopped(const JobSession& session) const;
    // Whose doing the end of a job is; the server counts only the node's own.
    cyxwiz::protocol::JobEnd HowItEnded(const JobSession& session, bool success, bool ran,
                                        cyxwiz::TrainingFailureKind failure) const;
    // The reservation a call belongs to, by the ticket the Engine sends with it
    // or the connection it signed in on; "" when it has neither.
    std::string CallersReservation(const grpc::ServerContext& context);
    // `only`: nothing is done when the job has another session by now.
    // `never_streamed`: nor when its Engine came for it in this moment.
    void CleanupJob(const std::string& job_id, const JobSession* only, bool never_streamed = false);
    // Its jobs, or only those whose stream never started: another one may still train.
    void CleanupJobsFromEngine(const std::string& engine_address, bool only_never_streamed);
    void CleanupStaleJobs(int64_t now);  // Cleanup jobs that were created but never started
    void DeleteModelsPastUse(int64_t now);
    // Waits until the runs that `session` replaced have ended: they use the job's
    // folders. False: one still runs after a minute.
    bool WaitForEarlierRuns(JobSession& session, const std::string& job_id);
    // The jobs that hold memory, of other reservations than `but`, and how many
    // reservations and assigned jobs there are. Call with jobs_mutex_ held.
    struct JobsHere {
        std::size_t busy = 0;
        std::uint64_t bytes = 0;
        int with_memory = 0;  // jobs
    };
    JobsHere Jobs(Moment moment, const std::string& but, const std::string& but_job) const;
    // What admission judges a job against (TOFIX118 P4b).
    cyxwiz::AdmissionFacts GatherAdmissionFacts(const cyxwiz::protocol::JobConfig& config, std::uint64_t in_use) const;

    // Reservation-based job management
    void ResetJobSession(JobSession* session);
    void ReportJobComplete(const JobSession& session, const std::string& job_id, cyxwiz::protocol::JobEnd end, int epochs,
                           const std::map<std::string, double>& metrics);
    void ReportReservationEnd(const JobSession& session);
    // The session's present job. Call without jobs_mutex_.
    std::string JobOf(const JobSession& session) const;

    // The file with the weights of the job's model. No path: it could not be
    // written whole, and `problem` says why.
    std::filesystem::path SaveModel(const std::string& job_id, std::string& problem);
    // Offers a job's saved model to the reservation that trained it.
    void KeepModel(JobSession& session, const std::string& job_id, const std::filesystem::path& path);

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
    mutable std::atomic<std::int64_t> reserved_until_{0};
    mutable std::atomic<std::uint64_t> jobs_bytes_{0};  // these too: of the last look
    mutable std::atomic<int> jobs_count_{0};
    std::unordered_map<std::string, std::shared_ptr<JobSession>> active_jobs_;  // job_id -> session
    // Each reservation's latest session, also when it left the list above and
    // only waits for the reservation's end. Guarded by jobs_mutex_.
    std::unordered_map<std::string, std::weak_ptr<JobSession>> reservations_;
    std::atomic<bool> node_stops_{false};

    // Completed job weights (for download after job cleanup)
    std::mutex completed_models_mutex_;
    struct FinishedModel {
        std::filesystem::path path;
        std::string reservation_id;  // the only one that may fetch it
        int64_t until = 0;           // Unix time its ticket runs out
    };
    std::unordered_map<std::string, FinishedModel> completed_models_;  // by job_id

    // Node information
    std::string node_id_;  // local id from Initialize; see CurrentNodeId
    // The Central Server's id once the node registered, else node_id_. P2P
    // tokens name the Central Server's id (TOFIX118 gap 3).
    std::string CurrentNodeId() const;
    static int64_t UnixNow();
    int64_t Now() const { return UnixNow() + clock_ahead_; }
    std::atomic<int64_t> clock_ahead_{0};
    std::chrono::seconds longest_absence_{std::chrono::hours(24 * 365)};
    cyxwiz::protocol::NodeCapabilities capabilities_;

    // P2P JWT validator
    P2PJwtValidator tickets_;
    std::string cloud_gateway_;

    // Central Server communication client
    std::shared_ptr<cyxwiz::servernode::NodeClient> node_client_;
};

} // namespace server_node
} // namespace cyxwiz