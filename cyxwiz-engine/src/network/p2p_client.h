#pragma once

#include <string>
#include <memory>
#include <functional>
#include <map>
#include <thread>
#include <atomic>
#include <mutex>
#include <grpcpp/grpcpp.h>
#include "execution.grpc.pb.h"
#include "job.pb.h"
#include "dataset_file_server.h"

namespace network {
class DataStreamClient;
class WeightDownload;
}

namespace network {

// Forward declarations
struct NodeCapabilities {
    uint64_t max_memory;
    uint32_t max_batch_size;
    std::vector<cyxwiz::protocol::DeviceType> supported_devices;
    bool supports_checkpointing;
    bool supports_distributed;
};

struct TrainingProgress {
    uint32_t current_epoch = 0;
    uint32_t total_epochs = 0;
    uint32_t current_batch = 0;
    uint32_t total_batches = 0;
    double progress_percentage = 0.0;
    std::map<std::string, double> metrics;  // loss, accuracy, etc.
    double gpu_usage = 0.0;
    double memory_usage = 0.0;
    // From the node (TOFIX118 P4c); -1 / 0 when the node did not report them.
    int64_t eta_seconds = -1;
    int64_t elapsed_seconds = -1;
    double samples_per_second = 0.0;
    int64_t gpu_memory_used = 0;
    int64_t gpu_memory_total = 0;
};

struct CheckpointInfo {
    uint32_t epoch = 0;
    std::string checkpoint_hash;
    std::string storage_uri;
    uint64_t size_bytes = 0;
    // Resume point inside the epoch (metrics_at_checkpoint["next_batch"]); -1
    // for an epoch-end checkpoint. The node keeps the files (P4e-3).
    int64_t next_batch = -1;
    std::map<std::string, double> metrics;
};

struct TrainingComplete {
    bool success = false;
    std::map<std::string, float> final_metrics;
    uint64_t total_training_time = 0;
    std::string result_hash;
    std::string model_uri;
    int64_t total_epochs_completed = 0;
    int64_t final_weights_size = 0;
    // Node timing (TOFIX118 P3); 0 when not reported.
    double train_seconds = 0.0;
    double wall_seconds = 0.0;
    double samples_per_second = 0.0;
};

// A training failure as the node categorised it (TOFIX118 P4a).
struct TrainingFailureReport {
    std::string code;     // TrainingFailureWireCode: OUT_OF_MEMORY, DATA_ERROR, ...
    std::string message;  // the node's own words
    int epoch = 0;
    bool recoverable = true;
};

// Callback types for P2P events
using ProgressCallback = std::function<void(const TrainingProgress&)>;
using CheckpointCallback = std::function<void(const CheckpointInfo&)>;
using CompletionCallback = std::function<void(const TrainingComplete&)>;
using ErrorCallback = std::function<void(const std::string& error_message, bool is_fatal)>;
using LogCallback = std::function<void(const std::string& source, const std::string& message)>;
using FailureCallback = std::function<void(const TrainingFailureReport&)>;

/**
 * P2PClient - Direct communication with Server Node for job execution
 *
 * This client handles the P2P workflow:
 * 1. Connect to assigned node (with JWT token from Central Server)
 * 2. Send job configuration and dataset
 * 3. Stream real-time training metrics (bidirectional)
 * 4. Download trained model weights
 *
 * Usage:
 *   P2PClient client;
 *   client.SetProgressCallback([](const TrainingProgress& prog) { ... });
 *   client.ConnectToNode("localhost:50052", "job_123", "jwt_token");
 *   client.SendJob(job_config, dataset);
 *   client.StartTrainingStream("job_123");
 *   // ... wait for completion
 *   client.DownloadWeights("job_123", "./model.pt");
 */
class P2PClient {
public:
    P2PClient();
    ~P2PClient();

    // Connection management
    bool ConnectToNode(const std::string& node_address,
                      const std::string& job_id,
                      const std::string& auth_token,
                      const std::string& engine_version = "CyxWiz-Engine/1.0.0");

    void Disconnect();
    bool NotifyDisconnect(const std::string& reason = "");  // Notify server before disconnect
    bool IsConnected() const { return connected_; }

    // Get node information
    const std::string& GetNodeId() const { return node_id_; }
    const std::string& GetNodeAddress() const { return node_address_; }
    const NodeCapabilities& GetNodeCapabilities() const { return capabilities_; }

    // Job submission
    bool SendJob(const cyxwiz::protocol::JobConfig& config,
                const std::string& initial_dataset = "");

    bool SendJobWithDatasetURI(const cyxwiz::protocol::JobConfig& config,
                              const std::string& dataset_uri);

    // The owner starts and joins streams. A callback can request stop, then
    // the owner must stop, restart or disconnect before releasing the client.
    bool StartTrainingStream(const std::string& job_id);
    void StopTrainingStream();
    bool IsStreaming() const { return streaming_; }

    // Interactive training control (sent via bidirectional stream)
    bool PauseTraining();
    bool ResumeTraining();
    bool StopTraining();
    bool RequestCheckpoint();

    // Reservation-based job management
    bool SendNewJobConfig(const cyxwiz::protocol::JobConfig& config);
    // Hand the node ExtendReservation's token: it takes the reservation's new
    // end from it (TOFIX118 gap 5).
    bool SendReservationExtension(const std::string& p2p_auth_token);
    bool IsWaitingForNewJob() const { return waiting_for_new_job_; }
    void SetWaitingForNewJob(bool waiting) { waiting_for_new_job_ = waiting; }

    // Weights download
    std::shared_ptr<WeightDownload> PrepareWeightDownload();
    bool DownloadWeights(const std::string& job_id,
                        const std::string& output_path,
                        size_t chunk_size = 1024 * 1024);  // Default 1MB chunks

    // Only offset zero is supported until the node can resume at the correct byte.
    bool DownloadWeightsWithOffset(const std::string& job_id,
                                   const std::string& output_path,
                                   size_t offset,
                                   size_t chunk_size = 1024 * 1024);

    // Event callbacks
    void SetProgressCallback(ProgressCallback callback) { progress_callback_ = callback; }
    void SetCheckpointCallback(CheckpointCallback callback) { checkpoint_callback_ = callback; }
    void SetCompletionCallback(CompletionCallback callback) { completion_callback_ = callback; }
    void SetErrorCallback(ErrorCallback callback) { error_callback_ = callback; }
    // The node's failure category, separate from the error text so a screen
    // can show "Out of memory" and what to do next (TOFIX118 P4 GUI).
    void SetFailureCallback(FailureCallback callback) { failure_callback_ = std::move(callback); }
    // The node's own words when it refused the last job ("Out of memory: ..."),
    // empty when the last send was accepted or never reached the node.
    const std::string& GetLastRejectionReason() const { return last_rejection_reason_; }
    void SetLogCallback(LogCallback callback) { log_callback_ = callback; }

    // Error handling
    std::string GetLastError() const { return last_error_; }

    // Authentication
    void SetAuthToken(const std::string& token) { auth_token_ = token; }
    void ClearAuthToken() { auth_token_.clear(); }
    bool HasAuthToken() const { return !auth_token_.empty(); }

    // Remote jobs ship whole dataset files (TOFIX118 P2): registers the job's
    // graph datasets, served when the node asks; false with the reason when
    // the node could not train the graph or a dataset is not loaded. Exports
    // go inside the open project (the system drive may be full), else temp.
    // Data Inputs that live in CyxCloud are not shipped: the job gets the
    // gateway address and an access token per dataset instead (TOFIX164),
    // minted through `cloud` (the Engine's DataStreamClient, may be null).
    // `cloud_token_ids`, when given, receives the ids of the tokens minted.
    bool RegisterJobDatasets(const std::string& job_id, const std::string& graph_json, DataStreamClient* cloud,
                             const std::string& cloud_gateway_address, int64_t cloud_token_ttl_seconds,
                             cyxwiz::protocol::JobConfig& config, std::string& error,
                             std::vector<std::string>* cloud_token_ids = nullptr);
    void UnregisterJobDatasets(const std::string& job_id);

private:
    friend struct NetworkWorkerTestAccess;
    // Add authorization header to gRPC context
    void AddAuthMetadata(grpc::ClientContext& context);
    // Internal streaming thread function
    void StreamingThreadFunc(const std::string& job_id);

    // Send control command during streaming
    bool SendTrainingCommand(const cyxwiz::protocol::TrainingCommand& command);

    // Handle dataset file requests from Server Node
    void HandleDatasetFileRequest(const cyxwiz::protocol::DatasetFileRequest& request);

    // Connection state
    bool connected_;
    std::atomic<bool> streaming_;
    std::atomic<bool> waiting_for_new_job_{false};  // Job complete, waiting for new config
    std::string node_address_;
    std::string node_id_;
    std::string current_job_id_;
    NodeCapabilities capabilities_;
    std::string last_error_;
    std::string auth_token_;  // JWT token for authentication

    // gRPC communication
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<cyxwiz::protocol::JobExecutionService::Stub> stub_;

    // Bidirectional streaming
    std::unique_ptr<grpc::ClientContext> stream_context_;
    std::unique_ptr<grpc::ClientReaderWriter<cyxwiz::protocol::TrainingCommand,
                                             cyxwiz::protocol::TrainingUpdate>> stream_;
    std::thread streaming_thread_;
    mutable std::mutex stream_mutex_;  // Protects stream_ access for thread safety

    // Event callbacks
    ProgressCallback progress_callback_;
    CheckpointCallback checkpoint_callback_;
    CompletionCallback completion_callback_;
    ErrorCallback error_callback_;
    FailureCallback failure_callback_;
    std::string last_rejection_reason_;
    LogCallback log_callback_;

    // Whole dataset files for remote jobs
    DatasetFileServer dataset_files_;
};

} // namespace network
