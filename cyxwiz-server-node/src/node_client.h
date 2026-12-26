#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <grpcpp/grpcpp.h>
#include "node.pb.h"
#include "node.grpc.pb.h"
#include "common.pb.h"
#include "reservation.pb.h"
#include "reservation.grpc.pb.h"
#include "core/node_status.h"

namespace cyxwiz {
namespace servernode {

// Device allocation information from GUI
// Used to specify which devices the user wants to share and their resource limits
struct DeviceAllocation {
    int device_type;           // 0=CPU, 1=CUDA, 2=OpenCL, 3=Metal (core/lent_devices.h)
    int device_id;             // Device index (0, 1, 2, etc.)
    std::string device_name;   // Human-readable name (e.g., "NVIDIA RTX 3080")
    bool is_enabled;           // Whether user enabled this device for sharing
    uint64_t vram_total_mb;    // Total VRAM in MB (GPU only)
    uint64_t vram_allocated_mb; // VRAM allocated for sharing in MB
    int cores_allocated;       // CPU cores allocated (CPU only)
    uint64_t memory_total;     // Total memory in bytes
    int compute_units;         // Compute units (GPU cores)
};

// Hardware information collector
class HardwareDetector {
public:
    static protocol::NodeInfo DetectHardwareInfo(const std::string& node_id);
    // Verified routes, their training benchmarks, environment fingerprint and
    // compute_score (TOFIX118 P3).
    static void FillMeasuredCapability(protocol::NodeInfo* node_info);
    static int64_t GetAvailableRAM();  // Public - needed for heartbeat updates

private:
    static int GetCPUCores();
    static int64_t GetTotalRAM();
    static void DetectDevices(protocol::NodeInfo* node_info);
    static std::string GetLocalIPAddress();
};

// gRPC client for communicating with Central Server
class NodeClient {
public:
    NodeClient(const std::string& central_server_address, const std::string& node_id);

    // Where to renew the sign-in token
    void SetAuthApiUrl(const std::string& url) { if (!url.empty()) auth_api_url_ = url; }
    ~NodeClient();

    // Register this node with specific device allocations from GUI
    // Only enabled devices from allocations will be sent to Central Server
    // refusal: the server's own words when it answered and said no; else unchanged
    bool RegisterWithAllocations(const std::vector<DeviceAllocation>& allocations, std::string* refusal = nullptr);

    // Start heartbeat loop (background thread)
    bool StartHeartbeat(int interval_seconds = 10);

    // Stop heartbeat loop
    void StopHeartbeat();

    // Disconnect from Central Server (stops heartbeat and clears registration)
    void Disconnect();

    // Send single heartbeat
    bool SendHeartbeat();

    // Update active jobs list
    void SetActiveJobs(const std::vector<std::string>& job_ids);

    // Get assigned node ID from server
    // The Central Server's id once registered (it replaces the local id);
    // read from other threads, e.g. the P2P service (TOFIX118 gap 3).
    std::string GetNodeId() const {
        std::lock_guard<std::mutex> lock(node_id_mutex_);
        return node_id_;
    }

    const std::string& ServerAddress() const { return central_server_address_; }

    // Check if successfully registered
    bool IsRegistered() const { return is_registered_; }

    // What the central server last said, or that it did not answer. A node
    // that registered once is not connected while the server is away.
    core::ServerLink Link() const {
        std::lock_guard<std::mutex> lock(link_mutex_);
        return link_;
    }

    // Set authentication token (JWT from user login)
    // The owner's sign-in token. Set from the GUI (Apply / Retry); the
    // heartbeat loop refreshes it through the web API before it expires,
    // because the central server refuses expired tokens (TOFIX136 E2d).
    void SetAuthToken(const std::string& token);
    // The owner signed in again while the node runs. A registered node goes on
    // under the new sign-in from its next heartbeat. When the sign-in belongs to
    // another account, a working node stays with its own; one that waits for a
    // sign-in leaves its old account and is free to register anew.
    // False: the node kept the account it has.
    bool SignIn(const std::string& token);
    // The sign-in was refused or ran out: the node is offline until the owner
    // signs in again.
    bool NeedsSignIn() const {
        std::lock_guard<std::mutex> lock(token_mutex_);
        return needs_sign_in_;
    }
    void ClearAuthToken() {
        std::lock_guard<std::mutex> lock(token_mutex_);
        auth_token_.clear();
    }
    bool HasAuthToken() const { return !CurrentToken().empty(); }
    std::string CurrentToken() const {
        std::lock_guard<std::mutex> lock(token_mutex_);
        return auth_token_;
    }
    // Refresh when less than the refresh margin remains; true when the token
    // is still usable afterwards.
    bool RefreshAuthTokenIfDue();

    // Callback for when Central Server connection is lost
    using ConnectionLostCallback = std::function<void()>;
    void SetConnectionLostCallback(ConnectionLostCallback callback) { connection_lost_callback_ = callback; }

    // ========================================================================
    // Job Status Reporting (Server Node → Central Server)
    // ========================================================================

    // Update job progress during training
    bool UpdateJobStatus(
        const std::string& job_id,
        protocol::StatusCode status,
        double progress,                              // 0.0 to 1.0
        const std::map<std::string, double>& metrics, // loss, accuracy, etc.
        int32_t current_epoch,
        const std::string& log_message = ""
    );

    // Report final job result (completion or failure)
    bool ReportJobResult(
        const std::string& job_id,
        protocol::StatusCode final_status,            // STATUS_SUCCESS or STATUS_FAILED
        const std::map<std::string, double>& final_metrics,
        const std::string& model_weights_uri = "",
        const std::string& model_weights_hash = "",
        int64_t model_size = 0,
        int64_t total_compute_time_ms = 0,
        const std::string& error_message = "",
        const protocol::JobTiming* timing = nullptr,                 // TOFIX118 P3
        const protocol::EnvironmentFingerprint* environment = nullptr
    );

    // ========================================================================
    // Reservation-Based Payment System (Server Node → Central Server)
    // ========================================================================

    // Report job completion WITHIN reservation (reputation only, no payment)
    // Called when a training job finishes but reservation timer is still running
    bool ReportJobCompleteFromNode(
        const std::string& reservation_id,
        const std::string& job_id,
        bool success,
        const std::string& model_hash = "",
        const std::map<std::string, double>& final_metrics = {},
        int64_t training_time_seconds = 0,
        int32_t epochs_completed = 0,
        const protocol::JobTiming* timing = nullptr,                 // TOFIX118 P3
        const protocol::EnvironmentFingerprint* environment = nullptr
    );

    // Report reservation timer expired (triggers payment release)
    // Called when the countdown timer reaches 0
    bool ReportReservationEndFromNode(
        const std::string& reservation_id,
        int32_t jobs_completed,
        int64_t total_compute_time = 0,
        bool node_available = true
    );

private:
    void HeartbeatLoop();
    void AddAuthMetadata(grpc::ClientContext& context);
    void SignInRefused(const std::string& token, const std::string& reason);
    // A refused sign-in stays the node's state until there is a new one: a
    // server that goes away meanwhile does not hide it.
    void SetLink(core::ServerLink::State state, const std::string& reason = {});
    void StoreLink(core::ServerLink::State state, const std::string& reason = {});  // with token_mutex_ held

    std::string central_server_address_;
    // Where the sign-in is renewed (the daemon's yaml or --server). It was
    // read from a BackendManager config the daemon never loads, so renewal
    // always went to the built-in 127.0.0.1:3002 (TOFIX168).
    std::string auth_api_url_ = "http://127.0.0.1:3002/api";
    std::string node_id_;
    mutable std::mutex node_id_mutex_;  // guards node_id_ writes vs GetNodeId
    std::string session_token_;
    std::string auth_token_;  // JWT token for authentication (token_mutex_)
    bool needs_sign_in_ = false;  // auth_token_ was refused or ran out (token_mutex_)
    mutable std::mutex token_mutex_;
    std::atomic<bool> is_registered_;

    std::unique_ptr<protocol::NodeService::Stub> stub_;
    std::unique_ptr<protocol::JobStatusService::Stub> job_status_stub_;
    std::unique_ptr<protocol::JobReservationService::Stub> reservation_stub_;
    std::shared_ptr<grpc::Channel> channel_;

    // Heartbeat thread
    std::thread heartbeat_thread_;
    std::mutex heartbeat_mutex_;  // starting and stopping heartbeat_thread_
    std::atomic<bool> should_stop_heartbeat_{false};
    // The next heartbeat goes out now: the owner signed in, or the node ends
    std::condition_variable heartbeat_due_;
    std::mutex heartbeat_due_mutex_;
    bool heartbeat_due_now_ = false;  // heartbeat_due_mutex_
    void BeatNow();

    core::ServerLink link_;  // link_mutex_, taken last
    mutable std::mutex link_mutex_;
    int heartbeat_interval_seconds_;

    // Current status
    std::vector<std::string> active_jobs_;
    std::mutex jobs_mutex_;

    // Callback for connection lost events
    ConnectionLostCallback connection_lost_callback_;
};

} // namespace servernode
} // namespace cyxwiz
