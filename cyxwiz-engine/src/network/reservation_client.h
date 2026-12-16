#pragma once

#include <string>
#include <memory>
#include <functional>
#include <thread>
#include <atomic>
#include <chrono>
#include <vector>
#include <grpcpp/grpcpp.h>
#include "reservation.grpc.pb.h"
#include "job.pb.h"

namespace network {

// Reservation information returned from ReserveNode
struct ReservationInfo {
    std::string reservation_id;
    std::string job_id;
    std::string node_endpoint;     // IP:port for P2P connection
    std::string p2p_auth_token;    // JWT for P2P authentication
    int64_t p2p_token_expires;     // Unix timestamp
    int64_t start_time;            // Unix timestamp
    int64_t end_time;              // Unix timestamp
    double price_per_hour;         // the node's hourly price, as the central server quotes it
};

// Callback types
using ReservationCallback = std::function<void(bool success, const ReservationInfo& info, const std::string& error)>;
// One heartbeat reply. gone: the central server no longer knows the
// reservation (restarted, or ended on its side); the words say why.
struct HeartbeatReport {
    bool gone = false;
    std::string message;
    int64_t time_remaining = 0;
    bool should_extend = false;
};
using HeartbeatCallback = std::function<void(const HeartbeatReport&)>;

/**
 * ReservationClient - Manages node reservations with Central Server
 *
 * This client handles the reservation workflow:
 * 1. ReserveNode - Reserve a node for a duration
 * 2. EngineHeartbeat - Send periodic heartbeats during reservation
 * 3. ConfirmJobComplete - Confirm job completion to release payment
 * 4. (Leaving a node does not end the reservation: the reserved time is the user's)
 *
 * Usage:
 *   ReservationClient client;
 *   client.Connect("localhost:50051");
 *   auto info = client.ReserveNode(node_id, duration_minutes, job_config);
 *   if (info.has_value()) {
 *       // Connect to node via P2P
 *       client.StartHeartbeat(info->reservation_id);
 *       // ... training ...
 *       client.ConfirmJobComplete(info->reservation_id, model_hash, metrics);
 *   }
 */
class ReservationClient {
public:
    ReservationClient();
    ~ReservationClient();

    // Connection management
    bool Connect(const std::string& server_address);
    void ConnectAsync(const std::string& server_address);
    void Disconnect();
    bool IsConnected() const { return connected_; }

    // Authentication
    void SetAuthToken(const std::string& token) { auth_token_ = token; }
    void ClearAuthToken() { auth_token_.clear(); }
    bool HasAuthToken() const { return !auth_token_.empty(); }

    // Reserve a node for training
    // Returns nullopt on failure, reservation info on success
    std::optional<ReservationInfo> ReserveNode(
        const std::string& node_id,
        int32_t duration_minutes,
        const cyxwiz::protocol::JobConfig& job_config);

    // Disconnect cancels and joins outstanding work. The owner must retain
    // the client and callback targets until then.
    void ReserveNodeAsync(
        const std::string& node_id,
        int32_t duration_minutes,
        const cyxwiz::protocol::JobConfig& job_config,
        ReservationCallback callback);

    // Confirm job completion (releases payment to node)
    bool ConfirmJobComplete(
        const std::string& reservation_id,
        const std::string& job_id,
        const std::string& model_hash,
        const std::map<std::string, double>& final_metrics,
        bool success = true);

    // Extend reservation time. p2p_auth_token carries the new end; forward
    // it to the node (P2PClient::SendReservationExtension, TOFIX118 gap 5).
    bool ExtendReservation(
        const std::string& reservation_id,
        int32_t additional_minutes,
        int64_t& new_expires,
        std::string& p2p_auth_token);

    // Get reservation details
    bool GetReservation(
        const std::string& reservation_id,
        cyxwiz::protocol::ReservationInfo& out_info);

    // The signed-in user's active reservations (for reconnecting after an
    // Engine restart); the central server takes the user from the token.
    bool GetActiveReservations(
        std::vector<cyxwiz::protocol::ActiveReservationInfo>& out_reservations);

    // Get new P2P token for reconnecting to an active reservation
    bool GetReconnectionToken(
        const std::string& reservation_id,
        std::string& out_p2p_token,
        int64_t& out_token_expires,
        std::string& out_node_endpoint,
        int64_t& out_time_remaining);

    // Heartbeat management
    void StartHeartbeat(
        const std::string& reservation_id,
        const std::string& job_id = "",
        int interval_seconds = 30);

    void StopHeartbeat();
    bool IsHeartbeatActive() const { return heartbeat_active_; }

    // Update heartbeat with current job state
    void UpdateHeartbeatState(
        const std::string& job_id,
        bool training_active,
        double progress,
        const std::map<std::string, double>& metrics);

    // Set callback for heartbeat responses
    void SetHeartbeatCallback(HeartbeatCallback callback) { heartbeat_callback_ = callback; }

    // Get last error
    std::string GetLastError() const { return last_error_; }

    // Get current reservation
    const ReservationInfo& GetCurrentReservation() const { return current_reservation_; }
    bool HasActiveReservation() const { return !current_reservation_.reservation_id.empty(); }

private:
    friend struct NetworkWorkerTestAccess;
    void BeginConnect(const std::string& server_address, std::shared_ptr<grpc::Channel> channel);
    void StopConnecting();
    std::optional<ReservationInfo> ReserveWithContext(
        grpc::ClientContext& context, const std::string& node_id, int32_t duration_minutes,
        const cyxwiz::protocol::JobConfig& job_config);

    // Add authorization header to gRPC context
    void AddAuthMetadata(grpc::ClientContext& context);

    // Heartbeat thread function
    void HeartbeatThreadFunc();

    // Send a single heartbeat
    bool SendHeartbeat();

    // Connection state
    std::atomic<bool> connected_;
    std::atomic<bool> shutdown_requested_{false};
    std::string server_address_;
    std::string last_error_;
    std::string auth_token_;
    std::atomic<bool> cancel_connect_{false};
    std::thread connect_thread_;
    std::thread async_reserve_thread_;
    std::unique_ptr<grpc::ClientContext> reserve_context_;

    // gRPC
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<cyxwiz::protocol::JobReservationService::Stub> stub_;

    // Current reservation
    ReservationInfo current_reservation_;

    // Heartbeat state
    std::atomic<bool> heartbeat_active_;
    std::thread heartbeat_thread_;
    std::string heartbeat_reservation_id_;
    std::string heartbeat_job_id_;
    std::atomic<bool> heartbeat_training_active_;
    std::atomic<double> heartbeat_progress_;
    std::map<std::string, double> heartbeat_metrics_;
    std::mutex heartbeat_mutex_;
    std::unique_ptr<grpc::ClientContext> heartbeat_context_;
    int heartbeat_interval_seconds_;
    HeartbeatCallback heartbeat_callback_;
};

} // namespace network
