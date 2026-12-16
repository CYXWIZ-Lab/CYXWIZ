#include "reservation_client.h"
#include "../auth/auth_client.h"
#include "common/server_address.h"
#include <spdlog/spdlog.h>
#include <utility>

namespace network {
namespace {
thread_local ReservationClient* reserve_worker = nullptr;
thread_local ReservationClient* heartbeat_worker = nullptr;
}  // namespace

ReservationClient::ReservationClient()
    : connected_(false)
    , heartbeat_active_(false)
    , heartbeat_training_active_(false)
    , heartbeat_progress_(0.0)
    , heartbeat_interval_seconds_(30)
{
}

ReservationClient::~ReservationClient() {
    Disconnect();
}

bool ReservationClient::Connect(const std::string& server_address) {
    if (reserve_worker == this || heartbeat_worker == this) return false;
    Disconnect();

    try {
        channel_ = cyxwiz::protocol::CreateServerChannel(server_address);
        stub_ = cyxwiz::protocol::JobReservationService::NewStub(channel_);

        // Test connection with a short deadline
        auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(5);
        if (!channel_->WaitForConnected(deadline)) {
            last_error_ = "Connection timeout";
            return false;
        }

        connected_ = true;
        server_address_ = server_address;
        spdlog::info("ReservationClient connected to {}", server_address);
        return true;
    } catch (const std::exception& e) {
        last_error_ = e.what();
        spdlog::error("ReservationClient connection failed: {}", e.what());
        return false;
    }
}

void ReservationClient::ConnectAsync(const std::string& server_address) {
    if (reserve_worker == this || heartbeat_worker == this) return;
    BeginConnect(server_address, cyxwiz::protocol::CreateServerChannel(server_address));
}

void ReservationClient::BeginConnect(const std::string& server_address,
                                     std::shared_ptr<grpc::Channel> channel) {
    Disconnect();
    channel_ = std::move(channel);
    stub_ = cyxwiz::protocol::JobReservationService::NewStub(channel_);
    server_address_ = server_address;
    cancel_connect_ = false;
    connect_thread_ = std::thread([this]() {
        using namespace std::chrono;
        try {
            // gRPC channel waits have no ClientContext to cancel. Bound each
            // wait so closing or retrying does not block for the full timeout.
            const auto deadline = steady_clock::now() + seconds(5);
            while (!cancel_connect_ && steady_clock::now() < deadline) {
                if (!channel_->WaitForConnected(system_clock::now() + milliseconds(50))) continue;
                if (!cancel_connect_) {
                    connected_ = true;
                    spdlog::info("ReservationClient connected to {}", server_address_);
                }
                return;
            }
            if (!cancel_connect_) {
                spdlog::warn("ReservationClient: Connection to {} timed out - reservation feature disabled",
                             server_address_);
            }
        } catch (const std::exception& e) {
            spdlog::warn("ReservationClient: Async connect failed: {}", e.what());
        }
    });
}

void ReservationClient::StopConnecting() {
    cancel_connect_ = true;
    if (connect_thread_.joinable()) connect_thread_.join();
}

void ReservationClient::Disconnect() {
    shutdown_requested_ = true;
    if (reserve_worker == this || heartbeat_worker == this) {
        heartbeat_active_ = false;
        return;  // The owner reaps workers after callbacks return.
    }
    StopConnecting();

    // A successful reservation callback may start the heartbeat. Finish the
    // callback before stopping that worker and releasing their shared stub.
    if (reserve_context_) reserve_context_->TryCancel();
    if (async_reserve_thread_.joinable()) async_reserve_thread_.join();
    reserve_context_.reset();
    StopHeartbeat();
    connected_ = false;
    stub_.reset();
    channel_.reset();
    current_reservation_ = ReservationInfo{};
    shutdown_requested_ = false;
}

void ReservationClient::AddAuthMetadata(grpc::ClientContext& context) {
    // Get fresh token from AuthClient (in case user logged in after startup)
    auto& auth = cyxwiz::auth::AuthClient::Instance();
    std::string token = auth.IsAuthenticated() ? auth.GetJwtToken() : auth_token_;

    if (!token.empty()) {
        context.AddMetadata("authorization", "Bearer " + token);
        spdlog::debug("Added auth token to ReservationClient request");
    } else {
        spdlog::warn("No auth token available for ReservationClient request");
    }
}

std::optional<ReservationInfo> ReservationClient::ReserveNode(
    const std::string& node_id,
    int32_t duration_minutes,
    const cyxwiz::protocol::JobConfig& job_config) {
    grpc::ClientContext context;
    return ReserveWithContext(context, node_id, duration_minutes, job_config);
}

std::optional<ReservationInfo> ReservationClient::ReserveWithContext(
    grpc::ClientContext& context, const std::string& node_id, int32_t duration_minutes,
    const cyxwiz::protocol::JobConfig& job_config) {
    if (!connected_ || !stub_) {
        last_error_ = "Not connected";
        return std::nullopt;
    }

    spdlog::info("Reserving node {} for {} minutes...", node_id, duration_minutes);

    AddAuthMetadata(context);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(30));

    cyxwiz::protocol::ReserveNodeRequest request;
    request.set_node_id(node_id);
    request.set_duration_minutes(duration_minutes);
    *request.mutable_job_config() = job_config;

    cyxwiz::protocol::ReserveNodeResponse response;
    grpc::Status status = stub_->ReserveNode(&context, request, &response);

    if (!status.ok()) {
        last_error_ = "gRPC error: " + status.error_message();
        spdlog::error("ReserveNode failed: {}", last_error_);
        return std::nullopt;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        last_error_ = response.error().message();
        spdlog::error("ReserveNode rejected: {}", last_error_);
        return std::nullopt;
    }

    // Build reservation info
    ReservationInfo info;
    info.reservation_id = response.reservation_id();
    info.job_id = response.job_id();
    info.node_endpoint = response.node_endpoint();
    info.p2p_auth_token = response.p2p_auth_token();
    info.p2p_token_expires = response.p2p_token_expires();
    info.start_time = response.reservation_start();
    info.end_time = response.reservation_expires();
    info.price_per_hour = response.price_per_hour();

    current_reservation_ = info;

    spdlog::info("Node reserved successfully!");
    spdlog::info("  Reservation ID: {}", info.reservation_id);
    spdlog::info("  Node endpoint: {}", info.node_endpoint);
    spdlog::info("  Duration: {} minutes", duration_minutes);

    return info;
}

void ReservationClient::ReserveNodeAsync(
    const std::string& node_id,
    int32_t duration_minutes,
    const cyxwiz::protocol::JobConfig& job_config,
    ReservationCallback callback) {

    if (shutdown_requested_ || reserve_worker == this || heartbeat_worker == this) return;
    if (async_reserve_thread_.joinable()) async_reserve_thread_.join();

    reserve_context_ = std::make_unique<grpc::ClientContext>();
    async_reserve_thread_ = std::thread([this, node_id, duration_minutes, job_config, callback]() {
        reserve_worker = this;
        if (shutdown_requested_) return;
        auto result = ReserveWithContext(*reserve_context_, node_id, duration_minutes, job_config);
        if (shutdown_requested_) return;

        if (result.has_value()) {
            callback(true, result.value(), "");
        } else {
            callback(false, ReservationInfo{}, last_error_);
        }
    });
}

bool ReservationClient::ConfirmJobComplete(
    const std::string& reservation_id,
    const std::string& job_id,
    const std::string& model_hash,
    const std::map<std::string, double>& final_metrics,
    bool success) {

    if (!connected_ || !stub_) {
        last_error_ = "Not connected";
        return false;
    }

    spdlog::info("Confirming job completion for reservation {}...", reservation_id);

    grpc::ClientContext context;
    AddAuthMetadata(context);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(30));

    cyxwiz::protocol::ConfirmJobCompleteRequest request;
    request.set_reservation_id(reservation_id);
    request.set_job_id(job_id);
    request.set_model_hash(model_hash);
    request.set_success(success);
    for (const auto& [key, value] : final_metrics) {
        (*request.mutable_final_metrics())[key] = value;
    }

    cyxwiz::protocol::ConfirmJobCompleteResponse response;
    grpc::Status status = stub_->ConfirmJobComplete(&context, request, &response);

    if (!status.ok()) {
        last_error_ = "gRPC error: " + status.error_message();
        spdlog::error("ConfirmJobComplete failed: {}", last_error_);
        return false;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        last_error_ = response.error().message();
        spdlog::error("ConfirmJobComplete rejected: {}", last_error_);
        return false;
    }

    spdlog::info("Job completion confirmed! Payment released: {}", response.payment_released());

    // Clear current reservation
    current_reservation_ = ReservationInfo{};
    StopHeartbeat();

    return true;
}

bool ReservationClient::ExtendReservation(
    const std::string& reservation_id,
    int32_t additional_minutes,
    int64_t& new_expires,
    std::string& p2p_auth_token) {

    if (!connected_ || !stub_) {
        last_error_ = "Not connected";
        return false;
    }

    spdlog::info("Extending reservation {} by {} minutes...", reservation_id, additional_minutes);

    grpc::ClientContext context;
    AddAuthMetadata(context);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(30));

    cyxwiz::protocol::ExtendReservationRequest request;
    request.set_reservation_id(reservation_id);
    request.set_additional_minutes(additional_minutes);

    cyxwiz::protocol::ExtendReservationResponse response;
    grpc::Status status = stub_->ExtendReservation(&context, request, &response);

    if (!status.ok()) {
        last_error_ = "gRPC error: " + status.error_message();
        spdlog::error("ExtendReservation failed: {}", last_error_);
        return false;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        last_error_ = response.error().message();
        spdlog::error("ExtendReservation rejected: {}", last_error_);
        return false;
    }

    new_expires = response.new_expires();
    p2p_auth_token = response.p2p_auth_token();

    // Update current reservation
    current_reservation_.end_time = new_expires;
    current_reservation_.p2p_auth_token = p2p_auth_token;

    spdlog::info("Reservation extended! New end time: {}", new_expires);
    return true;
}

bool ReservationClient::GetReservation(
    const std::string& reservation_id,
    cyxwiz::protocol::ReservationInfo& out_info) {

    if (!connected_ || !stub_) {
        last_error_ = "Not connected";
        return false;
    }

    grpc::ClientContext context;
    AddAuthMetadata(context);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));

    cyxwiz::protocol::GetReservationRequest request;
    request.set_reservation_id(reservation_id);

    cyxwiz::protocol::GetReservationResponse response;
    grpc::Status status = stub_->GetReservation(&context, request, &response);

    if (!status.ok()) {
        last_error_ = "gRPC error: " + status.error_message();
        return false;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        last_error_ = response.error().message();
        return false;
    }

    out_info = response.reservation();
    return true;
}

bool ReservationClient::GetActiveReservations(
    std::vector<cyxwiz::protocol::ActiveReservationInfo>& out_reservations) {

    if (!connected_ || !stub_) {
        last_error_ = "Not connected";
        return false;
    }

    spdlog::info("Checking for the signed-in user's active reservations");

    grpc::ClientContext context;
    AddAuthMetadata(context);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));

    cyxwiz::protocol::GetActiveReservationsRequest request;

    cyxwiz::protocol::GetActiveReservationsResponse response;
    grpc::Status status = stub_->GetActiveReservations(&context, request, &response);

    if (!status.ok()) {
        last_error_ = "gRPC error: " + status.error_message();
        spdlog::error("GetActiveReservations failed: {}", last_error_);
        return false;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        last_error_ = response.error().message();
        spdlog::warn("GetActiveReservations: {}", last_error_);
        return false;
    }

    out_reservations.clear();
    for (const auto& res : response.reservations()) {
        out_reservations.push_back(res);
        spdlog::info("Found active reservation: {} (node: {}, time left: {}s)",
                     res.reservation_id(), res.node_id(), res.time_remaining_seconds());
    }

    spdlog::info("Found {} active reservation(s)", out_reservations.size());
    return true;
}

bool ReservationClient::GetReconnectionToken(
    const std::string& reservation_id,
    std::string& out_p2p_token,
    int64_t& out_token_expires,
    std::string& out_node_endpoint,
    int64_t& out_time_remaining) {

    if (!connected_ || !stub_) {
        last_error_ = "Not connected";
        return false;
    }

    spdlog::info("Getting reconnection token for reservation: {}", reservation_id);

    grpc::ClientContext context;
    AddAuthMetadata(context);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));

    cyxwiz::protocol::GetReconnectionTokenRequest request;
    request.set_reservation_id(reservation_id);

    cyxwiz::protocol::GetReconnectionTokenResponse response;
    grpc::Status status = stub_->GetReconnectionToken(&context, request, &response);

    if (!status.ok()) {
        last_error_ = "gRPC error: " + status.error_message();
        spdlog::error("GetReconnectionToken failed: {}", last_error_);
        return false;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        last_error_ = response.error().message();
        spdlog::error("GetReconnectionToken rejected: {}", last_error_);
        return false;
    }

    out_p2p_token = response.p2p_auth_token();
    out_token_expires = response.p2p_token_expires();
    out_node_endpoint = response.node_endpoint();
    out_time_remaining = response.time_remaining_seconds();

    // Update current reservation with reconnection info
    current_reservation_.reservation_id = reservation_id;
    current_reservation_.node_endpoint = out_node_endpoint;
    current_reservation_.p2p_auth_token = out_p2p_token;
    current_reservation_.p2p_token_expires = out_token_expires;

    spdlog::info("Reconnection token obtained! Endpoint: {}, Time remaining: {}s",
                 out_node_endpoint, out_time_remaining);

    return true;
}

void ReservationClient::StartHeartbeat(
    const std::string& reservation_id,
    const std::string& job_id,
    int interval_seconds) {

    if (shutdown_requested_ || heartbeat_worker == this) return;
    StopHeartbeat();

    heartbeat_reservation_id_ = reservation_id;
    heartbeat_job_id_ = job_id;
    heartbeat_interval_seconds_ = interval_seconds;
    heartbeat_active_ = true;
    heartbeat_training_active_ = false;
    heartbeat_progress_ = 0.0;

    heartbeat_thread_ = std::thread(&ReservationClient::HeartbeatThreadFunc, this);

    spdlog::info("Heartbeat started for reservation {} (interval: {}s)",
                 reservation_id, interval_seconds);
}

void ReservationClient::StopHeartbeat() {
    heartbeat_active_ = false;
    if (heartbeat_worker == this) return;
    {
        std::lock_guard<std::mutex> lock(heartbeat_mutex_);
        if (heartbeat_context_) heartbeat_context_->TryCancel();
    }
    if (heartbeat_thread_.joinable()) heartbeat_thread_.join();
}

void ReservationClient::UpdateHeartbeatState(
    const std::string& job_id,
    bool training_active,
    double progress,
    const std::map<std::string, double>& metrics) {

    std::lock_guard<std::mutex> lock(heartbeat_mutex_);
    heartbeat_job_id_ = job_id;
    heartbeat_training_active_ = training_active;
    heartbeat_progress_ = progress;
    heartbeat_metrics_ = metrics;
}

void ReservationClient::HeartbeatThreadFunc() {
    heartbeat_worker = this;
    while (heartbeat_active_) {
        if (!SendHeartbeat() && heartbeat_active_) {
            spdlog::warn("Heartbeat failed, will retry...");
        }

        // Sleep in small intervals to allow quick shutdown
        for (int i = 0; i < heartbeat_interval_seconds_ * 10 && heartbeat_active_; i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    spdlog::info("Heartbeat stopped for reservation {}", heartbeat_reservation_id_);
}

bool ReservationClient::SendHeartbeat() {
    if (!connected_ || !stub_) {
        return false;
    }

    auto context = std::make_unique<grpc::ClientContext>();
    AddAuthMetadata(*context);
    context->set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));

    cyxwiz::protocol::EngineHeartbeatRequest request;
    request.set_reservation_id(heartbeat_reservation_id_);
    {
        std::lock_guard<std::mutex> lock(heartbeat_mutex_);
        if (!heartbeat_active_) return false;
        heartbeat_context_ = std::move(context);
        request.set_job_id(heartbeat_job_id_);
        request.set_training_active(heartbeat_training_active_);
        request.set_job_progress(heartbeat_progress_);
        for (const auto& [key, value] : heartbeat_metrics_) {
            (*request.mutable_current_metrics())[key] = value;
        }
    }

    cyxwiz::protocol::EngineHeartbeatResponse response;
    grpc::Status status = stub_->EngineHeartbeat(heartbeat_context_.get(), request, &response);
    {
        std::lock_guard<std::mutex> lock(heartbeat_mutex_);
        heartbeat_context_.reset();
    }
    if (!heartbeat_active_) return false;
    if (!status.ok()) {
        spdlog::warn("Heartbeat RPC failed: {}", status.error_message());
        return false;
    }

    if (response.status() != cyxwiz::protocol::STATUS_SUCCESS) {
        spdlog::warn("Heartbeat rejected: {}", response.message());
        // The central server answered but does not know the reservation
        // (error 404): it is over for the Engine too.
        if (heartbeat_callback_ && response.has_error() && response.error().code() == 404) {
            HeartbeatReport report;
            report.gone = true;
            report.message = response.message().empty() ? response.error().message() : response.message();
            heartbeat_callback_(report);
        }
        return false;
    }

    if (heartbeat_callback_) {
        HeartbeatReport report;
        report.time_remaining = response.time_remaining_seconds();
        report.should_extend = response.should_extend();
        heartbeat_callback_(report);
    }

    // Log if time is running low
    if (response.should_extend()) {
        spdlog::warn("Reservation time running low! {} seconds remaining",
                     response.time_remaining_seconds());
    }

    return true;
}

} // namespace network
