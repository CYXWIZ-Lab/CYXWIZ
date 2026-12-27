#include "ipc/daemon_client.h"
#include "ipc/job_messages.h"

// Generated protobuf/gRPC headers
#include <daemon.grpc.pb.h>
#include <daemon.pb.h>

#include <spdlog/spdlog.h>
#include <chrono>
#include <thread>

namespace cyxwiz::servernode::ipc {

using namespace cyxwiz::daemon;

// Pimpl wrapper for gRPC stub
class DaemonServiceStub {
public:
    std::unique_ptr<DaemonService::Stub> stub;
};

DaemonClient::DaemonClient() = default;

DaemonClient::~DaemonClient() {
    Disconnect();
}

bool DaemonClient::Connect(const std::string& address) {
    StopWatch();  // it reads channel_, which is replaced below
    if (connected_.load()) {
        Disconnect();
    }

    address_ = address;

    // Create channel arguments
    grpc::ChannelArguments args;
    args.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, 10000);
    args.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 5000);
    // A restarted daemon is found within ~2 s (gRPC's default back-off grows to 2 min).
    args.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, 500);
    args.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, 2000);

    channel_ = grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), args);

    if (!channel_) {
        spdlog::error("Failed to create channel to {}", address);
        return false;
    }

    // The stub exists from here on, so the watch can mark the client connected
    // when a daemon that is not up yet starts.
    stub_ = std::make_unique<DaemonServiceStub>();
    stub_->stub = DaemonService::NewStub(channel_);

    // Wait for connection with timeout
    auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(5);
    if (!channel_->WaitForConnected(deadline)) {
        spdlog::error("Failed to connect to daemon at {} (timeout); retrying in the background", address);
        StartWatch();
        return false;
    }

    connected_.store(true);
    StartWatch();
    spdlog::info("Connected to daemon at {}", address);
    return true;
}

void DaemonClient::StartWatch() {
    StopWatch();
    watch_stop_.store(false);
    watch_thread_ = std::thread([this, address = address_]() {
        while (!watch_stop_.load()) {
            if (!connected_.load() && channel_ && stub_) {
                // Asks the channel to connect; returns once it is ready or after 1 s.
                if (channel_->WaitForConnected(std::chrono::system_clock::now() + std::chrono::seconds(1))) {
                    connected_.store(true);
                    spdlog::info("Connected to daemon at {} (it answered after a wait)", address);
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
        }
    });
}

void DaemonClient::StopWatch() {
    watch_stop_.store(true);
    if (watch_thread_.joinable()) watch_thread_.join();
}

void DaemonClient::Disconnect() {
    StopWatch();  // it reads channel_, which is reset below

    connected_.store(false);
    stub_.reset();
    channel_.reset();

    spdlog::info("Disconnected from daemon");
}

bool DaemonClient::GetStatus(DaemonStatus& status) {
    if (!connected_.load() || !stub_) return false;

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));

    GetStatusRequest request;
    GetStatusResponse response;

    auto grpc_status = stub_->stub->GetStatus(&context, request, &response);
    if (!grpc_status.ok()) {
        spdlog::error("GetStatus failed: {}", grpc_status.error_message());
        // If connection is lost (not just a temporary error), mark as disconnected
        if (grpc_status.error_code() == grpc::StatusCode::UNAVAILABLE ||
            grpc_status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) {
            spdlog::warn("Daemon connection lost, marking as disconnected");
            connected_.store(false);
        }
        return false;
    }

    status.node_id = response.node_id();
    status.central_server = response.central_server();
    status.connected_to_central = response.central_server_status() == ConnectionStatus::CONNECTION_STATUS_CONNECTED;
    status.gpu_name = response.gpu_name();
    status.gpu_count = response.gpu_count();
    status.node = ReadNodeStatus(response.node());

    if (response.has_metrics()) {
        auto& m = response.metrics();
        status.metrics.cpu_usage = m.cpu_usage();
        status.metrics.gpu_usage = m.gpu_usage();
        status.metrics.ram_usage = m.ram_usage();
        status.metrics.vram_usage = m.vram_usage();
        status.metrics.vram_total = m.vram_total_bytes();
        status.metrics.vram_used = m.vram_used_bytes();
    }

    return true;
}

bool DaemonClient::ListJobs(std::vector<core::NodeJob>& jobs) {
    if (!connected_.load() || !stub_) {
        spdlog::warn("ListJobs: Not connected or no stub");
        return false;
    }

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));

    ListJobsResponse response;

    auto status = stub_->stub->ListJobs(&context, ListJobsRequest(), &response);
    if (!status.ok()) {
        spdlog::error("ListJobs gRPC failed: {} (code={})",
                     status.error_message(), static_cast<int>(status.error_code()));
        return false;
    }

    jobs.clear();
    for (const auto& message : response.jobs()) jobs.push_back(ReadJobInfo(message));
    return true;
}

bool DaemonClient::CancelJob(const std::string& job_id, std::string& error) {
    if (!connected_.load() || !stub_) {
        error = "Not connected";
        return false;
    }

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));

    CancelJobRequest request;
    request.set_job_id(job_id);
    CancelJobResponse response;

    auto status = stub_->stub->CancelJob(&context, request, &response);
    if (!status.ok()) {
        error = status.error_message();
        return false;
    }

    if (!response.success()) {
        error = response.error_message();
        return false;
    }

    return true;
}

bool DaemonClient::GetLogs(std::vector<LogEntry>& entries, int limit) {
    if (!connected_.load() || !stub_) return false;

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));

    GetLogsRequest request;
    request.set_limit(limit);
    GetLogsResponse response;

    auto status = stub_->stub->GetLogs(&context, request, &response);
    if (!status.ok()) {
        return false;
    }

    entries.clear();
    for (const auto& e : response.entries()) {
        LogEntry entry;
        entry.timestamp = e.timestamp();
        entry.level = e.level();
        entry.message = e.message();
        entries.push_back(entry);
    }

    return true;
}

} // namespace cyxwiz::servernode::ipc
