// daemon_service.cpp - gRPC service implementation for daemon management
#include "ipc/daemon_service.h"
#include "core/grpc_listen.h"
#include "core/node_jobs.h"
#include "ipc/job_messages.h"

// Generated protobuf/gRPC headers
#include <daemon.grpc.pb.h>
#include <daemon.pb.h>
#include "job_limits.h"
#include "node_group_state.h"
#include "node_job_route.h"
#include "deployment_manager.h"
#include "node_client.h"
#include "core/metrics_collector.h"
#include "core/state_manager.h"
#include "core/backend_manager.h"
#include "core/config_manager.h"
#include "core/log_level.h"
#include "core/node_log.h"
#include "core/lent_devices.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/device.h>

#include <spdlog/spdlog.h>
#include <chrono>
#include <ctime>
#include <thread>
#include <functional>

// External callback for node_id persistence (defined in daemon_main.cpp)
extern std::function<void(const std::string&, const std::string&)> g_save_node_id_callback;

namespace cyxwiz::servernode::ipc {

using namespace cyxwiz::daemon;

DaemonServiceImpl::DaemonServiceImpl(
    const std::string& node_id,
    StopJob stop_job,
    ReservedUntil reserved_until,
    DeploymentManager* deployment_manager,
    NodeClient* node_client,
    core::MetricsCollector* metrics,
    core::StateManager* state,
    core::ConfigManager* config)
    : node_id_(node_id)
    , stop_job_(std::move(stop_job))
    , reserved_until_(std::move(reserved_until))
    , deployment_manager_(deployment_manager)
    , node_client_(node_client)
    , metrics_(metrics)
    , state_(state)
    , config_(config)
    , start_time_(std::chrono::system_clock::now().time_since_epoch().count()) {
}

DaemonServiceImpl::~DaemonServiceImpl() {
    Stop();
}

void DaemonServiceImpl::SetEndDaemon(EndDaemon end) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    end_daemon_ = std::move(end);
}

bool DaemonServiceImpl::Start(const std::string& address) {
    if (running_.load()) {
        spdlog::warn("Daemon service already running");
        return false;
    }

    grpc::ServerBuilder builder;
    cyxwiz::servernode::core::ListenExclusively(builder, address, grpc::InsecureServerCredentials());
    builder.RegisterService(this);

    server_ = builder.BuildAndStart();
    if (!server_) {
        spdlog::error("Failed to start daemon service on {}", address);
        return false;
    }

    running_.store(true);
    spdlog::info("Daemon IPC service started on {}", address);
    return true;
}

void DaemonServiceImpl::Stop() {
    if (!running_.load()) return;

    running_.store(false);
    if (server_) {
        // With a limit: it waits for every connection to close, and an idle one can stay open
        server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(2));
        server_.reset();
    }
    spdlog::info("Daemon IPC service stopped");
}

// ============================================================================
// Status & Metrics
// ============================================================================

core::NodeStatus DaemonServiceImpl::Status() const {
    core::NodeFacts facts;
    if (node_client_) {
        facts.link = node_client_->Link();
        facts.server = node_client_->ServerAddress();
        facts.signed_in = node_client_->HasAuthToken();
    }
    facts.training_allowed = JobLimits().takes_jobs;
    facts.in_group = NodeInGroup().load();
    if (const auto route = NodeJobRoute()) {
        facts.device = core::NodeDeviceName(route->type, route->device_id);
        if (facts.device.empty()) facts.device = cyxwiz::ExecutionDeviceSelectionBackendName(route->type);
        facts.device_verified = JobRouteVerified(*route);
    }
    facts.jobs = static_cast<int>(core::JobsOfThisNode().List(false).size());
    if (reserved_until_) facts.reserved_until = reserved_until_();
    return core::StatusOf(facts, static_cast<std::int64_t>(std::time(nullptr)));
}

grpc::Status DaemonServiceImpl::GetStatus(
    grpc::ServerContext* /*context*/,
    const GetStatusRequest* /*request*/,
    GetStatusResponse* response) {

    response->set_node_id(node_id_);
    response->set_version(cyxwiz::GetVersionString());

    const auto link = node_client_ ? node_client_->Link().state : core::ServerLink::State::NotJoined;
    response->set_central_server_status(
        link == core::ServerLink::State::SignInNeeded     ? ConnectionStatus::CONNECTION_STATUS_AUTH_REQUIRED
        : link == core::ServerLink::State::Connected      ? ConnectionStatus::CONNECTION_STATUS_CONNECTED
        : node_client_ && node_client_->IsRegistered()    ? ConnectionStatus::CONNECTION_STATUS_CONNECTING
                                                          : ConnectionStatus::CONNECTION_STATUS_DISCONNECTED);

    const auto status = Status();
    auto* node = response->mutable_node();
    // The message's states are these, after "unspecified"
    static_assert(static_cast<int>(core::NodeState::SignedOut) + 1 == NODE_STATE_SIGNED_OUT &&
                  static_cast<int>(core::NodeState::Training) + 1 == NODE_STATE_TRAINING);
    node->set_state(static_cast<NodeState>(static_cast<int>(status.state) + 1));
    node->set_title(status.title);
    node->set_text(status.text);
    node->set_next_step(status.next_step);
    node->set_since(status.since);

    // Uptime
    auto now = std::chrono::system_clock::now().time_since_epoch().count();
    response->set_uptime_seconds((now - start_time_) / 1000000000);

    // Job/deployment counts
    response->set_active_jobs(static_cast<int32_t>(core::JobsOfThisNode().List(false).size()));
    if (deployment_manager_) {
        response->set_active_deployments(static_cast<int32_t>(deployment_manager_->GetActiveDeploymentCount()));
    }

    // Metrics
    if (metrics_) {
        auto m = metrics_->GetCurrentMetrics();
        auto* metrics_pb = response->mutable_metrics();
        metrics_pb->set_cpu_usage(m.cpu_usage);
        metrics_pb->set_gpu_usage(m.gpu_usage);
        metrics_pb->set_ram_usage(m.ram_usage);
        metrics_pb->set_vram_usage(m.vram_usage);
        metrics_pb->set_ram_total_bytes(m.ram_total_bytes);
        metrics_pb->set_ram_used_bytes(m.ram_used_bytes);
        metrics_pb->set_vram_total_bytes(m.vram_total_bytes);
        metrics_pb->set_vram_used_bytes(m.vram_used_bytes);
        metrics_pb->set_gpu_count(m.gpu_count);

        // Per-GPU metrics
        for (const auto& gpu : m.gpus) {
            auto* gpu_pb = metrics_pb->add_gpus();
            gpu_pb->set_device_id(gpu.device_id);
            gpu_pb->set_name(gpu.name);
            gpu_pb->set_vendor(gpu.vendor);
            gpu_pb->set_usage_3d(gpu.usage_3d);
            gpu_pb->set_usage_copy(gpu.usage_copy);
            gpu_pb->set_usage_video_decode(gpu.usage_video_decode);
            gpu_pb->set_usage_video_encode(gpu.usage_video_encode);
            gpu_pb->set_memory_usage(gpu.memory_usage);
            gpu_pb->set_vram_used_bytes(gpu.vram_used_bytes);
            gpu_pb->set_vram_total_bytes(gpu.vram_total_bytes);
            gpu_pb->set_temperature_celsius(gpu.temperature_celsius);
            gpu_pb->set_power_watts(gpu.power_watts);
            gpu_pb->set_is_nvidia(gpu.is_nvidia);
        }

        // GPU info from first GPU or default
        if (!m.gpus.empty()) {
            response->set_gpu_name(m.gpus[0].name);
            response->set_gpu_count(m.gpu_count);
        } else {
            response->set_gpu_name("Unknown GPU");
            response->set_gpu_count(m.gpu_count);
        }
    } else {
        // GPU info fallback
        response->set_gpu_name("Unknown GPU");
        response->set_gpu_count(0);
    }

    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::GetMetrics(
    grpc::ServerContext* /*context*/,
    const GetMetricsRequest* /*request*/,
    GetMetricsResponse* response) {

    if (!metrics_) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Metrics not available");
    }

    auto m = metrics_->GetCurrentMetrics();
    auto* metrics_pb = response->mutable_metrics();
    metrics_pb->set_cpu_usage(m.cpu_usage);
    metrics_pb->set_gpu_usage(m.gpu_usage);
    metrics_pb->set_ram_usage(m.ram_usage);
    metrics_pb->set_vram_usage(m.vram_usage);
    metrics_pb->set_ram_total_bytes(m.ram_total_bytes);
    metrics_pb->set_ram_used_bytes(m.ram_used_bytes);
    metrics_pb->set_vram_total_bytes(m.vram_total_bytes);
    metrics_pb->set_vram_used_bytes(m.vram_used_bytes);
    metrics_pb->set_gpu_count(m.gpu_count);

    // Per-GPU metrics
    for (const auto& gpu : m.gpus) {
        auto* gpu_pb = metrics_pb->add_gpus();
        gpu_pb->set_device_id(gpu.device_id);
        gpu_pb->set_name(gpu.name);
        gpu_pb->set_vendor(gpu.vendor);
        gpu_pb->set_usage_3d(gpu.usage_3d);
        gpu_pb->set_usage_copy(gpu.usage_copy);
        gpu_pb->set_usage_video_decode(gpu.usage_video_decode);
        gpu_pb->set_usage_video_encode(gpu.usage_video_encode);
        gpu_pb->set_memory_usage(gpu.memory_usage);
        gpu_pb->set_vram_used_bytes(gpu.vram_used_bytes);
        gpu_pb->set_vram_total_bytes(gpu.vram_total_bytes);
        gpu_pb->set_temperature_celsius(gpu.temperature_celsius);
        gpu_pb->set_power_watts(gpu.power_watts);
        gpu_pb->set_is_nvidia(gpu.is_nvidia);
    }

    // History (get 60 samples for graph)
    auto cpu_hist = metrics_->GetHistory(core::MetricType::CPU, 60);
    auto gpu_hist = metrics_->GetHistory(core::MetricType::GPU, 60);
    auto ram_hist = metrics_->GetHistory(core::MetricType::RAM, 60);
    auto vram_hist = metrics_->GetHistory(core::MetricType::VRAM, 60);

    for (float v : cpu_hist) response->add_cpu_history(v);
    for (float v : gpu_hist) response->add_gpu_history(v);
    for (float v : ram_hist) response->add_ram_history(v);
    for (float v : vram_hist) response->add_vram_history(v);

    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::StreamMetrics(
    grpc::ServerContext* context,
    const StreamMetricsRequest* request,
    grpc::ServerWriter<MetricsUpdate>* writer) {

    int interval_ms = request->interval_ms() > 0 ? request->interval_ms() : 1000;

    while (!context->IsCancelled() && running_.load()) {
        if (metrics_) {
            auto m = metrics_->GetCurrentMetrics();

            MetricsUpdate update;
            update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());

            auto* metrics_pb = update.mutable_metrics();
            metrics_pb->set_cpu_usage(m.cpu_usage);
            metrics_pb->set_gpu_usage(m.gpu_usage);
            metrics_pb->set_ram_usage(m.ram_usage);
            metrics_pb->set_vram_usage(m.vram_usage);

            if (!writer->Write(update)) {
                break;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }

    return grpc::Status::OK;
}

// ============================================================================
// Jobs
// ============================================================================

grpc::Status DaemonServiceImpl::ListJobs(
    grpc::ServerContext* /*context*/,
    const ListJobsRequest* request,
    ListJobsResponse* response) {

    for (const auto& job : core::JobsOfThisNode().List(request->include_completed())) {
        if (request->limit() > 0 && response->jobs_size() >= request->limit()) break;
        FillJobInfo(job, !core::HasEnded(job.phase), *response->add_jobs());
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::GetJob(
    grpc::ServerContext* /*context*/,
    const GetJobRequest* request,
    GetJobResponse* response) {

    const auto job = core::JobsOfThisNode().Find(request->job_id());
    if (!job) return grpc::Status(grpc::StatusCode::NOT_FOUND, "There is no job " + request->job_id() + " on this node.");
    FillJobInfo(*job, true, *response->mutable_job());
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::CancelJob(
    grpc::ServerContext* /*context*/,
    const CancelJobRequest* request,
    CancelJobResponse* response) {

    response->set_success(stop_job_ && stop_job_(request->job_id()));
    if (response->success()) {
        spdlog::info("Job {} is stopped on this node", request->job_id());
    } else {
        response->set_error_message("Job " + request->job_id() + " does not run on this node (any more).");
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::StreamJobUpdates(
    grpc::ServerContext* context,
    const StreamJobUpdatesRequest* /*request*/,
    grpc::ServerWriter<JobUpdate>* writer) {

    const auto& jobs = core::JobsOfThisNode();
    std::uint64_t seen = 0;
    bool first = true;
    while (!context->IsCancelled() && running_.load()) {
        // Wakes each second to see that the reader left
        for (const auto& job : jobs.ChangedSince(seen, std::chrono::seconds(1))) {
            if (first && core::HasEnded(job.phase)) continue;
            JobUpdate update;
            update.set_job_id(job.id);
            FillJobInfo(job, !core::HasEnded(job.phase), *update.mutable_job());
            if (!writer->Write(update)) return grpc::Status::OK;
        }
        first = false;
    }
    return grpc::Status::OK;
}

// ============================================================================
// Deployments
// ============================================================================

grpc::Status DaemonServiceImpl::ListDeployments(
    grpc::ServerContext* /*context*/,
    const ListDeploymentsRequest* /*request*/,
    ListDeploymentsResponse* response) {

    if (!state_) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "State not available");
    }

    auto deployments = state_->GetDeployments();
    for (const auto& dep : deployments) {
        auto* dep_pb = response->add_deployments();
        dep_pb->set_id(dep.id);
        dep_pb->set_model_name(dep.model_name);
        dep_pb->set_model_path(dep.model_id);  // Use model_id as path
        dep_pb->set_format(dep.format);
        dep_pb->set_port(dep.port);
        dep_pb->set_request_count(dep.request_count);

        if (dep.status == "Running") {
            dep_pb->set_status(DeploymentStatus::DEPLOYMENT_STATUS_RUNNING);
        } else if (dep.status == "Loading") {
            dep_pb->set_status(DeploymentStatus::DEPLOYMENT_STATUS_LOADING);
        } else if (dep.status == "Stopped") {
            dep_pb->set_status(DeploymentStatus::DEPLOYMENT_STATUS_STOPPED);
        } else {
            dep_pb->set_status(DeploymentStatus::DEPLOYMENT_STATUS_ERROR);
        }
    }

    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::DeployModel(
    grpc::ServerContext* /*context*/,
    const DeployModelRequest* /*request*/,
    DeployModelResponse* response) {

    // Not built yet (TOFIX188): say so, never a success nothing stands behind
    response->set_success(false);
    response->set_error_message("Deploying a model from here is not built yet. Nothing was deployed.");
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::UndeployModel(
    grpc::ServerContext* /*context*/,
    const UndeployModelRequest* /*request*/,
    UndeployModelResponse* response) {

    if (!deployment_manager_) {
        response->set_success(false);
        response->set_error_message("Deployment manager not available");
        return grpc::Status::OK;
    }

    // TODO: Call deployment_manager to undeploy
    response->set_success(true);

    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::GetDeploymentStatus(
    grpc::ServerContext* /*context*/,
    const GetDeploymentStatusRequest* /*request*/,
    GetDeploymentStatusResponse* /*response*/) {

    // TODO: Implement
    return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "Not implemented");
}

// ============================================================================
// Models
// ============================================================================

grpc::Status DaemonServiceImpl::ListLocalModels(
    grpc::ServerContext* /*context*/,
    const ListLocalModelsRequest* /*request*/,
    ListLocalModelsResponse* /*response*/) {

    // TODO: Scan model directories
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::ScanModels(
    grpc::ServerContext* /*context*/,
    const ScanModelsRequest* /*request*/,
    ScanModelsResponse* response) {

    // TODO: Implement model scanning
    response->set_models_found(0);
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::DeleteModel(
    grpc::ServerContext* /*context*/,
    const DeleteModelRequest* /*request*/,
    DeleteModelResponse* response) {

    // TODO: Implement model deletion
    response->set_success(false);
    response->set_error_message("Not implemented");
    return grpc::Status::OK;
}

// ============================================================================
// API Keys
// ============================================================================

grpc::Status DaemonServiceImpl::ListAPIKeys(
    grpc::ServerContext* /*context*/,
    const ListAPIKeysRequest* /*request*/,
    ListAPIKeysResponse* /*response*/) {

    // TODO: Get from APIKeyManager
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::CreateAPIKey(
    grpc::ServerContext* /*context*/,
    const CreateAPIKeyRequest* /*request*/,
    CreateAPIKeyResponse* response) {

    // TODO: Create via APIKeyManager
    response->set_success(true);
    response->set_key("cyx_sk_live_" + std::to_string(std::time(nullptr)));

    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::RevokeAPIKey(
    grpc::ServerContext* /*context*/,
    const RevokeAPIKeyRequest* /*request*/,
    RevokeAPIKeyResponse* response) {

    // TODO: Revoke via APIKeyManager
    response->set_success(true);
    return grpc::Status::OK;
}

// ============================================================================
// Configuration
// ============================================================================

grpc::Status DaemonServiceImpl::GetConfig(
    grpc::ServerContext* /*context*/,
    const GetConfigRequest* /*request*/,
    GetConfigResponse* response) {

    if (!config_) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Config not available");
    }

    auto cfg = config_->GetConfig();
    response->set_node_name(cfg.node_name);
    response->set_central_server_address(cfg.central_server);
    response->set_max_concurrent_jobs(cfg.max_concurrent_jobs);
    response->set_region(cfg.region);
    response->set_training_enabled(cfg.training_enabled);
    response->set_log_level(cfg.log_level);

    // models_directory is a single path, add it as the only directory
    response->add_model_directories(cfg.models_directory);

    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::SetConfig(
    grpc::ServerContext* /*context*/,
    const SetConfigRequest* request,
    SetConfigResponse* response) {

    if (!config_) {
        response->set_success(false);
        response->set_error_message("Config not available");
        return grpc::Status::OK;
    }

    if (request->max_concurrent_jobs() < 1) {
        response->set_success(false);
        response->set_error_message("The number of jobs at once must be 1 or more");
        return grpc::Status::OK;
    }

    if (!core::IsLogLevel(request->log_level())) {
        response->set_success(false);
        response->set_error_message("The log level is one of trace, debug, info, warn, error and off");
        return grpc::Status::OK;
    }

    const bool saved = config_->Update([&](core::NodeConfig& cfg) {
        cfg.node_name = request->node_name();
        if (request->has_region()) cfg.region = request->region();
        cfg.central_server = request->central_server_address();
        if (request->has_training_enabled()) cfg.training_enabled = request->training_enabled();
        cfg.max_concurrent_jobs = request->max_concurrent_jobs();
        cfg.log_level = request->log_level();
        if (request->model_directories_size() > 0) cfg.models_directory = request->model_directories(0);
    });
    if (!saved) {
        response->set_success(false);
        response->set_error_message("The settings file could not be written; see the node's log");
        return grpc::Status::OK;
    }
    const auto saved_config = config_->GetConfig();
    core::SetNodeLogLevel(saved_config.log_level);
    SetJobLimits(saved_config.training_enabled, saved_config.max_concurrent_jobs);

    // The name, the region and the server are the ones the daemon started with
    const auto& running = core::BackendManager::Instance().GetConfig();
    response->set_success(true);
    response->set_restart_required(running.node_name != saved_config.node_name || running.region != saved_config.region ||
                                   running.central_server != saved_config.central_server);

    return grpc::Status::OK;
}

// ============================================================================
// Earnings
// ============================================================================

grpc::Status DaemonServiceImpl::GetEarnings(
    grpc::ServerContext* /*context*/,
    const GetEarningsRequest* /*request*/,
    GetEarningsResponse* response) {

    if (!state_) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "State not available");
    }

    auto today = state_->GetEarningsToday();
    auto week = state_->GetEarningsThisWeek();
    auto month = state_->GetEarningsThisMonth();

    auto* earnings = response->mutable_earnings();
    earnings->set_today(today.total_earnings);
    earnings->set_this_week(week.total_earnings);
    earnings->set_this_month(month.total_earnings);
    // jobs_completed not in EarningsInfo, use 0
    earnings->set_jobs_completed(0);

    return grpc::Status::OK;
}

// ============================================================================
// Logs
// ============================================================================

static void Fill(cyxwiz::daemon::LogEntry* entry, const core::NodeLogLine& line) {
    entry->set_timestamp(line.time);
    entry->set_level(line.level);
    entry->set_message(line.text);
}

grpc::Status DaemonServiceImpl::GetLogs(
    grpc::ServerContext* /*context*/,
    const GetLogsRequest* request,
    GetLogsResponse* response) {

    const std::size_t most = request->limit() > 0 ? request->limit() : 100;
    for (const auto& line : core::NodeLogLines(0, most, request->level_filter())) {
        if (line.time >= request->since_timestamp()) Fill(response->add_entries(), line);
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::StreamLogs(
    grpc::ServerContext* context,
    const StreamLogsRequest* request,
    grpc::ServerWriter<cyxwiz::daemon::LogEntry>* writer) {

    // From now on: the lines already there come from GetLogs
    const auto newest = core::NodeLogLines(0, 1);
    std::uint64_t sent = newest.empty() ? 0 : newest.back().number;
    while (!context->IsCancelled() && running_.load()) {
        for (const auto& line : core::NodeLogLines(sent, 500, request->level_filter())) {
            cyxwiz::daemon::LogEntry entry;
            Fill(&entry, line);
            if (!writer->Write(entry)) return grpc::Status::OK;
            sent = line.number;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    return grpc::Status::OK;
}

// ============================================================================
// Daemon Control
// ============================================================================

grpc::Status DaemonServiceImpl::Shutdown(
    grpc::ServerContext* /*context*/,
    const ShutdownRequest* request,
    ShutdownResponse* response) {

    spdlog::info("Shutdown requested via IPC (graceful={})", request->graceful());

    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        if (end_daemon_) end_daemon_(false);
    }

    response->set_success(true);
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::Restart(
    grpc::ServerContext* /*context*/,
    const RestartRequest* /*request*/,
    RestartResponse* response) {

    spdlog::info("Restart requested via IPC");
    std::lock_guard<std::mutex> lock(callback_mutex_);
    if (end_daemon_) end_daemon_(true);
    response->set_success(static_cast<bool>(end_daemon_));
    return grpc::Status::OK;
}

// ============================================================================
// Resource Allocation & Central Server Connection
// ============================================================================

grpc::Status DaemonServiceImpl::SignIn(
    grpc::ServerContext* /*context*/,
    const SignInRequest* request,
    SignInResponse* response) {
    if (!node_client_ || request->jwt_token().empty()) {
        response->set_error_message("No sign-in was given");
        return grpc::Status::OK;
    }
    std::lock_guard<std::mutex> lock(account_mutex_);
    response->set_success(node_client_->SignIn(request->jwt_token()));
    if (!response->success()) response->set_error_message("This node is registered to another account");
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::SetAllocations(
    grpc::ServerContext* /*context*/,
    const SetAllocationsRequest* request,
    SetAllocationsResponse* response) {

    spdlog::info("SetAllocations called with {} allocations, connect_to_central={}",
                 request->allocations_size(), request->connect_to_central());

    std::lock_guard<std::mutex> lock(account_mutex_);
    const bool connect = request->connect_to_central();
    response->set_connected_to_central(node_client_ && node_client_->IsRegistered());
    if (node_client_ && node_client_->IsRegistered()) response->set_node_id(node_client_->GetNodeId());

    const auto refuse = [&](const std::string& reason) {
        spdlog::warn("SetAllocations refused: {}", reason);
        response->set_success(false);
        response->set_error_message(reason);
        return grpc::Status::OK;
    };
    if (connect && !node_client_) return refuse("NodeClient not initialized");

    // The sign-in the owner has now, also for a node that is registered: its
    // old one may have run out.
    if (connect && !request->jwt_token().empty() && !node_client_->SignIn(request->jwt_token())) {
        return refuse("This node is registered to another account. Sign in with that account.");
    }

    // What the owner lends, as the paths jobs train on. It counts from here on,
    // whether the central server can be reached or not.
    std::vector<core::OfferedDevice> offered;
    for (const auto& alloc : request->allocations()) {
        offered.push_back({alloc.device_type() == daemon::DEVICE_TYPE_GPU, alloc.device_name(), alloc.is_enabled(),
                           alloc.vram_total_mb(), alloc.vram_allocated_mb()});
    }
    const auto choice = core::ResolveLentDevices(offered, core::PathsForJobs(cyxwiz::DetectMachineCapability()));
    if (!choice.refusal.empty()) return refuse(choice.refusal);
    core::SetLentPaths(choice.paths);
    if (const auto route = NodeJobRoute()) {
        spdlog::info("Lent devices changed: jobs train on {}:{}, {} MB lent",
                     cyxwiz::ExecutionDeviceSelectionBackendName(route->type), route->device_id,
                     core::LentDeviceBytes(route->type, route->device_id) / (1024 * 1024));
    }
    if (!connect) {
        response->set_success(true);
        return grpc::Status::OK;
    }

    const bool was_registered = node_client_->IsRegistered();
    if (!was_registered && request->jwt_token().empty()) return refuse("JWT token required for Central Server connection");

    // What the central server hears of them: it sends jobs by the device's type
    constexpr std::uint64_t kMegabyte = 1024 * 1024;
    std::vector<cyxwiz::servernode::DeviceAllocation> devices;
    for (int i = 0; i < request->allocations_size(); ++i) {
        const auto& alloc = request->allocations(i);
        const auto& path = choice.best[static_cast<size_t>(i)];
        if (!path) continue;
        const auto bytes = path->gpu ? core::NodeDeviceBytes(path->type, path->device_id) : 0;
        const bool known = bytes > 0;
        cyxwiz::servernode::DeviceAllocation device{};
        device.device_type = path->gpu ? core::AllocationTypeOf(path->type) : core::kAllocCpu;
        device.device_id = path->device_id;
        device.device_name = alloc.device_name();
        device.is_enabled = true;
        device.vram_total_mb = known ? bytes / kMegabyte : alloc.vram_total_mb();
        device.vram_allocated_mb =
            known ? core::LentDeviceBytes(path->type, path->device_id) / kMegabyte : alloc.vram_allocated_mb();
        device.cores_allocated = alloc.cores_allocated();
        device.memory_total = device.vram_total_mb * kMegabyte;
        devices.push_back(device);
    }

    // A registered node registers again: the central server replaces its devices
    std::string refusal;
    if (!node_client_->RegisterWithAllocations(devices, &refusal)) {
        response->set_connected_to_central(node_client_->IsRegistered());
        if (!refusal.empty()) return refuse("The central server refused this node: " + refusal);
        return refuse(was_registered
                          ? "The change counts on this node, but the central server was not reached and still shows the "
                            "devices of before. Press Apply again."
                          : "Failed to connect to Central Server. Check if server is running.");
    }
    node_client_->StartHeartbeat(10);
    response->set_success(true);
    response->set_connected_to_central(true);
    response->set_node_id(node_client_->GetNodeId());

    // Persist the Central Server node_id for future restarts
    if (g_save_node_id_callback) {
        g_save_node_id_callback(node_client_->GetNodeId(), node_id_);
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::DisconnectFromCentral(
    grpc::ServerContext* /*context*/,
    const DisconnectFromCentralRequest* /*request*/,
    DisconnectFromCentralResponse* response) {

    spdlog::info("DisconnectFromCentral called");

    if (!node_client_) {
        response->set_success(true);  // Already disconnected
        return grpc::Status::OK;
    }

    // Disconnect from Central Server (stops heartbeat and clears registration)
    std::lock_guard<std::mutex> lock(account_mutex_);
    node_client_->Disconnect();

    spdlog::info("Disconnected from Central Server");
    response->set_success(true);
    return grpc::Status::OK;
}

} // namespace cyxwiz::servernode::ipc
