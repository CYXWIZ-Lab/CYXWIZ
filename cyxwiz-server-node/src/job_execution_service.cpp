#include "job_execution_service.h"
#include "node_group_state.h"
#include "job_limits.h"
#include "core/grpc_listen.h"
#include "node_data_dir.h"
#include "node_job_timing.h"
#include "node_job_route.h"
#include "core/sha256_digest.h"
#include "core/execution_device_preferences.h"
#include "core/route_qualification_snapshot.h"
#include "core/run_measure.h"
#include "job_executor.h"
#include "node_client.h"
#include "remote_dataset_fetcher.h"
#include "cloud_dataset_fetcher.h"
#include "core/backend_manager.h"
#include "core/state_manager.h"
#include "core/lent_devices.h"
#include "core/metrics_collector.h"
#include <spdlog/spdlog.h>
#include <grpcpp/create_channel.h>
#include <chrono>
#include <thread>
#include <fstream>
#include <filesystem>
#include <queue>
#include <set>
#include <condition_variable>
#include "node.grpc.pb.h"

namespace cyxwiz {
namespace server_node {

namespace fs = std::filesystem;
using cyxwiz::servernode::FillEnvironmentFingerprint;
using cyxwiz::servernode::MakeJobTiming;
using cyxwiz::servernode::NodeJobDataDir;
using cyxwiz::servernode::NodeJobPhases;

JobExecutionServiceImpl::JobExecutionServiceImpl() {
    // Initialize node capabilities
    capabilities_.add_supported_devices(cyxwiz::protocol::DEVICE_CPU);
#ifdef CYXWIZ_ENABLE_CUDA
    capabilities_.add_supported_devices(cyxwiz::protocol::DEVICE_CUDA);
#endif
#ifdef CYXWIZ_ENABLE_OPENCL
    capabilities_.add_supported_devices(cyxwiz::protocol::DEVICE_OPENCL);
#endif

    capabilities_.set_max_memory(8LL * 1024 * 1024 * 1024); // 8GB default
    capabilities_.set_max_batch_size(512);
    capabilities_.add_supported_optimizers("SGD");
    capabilities_.add_supported_optimizers("Adam");
    capabilities_.add_supported_optimizers("AdamW");
    capabilities_.add_supported_optimizers("RMSprop");
    capabilities_.set_supports_checkpointing(true);
    capabilities_.set_supports_distributed(false);

    // node_id_ will be set in Initialize() from config
}

JobExecutionServiceImpl::~JobExecutionServiceImpl() {
    StopServer();
}

void JobExecutionServiceImpl::Initialize(
    std::shared_ptr<cyxwiz::servernode::JobExecutor> executor,
    const std::string& central_server_address,
    const std::string& node_id,
    const std::string& p2p_secret) {
    job_executor_ = executor;
    central_server_address_ = central_server_address;
    node_id_ = node_id;

    // Create P2P JWT validator
    if (!p2p_secret.empty()) {
        jwt_validator_ = std::make_unique<P2PJwtValidator>(p2p_secret);
        spdlog::info("P2P JWT validation enabled");
    } else {
        spdlog::warn("No p2p_secret configured - P2P JWT validation disabled");
    }
}

bool JobExecutionServiceImpl::StartServer(const std::string& listen_address) {
    if (is_running_) {
        spdlog::warn("JobExecutionService already running");
        return false;
    }

    try {
        grpc::ServerBuilder builder;
        int selected_port = 0;
        cyxwiz::servernode::core::ListenExclusively(builder, listen_address, grpc::InsecureServerCredentials(),
                                                    &selected_port);
        builder.RegisterService(this);

        // Set max message size for large model transfers
        builder.SetMaxReceiveMessageSize(100 * 1024 * 1024); // 100MB
        builder.SetMaxSendMessageSize(100 * 1024 * 1024);    // 100MB

        server_ = builder.BuildAndStart();
        if (!server_) {
            spdlog::error("Failed to start JobExecutionService on {}", listen_address);
            return false;
        }

        bound_port_ = selected_port;
        node_stops_ = false;
        is_running_ = true;
        spdlog::info("JobExecutionService listening on {} (port {})", listen_address, bound_port_);
        return true;
    } catch (const std::exception& e) {
        spdlog::error("Failed to start JobExecutionService: {}", e.what());
        return false;
    }
}

void JobExecutionServiceImpl::StopServer() {
    if (!is_running_ || !server_) {
        return;
    }

    spdlog::info("Stopping JobExecutionService...");

    // Each open stream stops its job with a checkpoint, tells its Engine and
    // ends; one whose Engine is gone waits for its reservation's end no longer.
    node_stops_ = true;
    std::vector<std::shared_ptr<JobSession>> open;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& [reservation, latest] : reservations_) {
            if (auto session = latest.lock()) open.push_back(std::move(session));
        }
    }
    for (const auto& session : open) {
        { std::lock_guard<std::mutex> lock(session->end_mutex); }
        session->end_cv.notify_all();
    }

    server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(30));
    is_running_ = false;
    bound_port_ = 0;
    spdlog::info("JobExecutionService stopped");
}

// ========== gRPC Service Methods ==========

grpc::Status JobExecutionServiceImpl::ConnectToNode(
    grpc::ServerContext* context,
    const cyxwiz::protocol::ConnectRequest* request,
    cyxwiz::protocol::ConnectResponse* response) {

    spdlog::info("========================================");
    spdlog::info("[P2P WORKFLOW] STEP 3: Engine connecting to Server Node!");
    spdlog::info("  Job ID: {}", request->job_id());
    spdlog::info("  Engine Version: {}", request->engine_version());
    spdlog::info("  Peer Address: {}", context->peer());
    spdlog::info("========================================");

    // Verify auth token
    const auto claims = VerifyAuthToken(request->auth_token(), request->job_id());
    if (!claims) {
        response->set_status(cyxwiz::protocol::STATUS_ERROR);
        response->mutable_error()->set_code(401);
        response->mutable_error()->set_message("Invalid or expired auth token");
        return grpc::Status::OK;
    }

    // Store connection info
    ConnectionInfo conn_info;
    conn_info.job_id = request->job_id();
    conn_info.auth_token = request->auth_token();
    conn_info.engine_address = context->peer();
    conn_info.connected_at = std::chrono::system_clock::now().time_since_epoch().count();
    conn_info.is_authenticated = true;
    conn_info.reservation_id = claims->reservation_id;
    conn_info.reservation_expires = claims->reservation_expires;

    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        connections_[context->peer()] = conn_info;
    }

    // Build response
    response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
    response->set_node_id(CurrentNodeId());
    *response->mutable_capabilities() = capabilities_;

    spdlog::info("[P2P WORKFLOW] Engine connected successfully!");
    spdlog::info("  Server Node ID: {}", CurrentNodeId());
    spdlog::info("  Awaiting job config via SendJob...");
    return grpc::Status::OK;
}

grpc::Status JobExecutionServiceImpl::DisconnectFromNode(
    grpc::ServerContext* context,
    const cyxwiz::protocol::DisconnectRequest* request,
    cyxwiz::protocol::DisconnectResponse* response) {

    std::string peer = context->peer();
    spdlog::info("========================================");
    spdlog::info("[P2P WORKFLOW] Engine disconnecting");
    spdlog::info("  Peer: {}", peer);
    spdlog::info("  Reason: {}", request->reason().empty() ? "not specified" : request->reason());
    spdlog::info("========================================");

    // Clean up any jobs from this engine
    CleanupJobsFromEngine(peer, false);

    // Remove connection tracking
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        auto it = connections_.find(peer);
        if (it != connections_.end()) {
            spdlog::info("[DISCONNECT] Removed connection for peer: {}", peer);
            connections_.erase(it);
        } else {
            spdlog::debug("[DISCONNECT] No connection found for peer: {}", peer);
        }
    }

    response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
    response->set_message("Disconnected successfully");

    spdlog::info("[P2P WORKFLOW] Engine disconnected - Node ready for new connections");
    return grpc::Status::OK;
}

namespace {

std::uint64_t MemoryOf(const cyxwiz::protocol::JobConfig& job) {
    return job.estimated_memory() > 0 ? static_cast<std::uint64_t>(job.estimated_memory()) : 0;
}

}  // namespace

// The route jobs will train on (NodeJobRoute), whether it is verified, and the
// memory the owner lends of its device, less the `in_use` other jobs need.
cyxwiz::AdmissionFacts JobExecutionServiceImpl::GatherAdmissionFacts(
    const cyxwiz::protocol::JobConfig& config, std::uint64_t in_use) const {
    cyxwiz::AdmissionFacts facts;
    cyxwiz::DeviceType type = cyxwiz::DeviceType::CPU;
    int device_id = 0;
    if (const auto route = cyxwiz::servernode::NodeJobRoute()) {
        type = route->type;
        device_id = route->device_id;
    }
    facts.route = cyxwiz::ExecutionDeviceSelectionBackendName(type) + ":" + std::to_string(device_id);
    if (const auto snapshot = cyxwiz::GetRouteQualificationSnapshot()) {
        for (const auto& route : snapshot->routes) {
            facts.route_verified =
                facts.route_verified || (route.certified && route.type == type && route.device_id == device_id);
        }
    }
    facts.job_memory = MemoryOf(config);
    const auto whole = cyxwiz::servernode::core::NodeDeviceBytes(type, device_id);
    const auto lent = cyxwiz::servernode::core::LentDeviceBytes(type, device_id);
    // 0 says "not known" here, so a device with nothing left counts as one byte
    facts.device_memory = lent == 0 ? 0 : (lent > in_use ? lent - in_use : 1);
    if (in_use > 0) {
        facts.memory_note = " free for jobs, beside the ones it has";
    } else if (lent < whole) {
        facts.memory_note = " lent by its owner";
    }
    return facts;
}

bool JobExecutionServiceImpl::WaitForEarlierRuns(JobSession& session, const std::string& job_id) {
    constexpr auto kLongest = std::chrono::minutes(1);
    std::shared_ptr<JobSession> earlier;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        earlier = std::move(session.earlier);
    }
    while (earlier) {
        bool ended = false;
        {
            std::unique_lock<std::mutex> lock(earlier->end_mutex);
            ended = earlier->end_cv.wait_for(lock, kLongest, [&] { return earlier->stream_context == nullptr; });
        }
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        if (!ended) {
            session.earlier = std::move(earlier);  // the next try waits for it too
            return false;
        }
        earlier = std::shared_ptr<JobSession>(std::move(earlier->earlier));
    }
    if (job_executor_ && !job_executor_->WaitUntilEnded(job_id, kLongest)) return false;

    std::vector<std::string> runs;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        runs = session.earlier_runs;
    }
    for (const auto& run : runs) {
        if (job_executor_ && !job_executor_->WaitUntilEnded(run, kLongest)) return false;
        std::error_code ec;
        if (run != job_id) std::filesystem::remove_all(NodeJobDataDir(run), ec);
    }
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    session.earlier_runs.clear();
    return true;
}

std::string JobExecutionServiceImpl::Refusal::Text() const {
    // The device's reasons need their heading ("Device problem"); the owner's are whole sentences
    if (kind == cyxwiz::TrainingFailureKind::Refused) return reason;
    return std::string(cyxwiz::TrainingFailureLabel(cyxwiz::TrainingFailureCode(kind))) + ": " + reason;
}

// A reservation has one Engine and one place: its earlier session never stands
// in its own way, and it keeps its place between two of its jobs and after its
// Engine left. A job counts from the moment it is accepted, for its memory too.
JobExecutionServiceImpl::Refusal JobExecutionServiceImpl::RefusalNow(const cyxwiz::protocol::JobConfig& config,
                                                                     const std::string& reservation_id,
                                                                     Moment moment) const {
    const auto refuse = [](std::string reason) {
        return Refusal{cyxwiz::TrainingFailureKind::Refused, std::move(reason)};
    };
    const bool accepting = moment == Moment::Accept;
    const auto& limits = cyxwiz::servernode::JobLimits();
    if (accepting) {
        if (node_stops_) return refuse("This node is stopping.");
        if (cyxwiz::servernode::NodeInGroup().load()) return refuse(cyxwiz::servernode::kNodeInGroupRefusal);
        if (!limits.takes_jobs) return refuse(cyxwiz::servernode::kNodeTakesNoJobsRefusal);
    }

    std::size_t busy = 0;
    std::uint64_t in_use = 0;
    std::set<std::string> streamed;  // runs that belong to a session
    for (const auto& [reservation, latest] : reservations_) {
        const auto session = latest.lock();
        if (!session) continue;
        streamed.insert(session->job_config.job_id());
        streamed.insert(session->earlier_runs.begin(), session->earlier_runs.end());
        if (reservation == reservation_id) continue;
        if (accepting && (session->job_id == config.job_id() || session->job_config.job_id() == config.job_id())) {
            return refuse("This job still runs here in another reservation. Try again when it has ended.");
        }
        ++busy;
        if (accepting ? !session->waiting_for_new_job : session->is_running.load()) in_use += MemoryOf(session->job_config);
    }
    // Jobs the central server assigned run without a session
    if (job_executor_) {
        for (const auto& [id, memory] : job_executor_->ActiveJobMemory()) {
            if (id == config.job_id() || streamed.count(id)) continue;
            ++busy;
            in_use += memory;
        }
    }
    const auto most = static_cast<std::size_t>(limits.max_concurrent_jobs.load());
    if (accepting && busy >= most) {
        return refuse(fmt::format("Node at capacity: it takes {} job{} at once and has {}. Try again when one ends.", most,
                                  most == 1 ? "" : "s", busy));
    }
    const auto decision = cyxwiz::EvaluateJobAdmission(GatherAdmissionFacts(config, in_use));
    return decision.accepted ? Refusal{} : Refusal{decision.failure, decision.reason};
}

std::string JobExecutionServiceImpl::StartAssignedJob(const cyxwiz::protocol::JobConfig& config) {
    CleanupStaleJobs();
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    if (const auto refusal = RefusalNow(config, "", Moment::Accept)) return refusal.Text();
    if (!job_executor_ || !job_executor_->ExecuteJobAsync(config)) return "This job already runs on this node.";
    return {};
}

grpc::Status JobExecutionServiceImpl::SendJob(
    grpc::ServerContext* context,
    const cyxwiz::protocol::SendJobRequest* request,
    cyxwiz::protocol::SendJobResponse* response) {

    spdlog::info("========================================");
    spdlog::info("[P2P WORKFLOW] STEP 3b: Received job config from Engine!");
    spdlog::info("  Job ID: {}", request->job_id());
    spdlog::info("  Dataset URI: {}", request->config().dataset_uri());
    spdlog::info("  Inline Dataset Size: {} bytes", request->initial_dataset().size());
    spdlog::info("  Epochs: {}, Batch Size: {}", request->config().epochs(), request->config().batch_size());
    spdlog::info("========================================");

    // Verify connection is authenticated
    ConnectionInfo connection;
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        auto it = connections_.find(context->peer());
        if (it == connections_.end() || !it->second.is_authenticated) {
            spdlog::warn("SendJob rejected: connection not found or not authenticated (peer={})", context->peer());
            response->set_status(cyxwiz::protocol::STATUS_ERROR);
            response->set_accepted(false);
            response->set_rejection_reason("Not authenticated - connection expired or not found. Please reconnect to node.");
            response->mutable_error()->set_code(401);
            response->mutable_error()->set_message("Not authenticated");
            return grpc::Status::OK;
        }
        connection = it->second;
    }

    // Cleanup any stale jobs before checking capacity
    // This handles the case where an Engine disconnected after SendJob but before StreamTrainingMetrics
    CleanupStaleJobs();

    const auto refuse = [&](const std::string& refusal) {
        spdlog::warn("SendJob refused job {}: {}", request->job_id(), refusal);
        response->set_status(cyxwiz::protocol::STATUS_ERROR);
        response->set_accepted(false);
        response->set_rejection_reason(refusal);
        response->mutable_error()->set_message(refusal);
        return grpc::Status::OK;
    };
    Refusal refusal;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        refusal = RefusalNow(request->config(), connection.reservation_id, Moment::Accept);
    }
    if (refusal) return refuse(refusal.Text());

    // Create job session
    auto session = std::make_shared<JobSession>();
    session->job_id = request->job_id();
    session->engine_address = context->peer();
    session->job_config = request->config();
    session->is_running = false;
    session->is_paused = false;
    session->should_stop = false;

    // HOTEL ROOM MODEL: the reservation and its end come from the Central
    // Server's token, not from the Engine (TOFIX118 gap 2).
    session->reservation_id = connection.reservation_id;
    session->reservation_start = std::chrono::steady_clock::now();
    session->reservation_expires = connection.reservation_expires;
    session->engine_connected = true;
    spdlog::info("[HOTEL ROOM] Reservation {}: {}s left", session->reservation_id,
                 connection.reservation_expires - UnixNow());

    // Save dataset if provided inline
    std::string saved_dataset;
    if (!request->initial_dataset().empty()) {
        saved_dataset = SaveDatasetToFile(request->job_id(), request->initial_dataset());
        if (saved_dataset.empty()) {
            response->set_status(cyxwiz::protocol::STATUS_ERROR);
            response->set_accepted(false);
            response->set_rejection_reason("Failed to save dataset");
            return grpc::Status::OK;
        }
        session->job_config.set_dataset_uri("file://" + saved_dataset);
    } else if (!request->dataset_uri().empty()) {
        session->job_config.set_dataset_uri(request->dataset_uri());
    }

    // The job takes its place. Asked again here: another job may have taken the
    // last one since the first look.
    std::shared_ptr<JobSession> replaced;
    std::string replaced_run;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        refusal = RefusalNow(request->config(), connection.reservation_id, Moment::Accept);
        if (!refusal) {
            std::erase_if(reservations_, [](const auto& entry) { return entry.second.expired(); });
            auto& latest = reservations_[session->reservation_id];
            replaced = latest.lock();
            if (replaced) {
                // Its Engine lost the connection or left. What the reservation
                // has done and its extended end go on with the new session.
                replaced->replaced = true;
                if (!replaced->waiting_for_new_job) replaced_run = replaced->job_config.job_id();
                session->earlier = replaced;
                session->earlier_runs = replaced->earlier_runs;
                session->earlier_runs.push_back(replaced->job_config.job_id());
                session->jobs_completed_in_reservation = replaced->jobs_completed_in_reservation.load();
                session->reservation_expires =
                    std::max(session->reservation_expires.load(), replaced->reservation_expires.load());
                const auto listed = active_jobs_.find(replaced->job_id);
                if (listed != active_jobs_.end() && listed->second == replaced) active_jobs_.erase(listed);
            }
            latest = session;
            active_jobs_[request->job_id()] = std::move(session);
        }
    }
    if (refusal) {
        std::error_code ec;
        if (!saved_dataset.empty()) std::filesystem::remove(saved_dataset, ec);
        return refuse(refusal.Text());
    }
    auto* state_manager = cyxwiz::servernode::core::BackendManager::Instance().GetStateManager();
    if (replaced) {
        // That run stops where the new one can go on from, and that stream ends
        // without ending the reservation.
        {
            std::lock_guard<std::mutex> lock(replaced->end_mutex);
            if (replaced->stream_context) replaced->stream_context->TryCancel();
        }
        replaced->end_cv.notify_all();
        {
            std::lock_guard<std::mutex> lock(replaced->dataset_fetcher_mutex);
            if (replaced->dataset_fetcher) replaced->dataset_fetcher->Cancel();
            if (replaced->cloud_fetcher) replaced->cloud_fetcher->Cancel();
        }
        if (job_executor_ && !replaced_run.empty()) job_executor_->StopJobWithCheckpoint(replaced_run);
        if (state_manager && replaced->job_id != request->job_id()) state_manager->RemoveJob(replaced->job_id);
    }

    // Update StateManager so GUI can see this job
    if (state_manager) {
        cyxwiz::servernode::core::JobState job_state;
        job_state.id = request->job_id();
        job_state.type = "Training";
        job_state.client_id = context->peer();
        job_state.progress = 0.0f;
        job_state.current_epoch = 0;
        job_state.total_epochs = request->config().epochs();
        job_state.is_running = false;  // Not started yet
        job_state.is_paused = false;
        job_state.start_time = std::chrono::system_clock::now();
        state_manager->UpdateJob(job_state);
        spdlog::info("Added job {} to StateManager for GUI display", request->job_id());
    }

    // Log node state change to BUSY
    spdlog::info("========================================");
    spdlog::info("[NODE STATE] Node is now BUSY");
    spdlog::info("  Job ID: {}", request->job_id());
    spdlog::info("  Engine: {}", context->peer());
    spdlog::info("  Duration: {} epochs", request->config().epochs());
    spdlog::info("========================================");

    // The Central Server marked this node busy when it issued the
    // reservation; job outcomes reach it through the NodeClient
    // (ReportJobCompleteFromNode, authenticated). TOFIX118 gap 7.

    // Build response
    response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
    response->set_accepted(true);
    response->set_estimated_start_time(
        std::chrono::system_clock::now().time_since_epoch().count() + 5000); // 5 seconds

    spdlog::info("Job {} accepted for execution", request->job_id());
    return grpc::Status::OK;
}

grpc::Status JobExecutionServiceImpl::StreamTrainingMetrics(
    grpc::ServerContext* context,
    grpc::ServerReaderWriter<cyxwiz::protocol::TrainingUpdate,
                            cyxwiz::protocol::TrainingCommand>* stream) {

    // Get job_id from metadata (preferred) or from connection lookup (fallback)
    std::string job_id;

    // First, try to get job_id from metadata (x-job-id header)
    auto metadata = context->client_metadata();
    auto job_id_it = metadata.find("x-job-id");
    if (job_id_it != metadata.end()) {
        job_id = std::string(job_id_it->second.data(), job_id_it->second.size());
        spdlog::info("StreamTrainingMetrics: Got job_id from metadata: {}", job_id);
    } else {
        // Fallback: try connection lookup by peer address
        std::lock_guard<std::mutex> lock(connections_mutex_);
        auto it = connections_.find(context->peer());
        if (it != connections_.end()) {
            job_id = it->second.job_id;
            spdlog::info("StreamTrainingMetrics: Got job_id from connection: {}", job_id);
        }
    }

    if (job_id.empty()) {
        spdlog::error("StreamTrainingMetrics: No job_id found in metadata or connection (peer={})", context->peer());
        return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "Not connected - no job_id");
    }

    std::shared_ptr<JobSession> session;
    std::string engine_address;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(job_id);
        if (it == active_jobs_.end()) {
            spdlog::error("StreamTrainingMetrics: Job {} not in active_jobs_ (size={})", job_id, active_jobs_.size());
            // Cleanup any stale jobs while we're at it
            return grpc::Status(grpc::StatusCode::NOT_FOUND, "Job not found");
        }
        session = it->second;
        session->stream_started = true;  // Mark that stream has started
        engine_address = session->engine_address;
    }

    spdlog::info("========================================");
    spdlog::info("[P2P WORKFLOW] STEP 4: Bidirectional training stream started!");
    spdlog::info("  Job ID: {}", job_id);
    spdlog::info("  This stream will:");
    spdlog::info("    - Send training progress updates to Engine");
    spdlog::info("    - Receive commands (pause/resume/stop) from Engine");
    spdlog::info("    - Request data batches from Engine (if remote dataset)");
    spdlog::info("========================================");

    // SendJob ends this stream when the job is sent again
    struct OpenStream {
        JobSession& session;
        ~OpenStream() {
            {
                std::lock_guard<std::mutex> lock(session.end_mutex);
                session.stream_context = nullptr;
            }
            session.end_cv.notify_all();
        }
    } open_stream{*session};
    {
        std::lock_guard<std::mutex> lock(session->end_mutex);
        if (session->replaced) return grpc::Status(grpc::StatusCode::ABORTED, "The job was sent again");
        session->stream_context = context;
    }

    // Mutex to protect stream writes (gRPC streams are not thread-safe)
    auto stream_mutex = std::make_shared<std::mutex>();
    auto write_update = [stream, stream_mutex](const cyxwiz::protocol::TrainingUpdate& update) -> bool {
        std::lock_guard<std::mutex> lock(*stream_mutex);
        return stream->Write(update);
    };
    const auto cancel_fetch = [session] {
        std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
        if (session->dataset_fetcher) session->dataset_fetcher->Cancel();
        if (session->cloud_fetcher) session->cloud_fetcher->Cancel();
    };

    // Why a job ends before its last epoch when nobody pressed Stop: after a
    // node's stop the reservation goes on, so the Engine must not ask for a new one.
    const auto end_code = [this] {
        return cyxwiz::TrainingFailureCode(node_stops_ ? cyxwiz::TrainingFailureKind::Cancelled
                                                       : cyxwiz::TrainingFailureKind::ReservationEnded);
    };

    // Flags for reservation-based multi-job flow
    std::atomic<bool> reservation_ended{false};
    std::atomic<bool> new_job_received{false};
    std::atomic<bool> engine_disconnected{false};
    std::mutex new_job_mutex;
    std::condition_variable new_job_cv;
    bool stop_next = false;  // a Stop for the job in pending_job_config; guarded by new_job_mutex
    cyxwiz::protocol::JobConfig pending_job_config;

    // The reservation's end (TOFIX118 gap 6): woken by an extension or by the
    // stream ending.
    std::mutex deadline_mutex;
    std::condition_variable deadline_cv;
    std::atomic<bool> stream_done{false};
    std::atomic<bool> expiry_reported{false};  // a job's completion told the Engine

    // Command thread runs for entire reservation, handles all commands
    std::thread command_thread([&, job_id, session]() {
        cyxwiz::protocol::TrainingCommand command;
        while (stream->Read(&command)) {
            if (command.has_pause()) {
                session->is_paused = command.pause();
                // The executor holds training between batches (TOFIX118 P4d).
                if (job_executor_) {
                    if (command.pause()) {
                        job_executor_->PauseJob(session->job_config.job_id());
                    } else {
                        job_executor_->ResumeJob(session->job_config.job_id());
                    }
                }
                spdlog::info("Job {} {}", job_id, command.pause() ? "paused" : "resumed");
            } else if (command.has_stop()) {
                {
                    // After the next job was sent, it is that one's too, also
                    // while the node still ends the one before
                    std::lock_guard<std::mutex> lock(new_job_mutex);
                    session->should_stop = true;
                    stop_next = new_job_received;
                }
                cancel_fetch();
                // Not before it runs: a run of this id may still be the earlier
                // one, which keeps its checkpoint. Its start looks at should_stop.
                if (job_executor_ && session->is_running && !session->replaced) {
                    job_executor_->CancelJob(session->job_config.job_id());
                }
                spdlog::info("Job {} stop requested", session->job_config.job_id());
                // Keep reading for new_job_config; the node ends the reservation itself
            } else if (command.has_request_checkpoint()) {
                spdlog::info("Job {} checkpoint requested", job_id);
            } else if (command.has_update_params()) {
                spdlog::info("Job {} hyperparameter update requested", job_id);
            }
            // Dataset files of a remote:// job (fetched before training)
            else if (command.has_dataset_file_chunk()) {
                std::shared_ptr<RemoteDatasetFetcher> fetcher;
                {
                    std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
                    fetcher = session->dataset_fetcher;
                }
                if (fetcher) fetcher->OnChunk(command.dataset_file_chunk());
            }
            // Handle reservation-based commands
            else if (command.has_new_job_config()) {
                spdlog::info("[RESERVATION] New job config received!");
                {
                    std::lock_guard<std::mutex> lock(new_job_mutex);
                    pending_job_config = command.new_job_config();
                    new_job_received = true;
                    stop_next = false;
                }
                new_job_cv.notify_one();
            }
            else if (command.has_reservation_extension_token()) {
                // ExtendReservation's token (TOFIX118 gap 5): same
                // reservation, this node, a later end.
                std::optional<cyxwiz::P2PAuthClaims> claims;
                if (jwt_validator_) claims = jwt_validator_->ValidateToken(command.reservation_extension_token());
                if (claims && claims->reservation_id == session->reservation_id &&
                    claims->node_id == CurrentNodeId() &&
                    claims->reservation_expires > session->reservation_expires.load()) {
                    session->reservation_expires = claims->reservation_expires;
                    deadline_cv.notify_all();
                    spdlog::info("[RESERVATION] Extended: {}s left", claims->reservation_expires - UnixNow());
                } else {
                    spdlog::warn("[RESERVATION] Extension token refused (invalid, another reservation or node, "
                                 "or not later)");
                }
            }
        }
        // No more chunks can arrive: a dataset download in progress ends now.
        session->engine_connected = false;
        cancel_fetch();

        // Stream closed - HOTEL ROOM MODEL
        if (!reservation_ended) {
            spdlog::warn("========================================");
            spdlog::warn("[HOTEL ROOM] Engine disconnected from stream");

            // Calculate time remaining in reservation
            auto now = std::chrono::steady_clock::now();
            auto remaining = std::chrono::seconds(session->reservation_expires.load() - UnixNow());

            if (remaining.count() > 0) {
                spdlog::warn("[HOTEL ROOM] Reservation has {}s remaining", remaining.count());
                spdlog::warn("[HOTEL ROOM] Waiting for timer to expire (no refund - user paid for time slot)");
                spdlog::warn("[HOTEL ROOM] Engine can reconnect with valid token before timer expires");
                spdlog::warn("========================================");

                session->engine_disconnect_time = now;

                // Wait for reservation timer to expire.
                // Tests cap this path so failed/cancelled streams cannot hang the suite
                // for the production reservation window.
#ifdef CYXWIZ_P2P_TEST_SHORT_DISCONNECT_WAIT
                const auto wait = std::min(remaining, std::chrono::seconds(1));
#else
                const auto wait = remaining;
#endif
                {
                    std::unique_lock<std::mutex> lock(session->end_mutex);
                    session->end_cv.wait_for(lock, wait, [&] { return session->replaced || node_stops_; });
                }
                spdlog::info("[HOTEL ROOM] {}. Proceeding with cleanup.",
                             session->replaced ? "The Engine is back and sent a job"
                             : node_stops_     ? "This node stops"
                                               : "Reservation timer expired");
            } else {
                spdlog::info("[HOTEL ROOM] Reservation already expired. Proceeding with cleanup.");
            }

            {
                std::lock_guard<std::mutex> lock(new_job_mutex);
                engine_disconnected = true;
            }
            new_job_cv.notify_one();
        }
    });

    // At the reservation's end, or when the node stops: a running job stops with
    // a checkpoint (its completion says which), and no new job is
    // waited for.
    std::thread deadline_thread([&, session]() {
        std::unique_lock<std::mutex> lock(deadline_mutex);
        while (!stream_done && !reservation_ended && !engine_disconnected) {
            const int64_t end = session->reservation_expires.load();
            if (UnixNow() >= end || node_stops_) {
                session->reservation_expired = true;
                break;
            }
            // A second at most, to see that the node stops
            deadline_cv.wait_until(lock, std::min(std::chrono::system_clock::time_point(std::chrono::seconds(end)),
                                                  std::chrono::system_clock::now() + std::chrono::seconds(1)));
        }
        if (!session->reservation_expired) return;
        lock.unlock();
        spdlog::warn("[RESERVATION] {}; stopping", node_stops_ ? "This node stops"
                                                               : "Reservation " + session->reservation_id + " ended");
        cancel_fetch();
        if (session->is_running && !session->replaced && job_executor_) {
            job_executor_->StopJobWithCheckpoint(session->job_config.job_id());
        }
        {
            std::lock_guard<std::mutex> job_lock(new_job_mutex);
            reservation_ended = true;
        }
        new_job_cv.notify_one();
    });

    // ========== MULTI-JOB TRAINING LOOP ==========
    // This loop runs multiple training jobs within the same reservation
    int job_number = 0;
    bool start_new_job = false;  // Flag to continue loop for new jobs
    do {
        job_number++;
        start_new_job = false;  // Reset at start of each iteration

        // Get the CURRENT job's ID (may be different from original job_id for subsequent jobs)
        std::string current_job_id = session->job_config.job_id();
        spdlog::info("[RESERVATION] Starting training job #{} within reservation (job_id: {})",
                     job_number, current_job_id);

        // Reset training state for this job
        std::atomic<bool> training_complete{false};
        std::atomic<bool> training_success{false};
        std::string training_error;
        std::mutex error_mutex;
        // Last real epoch metrics, reported on completion (never invented).
        double final_loss = 0.0;
        double final_accuracy = 0.0;
        int epochs_completed = 0;
        session->is_paused = false;

        // Progress update queue for streaming to Engine
        std::queue<cyxwiz::protocol::TrainingUpdate> update_queue;
        std::mutex queue_mutex;
        std::condition_variable queue_cv;

    // remote://: fetch the graph's dataset files from the Engine, then train
    // like a local job (TOFIX118 P2, whole-file shipping). Supplied Test
    // inputs stay on the Engine.
    cyxwiz::protocol::JobConfig run_config = session->job_config;
    std::string saved_weights_path;
    NodeJobPhases phases;  // where the job's time goes (TOFIX118 P3)
    cyxwiz::TrainingFailureKind failure = cyxwiz::TrainingFailureKind::None;  // why it failed (P4a)
    std::filesystem::path job_data_dir;
    std::shared_ptr<cyxwiz::servernode::JobExecutor::JobCallbackSlot> callbacks_set;
    bool job_ready = WaitForEarlierRuns(*session, current_job_id);
    if (!job_ready) {
        std::lock_guard<std::mutex> lock(error_mutex);
        training_error = "the job's earlier run on this node has not stopped yet; send it again";
        failure = cyxwiz::TrainingFailureKind::Internal;
    }
    if (job_ready && run_config.dataset_uri().rfind("remote://", 0) == 0) {
        job_data_dir = NodeJobDataDir(current_job_id);
        auto fetcher = std::make_shared<RemoteDatasetFetcher>(write_update, current_job_id, job_data_dir);
        auto cloud_fetcher = std::make_shared<CloudDatasetFetcher>(job_data_dir);
        {
            std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
            session->dataset_fetcher = fetcher;
            session->cloud_fetcher = cloud_fetcher;
        }
        // Whoever stopped the job before had no download to cancel yet
        if (session->should_stop || session->replaced || session->reservation_expired || !session->engine_connected) {
            cancel_fetch();
        }
        std::string fetch_error;
        const auto fetch_start = std::chrono::steady_clock::now();
        job_ready = FetchRemoteJobDatasets(*fetcher, cloud_fetcher.get(), run_config, fetch_error);
        phases.transfer_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - fetch_start).count();
        {
            std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
            session->dataset_fetcher.reset();
            session->cloud_fetcher.reset();
        }
        if (!job_ready) {
            spdlog::error("[P2P WORKFLOW] Job {} not trained: {}", current_job_id, fetch_error);
            std::lock_guard<std::mutex> lock(error_mutex);
            training_error = fetch_error;
            failure = cyxwiz::TrainingFailureKind::DataError;
        }
    }
    if (job_ready && !job_executor_) {
        job_ready = false;
        std::lock_guard<std::mutex> lock(error_mutex);
        training_error = "this node has no job executor; the job cannot train";
        failure = cyxwiz::TrainingFailureKind::Internal;
    }
    if (job_ready) {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        if (const auto refusal = RefusalNow(run_config, session->reservation_id, Moment::Start)) {
            job_ready = false;
            std::lock_guard<std::mutex> error_lock(error_mutex);
            training_error = refusal.reason;
            failure = refusal.kind;
        }
    }
    if (!job_ready) {
        training_success = false;
        training_complete = true;
    }

    if (job_ready) {
        spdlog::info("Training job {} with the shared training core", current_job_id);

        // Set up progress callback to queue updates for streaming
        // This job's own: another job may run beside it
        cyxwiz::servernode::JobExecutor::JobCallbacks job_callbacks;
        job_callbacks.progress =
            [&, current_job_id](const std::string&, double progress, const cyxwiz::servernode::TrainingMetrics& metrics) {
                {
                    // Reported on completion: the last completed epoch's real values.
                    std::lock_guard<std::mutex> lock(error_mutex);
                    final_loss = metrics.loss;
                    final_accuracy = metrics.accuracy;
                    epochs_completed = metrics.current_epoch;
                }

                cyxwiz::protocol::TrainingUpdate update;
                update.set_job_id(current_job_id);
                update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());

                auto* prog = update.mutable_progress();
                // The epoch in progress (a batch report comes before its epoch
                // completes); epochs_completed above stays the last finished one.
                prog->set_current_epoch(std::max(metrics.running_epoch, metrics.current_epoch));
                prog->set_total_epochs(metrics.total_epochs);
                prog->set_progress_percentage(progress);
                // Live position, rate and ETA (TOFIX118 P4c).
                prog->set_current_batch(metrics.current_batch);
                prog->set_total_batches(metrics.total_batches);
                prog->set_samples_per_second(metrics.samples_per_second);
                if (metrics.eta_seconds >= 0.0) {
                    prog->set_estimated_time_remaining(static_cast<int64_t>(metrics.eta_seconds + 0.5));
                }
                (*prog->mutable_metrics())["loss"] = metrics.loss;
                if (cyxwiz::IsAccuracy(metrics.accuracy)) (*prog->mutable_metrics())["accuracy"] = metrics.accuracy;
                (*prog->mutable_metrics())["learning_rate"] = metrics.learning_rate;
                prog->set_elapsed_time(metrics.time_elapsed_ms / 1000);  // Convert to seconds

                // Add GPU and memory usage
                auto* metrics_collector = cyxwiz::servernode::core::BackendManager::Instance().GetMetricsCollector();
                if (metrics_collector) {
                    auto sys_metrics = metrics_collector->GetCurrentMetrics();
                    // gpu_usage is already in 0-1 range from MetricsCollector
                    float gpu_pct = sys_metrics.gpu_usage;
                    float mem_pct = sys_metrics.vram_total_bytes > 0 ?
                        static_cast<float>(sys_metrics.vram_used_bytes) / sys_metrics.vram_total_bytes : 0.0f;

                    spdlog::debug("JobExecutor: GPU metrics - gpu_usage={:.4f}, vram_used={}, vram_total={}, mem_pct={:.4f}",
                                  gpu_pct, sys_metrics.vram_used_bytes, sys_metrics.vram_total_bytes, mem_pct);

                    prog->set_gpu_usage(gpu_pct);
                    prog->set_memory_usage(mem_pct);
                } else {
                    spdlog::warn("JobExecutor: MetricsCollector is null!");
                }

                // Add custom metrics
                for (const auto& [key, value] : metrics.custom_metrics) {
                    (*prog->mutable_metrics())[key] = value;
                }

                // Update StateManager for GUI
                auto* sm = cyxwiz::servernode::core::BackendManager::Instance().GetStateManager();
                if (sm) {
                    cyxwiz::servernode::core::JobState job_state;
                    job_state.id = current_job_id;
                    job_state.type = "Training";
                    job_state.progress = static_cast<float>(progress);
                    job_state.current_epoch = metrics.current_epoch;
                    job_state.total_epochs = metrics.total_epochs;
                    job_state.loss = metrics.loss;
                    job_state.accuracy = metrics.accuracy;
                    job_state.learning_rate = metrics.learning_rate;
                    job_state.time_elapsed_ms = metrics.time_elapsed_ms;
                    job_state.is_running = true;
                    job_state.is_paused = false;
                    sm->UpdateJob(job_state);
                }

                // Queue update for streaming
                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    update_queue.push(std::move(update));
                }
                queue_cv.notify_one();
            };

        // Resume checkpoints (TOFIX118 P4e-3): tell the Engine each one the
        // node wrote. The weights stay on the node (resume, and the final
        // download); the update names the checkpoint and its model hash.
        job_callbacks.checkpoint =
            [&, current_job_id](const std::string&, const std::string& checkpoint, int epoch, int next_batch) {
                cyxwiz::protocol::TrainingUpdate update;
                update.set_job_id(current_job_id);
                update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());
                auto* ckpt = update.mutable_checkpoint();
                ckpt->set_epoch(epoch);
                ckpt->set_compression_type("none");
                ckpt->set_weights_size(0);
                std::string digest;
                std::string hash_error;
                if (cyxwiz::Sha256File(std::filesystem::path(checkpoint) / "model" / "parameters.bin", digest,
                                       hash_error)) {
                    ckpt->set_checkpoint_hash(digest);
                }
                (*ckpt->mutable_metrics_at_checkpoint())["next_batch"] = next_batch;
                std::lock_guard<std::mutex> lock(queue_mutex);
                update_queue.push(std::move(update));
                queue_cv.notify_one();
            };

        // Set up completion callback
        job_callbacks.completion =
            [&, current_job_id](const std::string&, bool success, const std::string& error_msg) {
                // Save the weights now: the executor drops the job's model
                // right after this callback.
                const auto run_timing = job_executor_->GetJobRunTiming(current_job_id);
                if (success || session->should_stop || session->reservation_expired) {
                    const auto save_start = std::chrono::steady_clock::now();
                    const std::string path = SavePartialModel(current_job_id);
                    std::lock_guard<std::mutex> lock(error_mutex);
                    saved_weights_path = path;
                    phases.save_seconds =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - save_start).count();
                }
                const auto run_failure = job_executor_->GetJobFailure(current_job_id);
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (run_timing) phases.run = *run_timing;
                    failure = run_failure;
                }

                training_success = success;
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    training_error = error_msg;
                }
                training_complete = true;
                queue_cv.notify_one();

                spdlog::info("Job {} training completed: success={}", current_job_id, success);
            };

        // Start real training
        session->is_running = true;
        session->waiting_for_new_job = false;
        if (session->reservation_expired) {
            // The reservation ended while the dataset was arriving (gap 6).
            std::lock_guard<std::mutex> lock(error_mutex);
            failure = cyxwiz::TrainingFailureKind::ReservationEnded;
            training_complete = true;
        } else {
            callbacks_set = job_executor_->SetJobCallbacks(current_job_id, std::move(job_callbacks));
            if (!job_executor_->ExecuteJobAsync(run_config)) {
                std::lock_guard<std::mutex> lock(error_mutex);
                training_error = "the node could not start the job";
                failure = cyxwiz::TrainingFailureKind::Internal;
                training_complete = true;
            } else if (session->should_stop) {
                // Whoever wanted it stopped asked before it ran
                job_executor_->CancelJob(current_job_id);
            } else if (session->replaced || session->reservation_expired) {
                job_executor_->StopJobWithCheckpoint(current_job_id);
            }
        }
    }

    // Stream updates to Engine
    while (!training_complete || !update_queue.empty()) {
        std::unique_lock<std::mutex> lock(queue_mutex);

        // Wait for updates or completion
        queue_cv.wait_for(lock, std::chrono::milliseconds(500), [&]() {
            return !update_queue.empty() || training_complete;
        });

        // Send all queued updates
        while (!update_queue.empty()) {
            auto update = std::move(update_queue.front());
            update_queue.pop();
            lock.unlock();

            bool write_success;
            {
                std::lock_guard<std::mutex> stream_lock(*stream_mutex);
                write_success = stream->Write(update);
            }
            if (!write_success) {
                spdlog::warn("Failed to write training update, Engine disconnected");
                session->should_stop = true;

                cancel_fetch();
                // Its Engine may come back and go on from here. Sent again: a run
                // of this id may be the new session's by now.
                if (job_executor_ && !session->replaced) {
                    job_executor_->StopJobWithCheckpoint(current_job_id);
                }

                training_success = false;
                {
                    std::lock_guard<std::mutex> err_lock(error_mutex);
                    training_error = "Engine disconnected - stream write failed";
                }
                training_complete = true;
                break;
            }

            lock.lock();
        }
    }
    // The callbacks use this job's variables above, and the job may still run
    if (job_executor_) job_executor_->ClearJobCallbacks(current_job_id, callbacks_set);
    if (session->replaced) break;  // the new session reports the job

    // Send completion message
    {
        spdlog::info("========================================");
        spdlog::info("[P2P WORKFLOW] STEP 6: Training complete! Sending results to Engine...");
        spdlog::info("  Job ID: {}", current_job_id);
        spdlog::info("  Success: {}", training_success ? "YES" : "NO");
        spdlog::info("  Stopped by user: {}", session->should_stop ? "YES" : "NO");
        spdlog::info("========================================");

        cyxwiz::protocol::TrainingUpdate complete_update;
        complete_update.set_job_id(current_job_id);
        complete_update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());

        // Where the time went and what ran it, on every completion.
        cyxwiz::protocol::JobTiming timing;
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            phases.wall_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - session->created_at).count();
            timing = MakeJobTiming(phases);
        }
        cyxwiz::protocol::EnvironmentFingerprint environment;
        FillEnvironmentFingerprint(cyxwiz::DetectMachineCapability().environment, &environment);
        session->last_job_timing = timing;
        session->last_job_environment = environment;
        const auto attach = [&](cyxwiz::protocol::TrainingComplete* complete) {
            *complete->mutable_timing() = timing;
            *complete->mutable_environment() = environment;
            complete->set_total_training_time(static_cast<int64_t>(timing.train_seconds()));
        };

        if (training_success) {
            // Normal completion - training ran to completion
            auto* complete = complete_update.mutable_complete();
            complete->set_success(true);
            attach(complete);

            // Final metrics are the last completed epoch's real values.
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                (*complete->mutable_final_metrics())["loss"] = final_loss;
                if (cyxwiz::IsAccuracy(final_accuracy)) (*complete->mutable_final_metrics())["accuracy"] = final_accuracy;
                complete->set_total_epochs_completed(epochs_completed);
            }

            // Only advertise weights that were actually written (tofix118 P4
            // owns saving weights of streamed jobs).
            std::string weights_path;
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                weights_path = saved_weights_path;
            }
            if (!weights_path.empty()) {
                session->final_weights_path = weights_path;
                complete->set_weights_location(weights_path);
                std::lock_guard<std::mutex> lock(completed_models_mutex_);
                completed_model_paths_[current_job_id] = weights_path;
            } else {
                spdlog::warn("[P2P WORKFLOW] No trained weights were saved for job {}; none advertised",
                             current_job_id);
            }
        } else if (session->reservation_expired) {
            // The reservation ran out (TOFIX118 gap 6): the job stopped with a
            // checkpoint; the Engine offers a resume in a new reservation.
            auto* error = complete_update.mutable_error();
            error->set_error_code(end_code());
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                error->set_error_message(std::string(node_stops_ ? "The node was stopped" : "The reservation ended") +
                                         "; training stopped during epoch " +
                                         std::to_string(epochs_completed + 1) +
                                         ". The node kept this job's checkpoints for a resume.");
            }
            error->set_recoverable(false);
            expiry_reported = true;
        } else if (session->should_stop) {
            // User-initiated stop - send COMPLETE with success=false (NOT an error)
            // This allows the Engine to continue with new training within the reservation
            auto* complete = complete_update.mutable_complete();
            complete->set_success(false);  // Indicates incomplete training
            attach(complete);

            // Provide partial metrics if available
            (*complete->mutable_final_metrics())["stopped_by_user"] = 1.0;
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                complete->set_total_epochs_completed(epochs_completed);
            }

            // Save partial model and provide download location
            std::string partial_model_path;
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                partial_model_path = saved_weights_path;
            }
            if (!partial_model_path.empty()) {
                session->final_weights_path = partial_model_path;
                complete->set_weights_location(partial_model_path);

                // Store for download after job cleanup
                {
                    std::lock_guard<std::mutex> lock(completed_models_mutex_);
                    completed_model_paths_[current_job_id] = partial_model_path;
                }
                spdlog::info("[TRAINING] Partial model saved: {}", partial_model_path);
            }
            spdlog::info("[TRAINING] Stopped by user - ready for new training within reservation");
        } else {
            // Actual error during training - send ERROR message
            auto* error = complete_update.mutable_error();
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                // The category the shared runner (or this service) found;
                // an uncategorized failure is an internal one.
                error->set_error_code(cyxwiz::TrainingFailureCode(
                    failure == cyxwiz::TrainingFailureKind::None ? cyxwiz::TrainingFailureKind::Internal : failure));
                error->set_error_message(training_error);
            }
            // Errors are recoverable within the reservation - user can try again
            error->set_recoverable(true);
        }

        {
            std::lock_guard<std::mutex> stream_lock(*stream_mutex);
            stream->Write(complete_update);
        }
    }

    // ========== POST-TRAINING: WAIT FOR NEXT ACTION ==========
    spdlog::info("[RESERVATION] Job #{} training finished. Waiting for next action...", job_number);

    // Report job completion for reputation (NOT payment)
    ReportJobComplete(*session, current_job_id, training_success);

    if (!job_data_dir.empty()) {
        if (job_executor_) job_executor_->WaitUntilEnded(current_job_id, std::chrono::minutes(1));
        std::error_code remove_error;
        std::filesystem::remove_all(job_data_dir, remove_error);
    }
    if (session->replaced) break;

    // Reset session state for potential new job. The node's list shows a
    // reservation under its first job's id.
    if (auto* sm = cyxwiz::servernode::core::BackendManager::Instance().GetStateManager(); sm && current_job_id != job_id) {
        sm->RemoveJob(current_job_id);
    }
    ResetJobSession(session.get());

    // Send "ready for new job" message to Engine
    {
        cyxwiz::protocol::TrainingUpdate ready_update;
        ready_update.set_job_id(current_job_id);
        ready_update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());
        auto* status_msg = ready_update.mutable_log();
        status_msg->set_level(cyxwiz::protocol::LogMessage::INFO);
        status_msg->set_source("ServerNode");
        status_msg->set_message("Training complete. Ready for new job or reservation end.");

        std::lock_guard<std::mutex> stream_lock(*stream_mutex);
        stream->Write(ready_update);
    }

    // Wait for new job config OR reservation end (handled by command_thread)
    spdlog::info("Waiting for new job config or reservation end from Engine...");

    // Keep waiting until we get a valid job or reservation ends
    while (!reservation_ended && !engine_disconnected) {
        std::unique_lock<std::mutex> lock(new_job_mutex);
        new_job_cv.wait(lock, [&]() {
            return new_job_received || reservation_ended || engine_disconnected;
        });

        if (reservation_ended || engine_disconnected) {
            break;  // Exit wait loop
        }

        if (new_job_received) {
            new_job_received = false;

            // ========== VALIDATION ==========
            // Minimum epochs; then what every job is checked for: the owner may
            // have turned jobs off, or lend less, since the last one. Accepted,
            // the job has its place and memory from here on.
            Refusal refusal;
            bool taken_over = false;
            if (pending_job_config.epochs() < MIN_EPOCHS_PER_JOB) {
                refusal = {cyxwiz::TrainingFailureKind::Refused,
                           "Minimum epochs required: " + std::to_string(MIN_EPOCHS_PER_JOB)};
            } else {
                std::lock_guard<std::mutex> jobs_lock(jobs_mutex_);  // other jobs' admission reads the session
                taken_over = session->replaced;
                if (!taken_over) refusal = RefusalNow(pending_job_config, session->reservation_id, Moment::Accept);
                if (!taken_over && !refusal) {
                    session->job_config = pending_job_config;
                    session->waiting_for_new_job = false;
                    session->should_stop = stop_next;
                }
            }
            if (taken_over) break;
            if (refusal) {
                spdlog::warn("[RESERVATION] Next job {} refused: {}", pending_job_config.job_id(), refusal.reason);
                cyxwiz::protocol::TrainingUpdate reject_update;
                reject_update.set_job_id(pending_job_config.job_id());
                auto* err = reject_update.mutable_error();
                err->set_error_code(cyxwiz::TrainingFailureCode(refusal.kind));
                err->set_error_message(refusal.reason);
                err->set_recoverable(true);  // the reservation goes on
                std::lock_guard<std::mutex> stream_lock(*stream_mutex);
                stream->Write(reject_update);
                continue;
            }

            // Valid job - start training (no max limit - user paid for time)
            spdlog::info("========================================");
            spdlog::info("[RESERVATION] New job config received! Will start training...");
            spdlog::info("  Job #{} within reservation", job_number + 1);
            spdlog::info("  Epochs: {}", pending_job_config.epochs());
            spdlog::info("  Batch Size: {}", pending_job_config.batch_size());
            spdlog::info("========================================");

            start_new_job = true;
            break;  // Exit wait loop to start training
        }
    }

    // If starting new job, send acknowledgement and prepare data loaders
    if (start_new_job) {
        // Send acknowledgement using the NEW job's ID (now in session->job_config)
        {
            cyxwiz::protocol::TrainingUpdate ack_update;
            ack_update.set_job_id(session->job_config.job_id());
            ack_update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());
            auto* log = ack_update.mutable_log();
            log->set_level(cyxwiz::protocol::LogMessage::INFO);
            log->set_source("ServerNode");
            log->set_message("Starting new training job...");

            std::lock_guard<std::mutex> stream_lock(*stream_mutex);
            stream->Write(ack_update);
        }

    }

    // Continue loop if we received a new job, exit if reservation ended or disconnected
    } while (start_new_job);

    // ========== CLEANUP: RESERVATION ENDED ==========
    spdlog::info("========================================");
    spdlog::info("[RESERVATION] Reservation ending - cleanup starting");
    spdlog::info("  Job ID: {}", job_id);
    spdlog::info("  Reservation ID: {}", session->reservation_id);
    spdlog::info("  Engine disconnected: {}", engine_disconnected ? "YES" : "NO");
    spdlog::info("  Reservation timer ended: {}", reservation_ended ? "YES" : "NO");
    spdlog::info("========================================");

    {
        std::lock_guard<std::mutex> lock(deadline_mutex);
        stream_done = true;
    }
    deadline_cv.notify_all();
    if (deadline_thread.joinable()) {
        deadline_thread.join();
    }
    if (session->reservation_expired) {
        // Tell an idle Engine why the stream ends, then close it: the
        // command thread is blocked reading the Engine.
        if (!expiry_reported) {
            cyxwiz::protocol::TrainingUpdate ended;
            ended.set_job_id(session->job_config.job_id());
            ended.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());
            auto* error = ended.mutable_error();
            error->set_error_code(end_code());
            error->set_error_message(node_stops_ ? "The node was stopped." : "The reservation ended.");
            error->set_recoverable(false);
            {
                std::lock_guard<std::mutex> stream_lock(*stream_mutex);
                stream->Write(ended);
            }
        }
        context->TryCancel();
    }

    session->should_stop = true;
    if (command_thread.joinable()) {
        command_thread.join();
    }
    session->is_running = false;
    bool replaced = false;
    {
        // From here on nothing takes this session over: its reservation ends with it
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        replaced = session->replaced;
        if (!replaced) reservations_.erase(session->reservation_id);
    }
    if (replaced) {
        spdlog::info("Job {} was sent again; its earlier stream has ended", job_id);
        return grpc::Status(grpc::StatusCode::ABORTED, "The job was sent again");
    }

    if (node_stops_) {
        // The reservation is not over: the central server ends it at its time
        CleanupJob(job_id, session.get());
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "The node was stopped");
    }

    // Report reservation end and trigger payment
    const std::string reservation_id = session->reservation_id;
    int jobs_completed = session->jobs_completed_in_reservation.load();
    if (engine_disconnected) {
        spdlog::warn("[ENGINE DISCONNECT] Engine disconnected from P2P stream.");
        spdlog::warn("  Payment will still be released to node (no refund - user paid for time slot).");
    }

    spdlog::info("[CENTRAL SERVER] Reporting reservation end to Central Server...");
    spdlog::info("  This will mark node as FREE and release payment");
    ReportReservationEnd(reservation_id, jobs_completed);

    // Final cleanup - removes job from StateManager so GUI shows node as idle
    spdlog::info("[CLEANUP] Removing job from active tracking...");
    CleanupJob(job_id, session.get());

    // Also cleanup any other jobs from this Engine that might be orphaned
    // (e.g., if Engine submitted multiple jobs but only streamed one)
    if (!engine_address.empty()) {
        CleanupJobsFromEngine(engine_address, true);
    }

    // Cleanup any stale jobs from other engines that never started streaming
    CleanupStaleJobs();

    spdlog::info("========================================");
    spdlog::info("[RESERVATION COMPLETE]");
    spdlog::info("  Reservation: {}", reservation_id);
    spdlog::info("  Jobs completed: {}", jobs_completed);
    spdlog::info("  Node status: FREE (ready for new reservations)");
    spdlog::info("========================================");
    return grpc::Status::OK;
}

grpc::Status JobExecutionServiceImpl::DownloadWeights(
    grpc::ServerContext* /*context*/,
    const cyxwiz::protocol::DownloadRequest* request,
    grpc::ServerWriter<cyxwiz::protocol::WeightsChunk>* writer) {

    spdlog::info("Weights download requested for job {}", request->job_id());

    std::string weights_path;

    // First try to find active job session
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(request->job_id());
        if (it != active_jobs_.end()) {
            weights_path = it->second->final_weights_path;
        }
    }

    // If not in active jobs, check completed models
    if (weights_path.empty()) {
        std::lock_guard<std::mutex> lock(completed_models_mutex_);
        auto it = completed_model_paths_.find(request->job_id());
        if (it != completed_model_paths_.end()) {
            weights_path = it->second;
            spdlog::info("Found completed model for job {}: {}", request->job_id(), weights_path);
        }
    }

    if (weights_path.empty()) {
        spdlog::error("Job not found and no completed model available: {}", request->job_id());
        return grpc::Status(grpc::StatusCode::NOT_FOUND, "Job not found");
    }

    // Try to read actual weights file
    std::ifstream file(weights_path, std::ios::binary | std::ios::ate);
    size_t total_size = 0;

    if (file.is_open()) {
        total_size = file.tellg();
        file.seekg(0, std::ios::beg);
        spdlog::info("Reading weights file: {} ({} bytes)", weights_path, total_size);
    } else {
        // Fail closed (tofix118 P1): never stream placeholder bytes as weights.
        spdlog::error("Weights file not found for job {}: {}", request->job_id(), weights_path);
        return grpc::Status(grpc::StatusCode::NOT_FOUND, "Weights file not found: " + weights_path);
    }

    const size_t chunk_size = request->chunk_size() > 0 ?
                             request->chunk_size() : 1024 * 1024; // 1MB default

    std::vector<char> buffer(chunk_size);
    size_t offset = request->offset();

    while (offset < total_size) {
        size_t current_chunk = std::min(chunk_size, total_size - offset);

        file.read(buffer.data(), current_chunk);
        current_chunk = file.gcount();
        if (current_chunk == 0) break;

        cyxwiz::protocol::WeightsChunk chunk;
        chunk.set_data(buffer.data(), current_chunk);
        chunk.set_offset(offset);
        chunk.set_total_size(total_size);
        chunk.set_is_last_chunk(offset + current_chunk >= total_size);
        chunk.set_checksum("chunk_checksum_" + std::to_string(offset));

        if (!writer->Write(chunk)) {
            spdlog::warn("Failed to write weights chunk, client may have disconnected");
            break;
        }

        offset += current_chunk;
    }

    if (file.is_open()) {
        file.close();
    }

    spdlog::info("Weights download completed for job {}, {} bytes sent",
                request->job_id(), offset);
    return grpc::Status::OK;
}

// ========== Helper Methods ==========

int64_t JobExecutionServiceImpl::UnixNow() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string JobExecutionServiceImpl::CurrentNodeId() const {
    return node_client_ ? node_client_->GetNodeId() : node_id_;
}

std::optional<cyxwiz::P2PAuthClaims> JobExecutionServiceImpl::VerifyAuthToken(const std::string& token,
                                                                              const std::string& job_id) {
    if (token.empty()) {
        spdlog::warn("Empty auth token for job {}", job_id);
        return std::nullopt;
    }

    // If no validator configured, reject all tokens (secure default)
    if (!jwt_validator_) {
        spdlog::error("P2P JWT validator not configured - rejecting token");
        return std::nullopt;
    }

    // Validate JWT token: signature, expiration, job_id, node_id
    return jwt_validator_->ValidateForJob(token, job_id, CurrentNodeId());
}

void JobExecutionServiceImpl::CleanupJob(const std::string& job_id, const JobSession* only) {
    spdlog::info("Cleaning up job {}...", job_id);

    // Find and stop the job session
    std::shared_ptr<JobSession> session;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(job_id);
        // The job was sent again: its new session goes on
        if (it != active_jobs_.end() && it->second.get() != only) return;
        if (it != active_jobs_.end()) {
            session = std::move(it->second);
            active_jobs_.erase(it);
        }
    }

    if (session) {
        // Stop a dataset download in progress
        {
            std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
            if (session->dataset_fetcher) session->dataset_fetcher->Cancel();
            if (session->cloud_fetcher) session->cloud_fetcher->Cancel();
        }

        // Mark job as stopped
        session->should_stop = true;
        session->is_running = false;
        session->is_paused = false;

        // Wake up any waiting threads
        session->pause_cv.notify_all();
    }

    // Remove job from StateManager - Engine disconnected, no job should be shown
    auto* state_manager = cyxwiz::servernode::core::BackendManager::Instance().GetStateManager();
    if (state_manager) {
        state_manager->RemoveJob(job_id);
        spdlog::info("[STATE] Removed job {} from StateManager - Engine disconnected, node is FREE", job_id);
    }

    // Data an earlier stream fetched for a job that came again and never started
    if (session && !session->stream_started) {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& run : session->earlier_runs) {
            std::error_code ec;
            if (!job_executor_ || job_executor_->WaitUntilEnded(run, std::chrono::milliseconds(0))) {
                std::filesystem::remove_all(NodeJobDataDir(run), ec);
            }
        }
    }

    spdlog::info("========================================");
    spdlog::info("[NODE STATE] Node is now FREE");
    spdlog::info("  Previous job: {}", job_id);
    spdlog::info("  Ready for new reservations");
    spdlog::info("========================================");

    // Remove connection tracking
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        // Find and remove connection by job_id
        for (auto it = connections_.begin(); it != connections_.end(); ) {
            if (it->second.job_id == job_id) {
                it = connections_.erase(it);
            } else {
                ++it;
            }
        }
    }

    spdlog::info("Job {} cleanup complete. Server Node ready for new jobs.", job_id);
}

void JobExecutionServiceImpl::CleanupJobsFromEngine(const std::string& engine_address, bool only_never_streamed) {
    spdlog::info("[CLEANUP] Cleaning up all jobs from engine: {}", engine_address);

    std::vector<std::shared_ptr<JobSession>> jobs_to_cleanup;

    // Find all jobs from this engine
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& [job_id, session] : active_jobs_) {
            if (session->engine_address == engine_address && !(only_never_streamed && session->stream_started)) {
                jobs_to_cleanup.push_back(session);
            }
        }
    }

    // Cleanup each job
    for (const auto& session : jobs_to_cleanup) {
        spdlog::info("[CLEANUP] Removing orphaned job {} from engine {}", session->job_id, engine_address);
        CleanupJob(session->job_id, session.get());
    }

    if (!jobs_to_cleanup.empty()) {
        spdlog::info("[CLEANUP] Cleaned up {} jobs from engine {}", jobs_to_cleanup.size(), engine_address);
    }
}

void JobExecutionServiceImpl::CleanupStaleJobs() {
    // Cleanup jobs that were created but never started training (stream never connected)
    // Stale threshold: 60 seconds without StreamTrainingMetrics being called
    static constexpr auto STALE_THRESHOLD = std::chrono::seconds(60);

    auto now = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<JobSession>> stale_jobs;

    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& [job_id, session] : active_jobs_) {
            // Job is stale if:
            // 1. Stream hasn't started (Engine never called StreamTrainingMetrics)
            // 2. Job is not running
            // 3. Created more than STALE_THRESHOLD ago
            if (!session->stream_started && !session->is_running) {
                auto age = now - session->created_at;
                if (age > STALE_THRESHOLD) {
                    stale_jobs.push_back(session);
                    spdlog::warn("[STALE] Job {} is stale (age: {}s, stream never started)",
                                job_id, std::chrono::duration_cast<std::chrono::seconds>(age).count());
                }
            }
        }
    }

    // Cleanup stale jobs
    for (const auto& session : stale_jobs) {
        spdlog::info("[CLEANUP] Removing stale job {} (Engine never started stream)", session->job_id);
        CleanupJob(session->job_id, session.get());
    }

    if (!stale_jobs.empty()) {
        spdlog::info("[CLEANUP] Cleaned up {} stale jobs", stale_jobs.size());
    }
}

// ========== Reservation-Based Job Management ==========

void JobExecutionServiceImpl::ResetJobSession(JobSession* session) {
    if (!session) return;

    spdlog::info("Resetting job session for reservation {}, ready for new job",
                 session->reservation_id);

    // Reset training state but keep reservation info
    session->is_running = false;
    session->should_stop = false;
    session->is_paused = false;
    session->paused_at_epoch = 0;
    session->paused_at_batch = 0;

    // A dataset download belongs to one job
    {
        std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
        if (session->dataset_fetcher) session->dataset_fetcher->Cancel();
        if (session->cloud_fetcher) session->cloud_fetcher->Cancel();
        session->dataset_fetcher.reset();
        session->cloud_fetcher.reset();
    }

    // Clear paths
    session->final_weights_path.clear();
    session->checkpoint_path.clear();

    // Increment jobs completed counter
    session->jobs_completed_in_reservation++;

    // Mark as waiting for new job
    session->waiting_for_new_job = true;

    // Update StateManager to show node as idle within reservation
    auto* state_manager = cyxwiz::servernode::core::BackendManager::Instance().GetStateManager();
    if (state_manager) {
        cyxwiz::servernode::core::JobState job_state;
        job_state.id = session->job_id;
        job_state.type = "Idle (Reservation Active)";
        job_state.is_running = false;
        job_state.progress = 0.0f;
        state_manager->UpdateJob(job_state);
    }

    spdlog::info("Job session reset. Jobs completed in reservation: {}",
                 session->jobs_completed_in_reservation.load());
}

void JobExecutionServiceImpl::ReportJobComplete(const JobSession& session, const std::string& job_id, bool success) {
    // Report job completion to Central Server for REPUTATION ONLY (no payment)
    // Payment is released only when reservation expires

    spdlog::info("Reporting job {} completion to Central Server (reputation update only)",
                 job_id);

    const std::map<std::string, double> final_metrics;
    const int64_t training_time_seconds = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - session.reservation_start).count();

    // Call Central Server via NodeClient
    if (node_client_) {
        bool reported = node_client_->ReportJobCompleteFromNode(
            session.reservation_id,
            job_id,
            success,
            "",  // model_hash - TODO: compute hash of trained model
            final_metrics,
            training_time_seconds,
            session.completed_epochs.load(),
            &session.last_job_timing,
            &session.last_job_environment
        );

        if (reported) {
            spdlog::info("[REPUTATION] Job {} completion reported successfully", job_id);
        } else {
            spdlog::warn("[REPUTATION] Failed to report job {} completion to Central Server", job_id);
        }
    } else {
        spdlog::warn("[REPUTATION] NodeClient not set, cannot report to Central Server");
        // Fallback logging
        if (success) {
            spdlog::info("[REPUTATION] Job {} completed successfully. +1.0 reputation (local only)",
                         job_id);
        } else {
            spdlog::warn("[REPUTATION] Job {} failed. No reputation change.",
                         job_id);
        }
    }
}

void JobExecutionServiceImpl::ReportReservationEnd(const std::string& reservation_id,
                                                    int jobs_completed) {
    // Report reservation end to Central Server - THIS triggers:
    // 1. Payment release (90% node, 10% platform)
    // 2. Node marked as FREE in Central Server's node registry

    spdlog::info("========================================");
    spdlog::info("[CENTRAL SERVER NOTIFICATION]");
    spdlog::info("  Action: ReportReservationEndFromNode");
    spdlog::info("  Reservation ID: {}", reservation_id);
    spdlog::info("  Node ID: {}", CurrentNodeId());
    spdlog::info("  Jobs completed: {}", jobs_completed);
    spdlog::info("  node_available: true (move to FREE list)");
    spdlog::info("  Expected Central Server actions:");
    spdlog::info("    1. Release payment (90% node, 10% platform)");
    spdlog::info("    2. Move node from BUSY list to FREE list");
    spdlog::info("    3. Allow node to accept new reservations");
    spdlog::info("========================================");

    // Calculate total compute time (approximate from first job start)
    int64_t total_compute_time = 0;
    // TODO: Track actual compute time across all jobs in reservation

    // Call Central Server via NodeClient
    if (node_client_) {
        spdlog::info("[CENTRAL SERVER] Sending ReportReservationEndFromNode RPC...");
        bool reported = node_client_->ReportReservationEndFromNode(
            reservation_id,
            jobs_completed,
            total_compute_time,
            true  // node_available - we're ready for new reservations
        );

        if (reported) {
            spdlog::info("[CENTRAL SERVER] SUCCESS - Node {} is now FREE on Central Server", CurrentNodeId());
            spdlog::info("  Node can now accept new reservations from Engines");
        } else {
            spdlog::error("[CENTRAL SERVER] FAILED to report reservation end!");
            spdlog::error("  Node may still be marked as BUSY on Central Server");
            spdlog::error("  This is a critical error - manual intervention may be needed");
        }
    } else {
        spdlog::error("[CENTRAL SERVER] NodeClient not set!");
        spdlog::error("  Cannot notify Central Server that reservation ended");
        spdlog::error("  Node will remain BUSY on Central Server indefinitely!");
        spdlog::error("  Payment will NOT be released!");
    }
}

std::string JobExecutionServiceImpl::SaveDatasetToFile(const std::string& job_id,
                                                       const std::string& dataset_data) {
    try {
        fs::path dataset_dir = fs::temp_directory_path() / "cyxwiz_datasets";
        fs::create_directories(dataset_dir);

        fs::path dataset_path = dataset_dir / (job_id + ".data");

        std::ofstream file(dataset_path, std::ios::binary);
        if (!file) {
            spdlog::error("Failed to create dataset file for job {}", job_id);
            return "";
        }

        file.write(dataset_data.data(), dataset_data.size());
        file.close();

        spdlog::info("Dataset saved to {} ({} bytes)",
                    dataset_path.string(), dataset_data.size());
        return dataset_path.string();
    } catch (const std::exception& e) {
        spdlog::error("Failed to save dataset for job {}: {}", job_id, e.what());
        return "";
    }
}

// ========== Checkpoint Helpers ==========

std::string JobExecutionServiceImpl::SaveCheckpoint(const std::string& job_id,
                                                     int epoch, int batch) {
    try {
        fs::path checkpoint_dir = fs::temp_directory_path() / "cyxwiz_checkpoints" / job_id;
        fs::create_directories(checkpoint_dir);

        auto timestamp = std::chrono::system_clock::now().time_since_epoch().count();
        std::string checkpoint_name = "checkpoint_e" + std::to_string(epoch) +
                                      "_b" + std::to_string(batch) +
                                      "_" + std::to_string(timestamp) + ".ckpt";
        fs::path checkpoint_path = checkpoint_dir / checkpoint_name;

        // Get model weights from job executor if available
        if (job_executor_) {
            auto weights = job_executor_->GetCurrentWeights(job_id);
            if (!weights.empty()) {
                std::ofstream file(checkpoint_path, std::ios::binary);
                if (file) {
                    file.write(weights.data(), weights.size());
                    file.close();
                    spdlog::info("Checkpoint saved: {} ({} bytes)",
                                checkpoint_path.string(), weights.size());
                    return checkpoint_path.string();
                }
            }
        }

        // Fail closed (tofix118 P1): no weights means no checkpoint; never
        // write a placeholder file and report it as saved.
        spdlog::error("Checkpoint for job {} not saved: no model weights are available", job_id);
        return "";
    } catch (const std::exception& e) {
        spdlog::error("Failed to save checkpoint for job {}: {}", job_id, e.what());
        return "";
    }
}

bool JobExecutionServiceImpl::LoadCheckpoint(const std::string& job_id,
                                              const std::string& checkpoint_path) {
    try {
        if (!fs::exists(checkpoint_path)) {
            spdlog::error("Checkpoint not found: {}", checkpoint_path);
            return false;
        }

        std::ifstream file(checkpoint_path, std::ios::binary);
        if (!file) {
            spdlog::error("Failed to open checkpoint: {}", checkpoint_path);
            return false;
        }

        // Read checkpoint data
        std::vector<char> data((std::istreambuf_iterator<char>(file)),
                               std::istreambuf_iterator<char>());
        file.close();

        // Load weights into job executor if available
        if (job_executor_ && !data.empty()) {
            if (job_executor_->LoadWeights(job_id, data)) {
                spdlog::info("Checkpoint loaded: {} ({} bytes)",
                            checkpoint_path, data.size());
                return true;
            }
        }

        spdlog::info("Checkpoint file read: {} ({} bytes)", checkpoint_path, data.size());
        return true;
    } catch (const std::exception& e) {
        spdlog::error("Failed to load checkpoint for job {}: {}", job_id, e.what());
        return false;
    }
}

std::string JobExecutionServiceImpl::SavePartialModel(const std::string& job_id) {
    try {
        fs::path models_dir = fs::temp_directory_path() / "cyxwiz_models" / job_id;
        fs::create_directories(models_dir);

        auto timestamp = std::chrono::system_clock::now().time_since_epoch().count();
        std::string model_name = "partial_model_" + std::to_string(timestamp) + ".weights";
        fs::path model_path = models_dir / model_name;

        // Get model weights from job executor if available
        if (job_executor_) {
            auto weights = job_executor_->GetCurrentWeights(job_id);
            if (!weights.empty()) {
                std::ofstream file(model_path, std::ios::binary);
                if (file) {
                    file.write(weights.data(), weights.size());
                    file.close();
                    spdlog::info("Partial model saved: {} ({} bytes)",
                                model_path.string(), weights.size());
                    return model_path.string();
                }
            }
        }

        spdlog::warn("No weights available for partial model save");
        return "";
    } catch (const std::exception& e) {
        spdlog::error("Failed to save partial model for job {}: {}", job_id, e.what());
        return "";
    }
}

// ========== P2P Training Control RPCs ==========

grpc::Status JobExecutionServiceImpl::PauseTraining(
    grpc::ServerContext* /*context*/,
    const cyxwiz::protocol::PauseTrainingRequest* request,
    cyxwiz::protocol::PauseTrainingResponse* response) {

    spdlog::info("PauseTraining requested for job {}", request->job_id());

    // Find job session
    std::shared_ptr<JobSession> session;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(request->job_id());
        if (it == active_jobs_.end()) {
            response->set_success(false);
            response->set_message("Job not found: " + request->job_id());
            return grpc::Status(grpc::StatusCode::NOT_FOUND, "Job not found");
        }
        session = it->second;
    }

    // Check if job is running
    if (!session->is_running) {
        response->set_success(false);
        response->set_message("Job is not running");
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "Job not running");
    }

    // Check if already paused
    if (session->is_paused) {
        response->set_success(true);
        response->set_message("Job is already paused");
        response->set_checkpoint_path(session->checkpoint_path);
        response->set_current_epoch(session->paused_at_epoch);
        response->set_current_batch(session->paused_at_batch);
        return grpc::Status::OK;
    }

    // Get current training state
    int current_epoch = 0;
    int current_batch = 0;
    {
        std::lock_guard<std::mutex> lock(session->metrics_mutex);
        current_epoch = session->latest_progress.current_epoch();
        current_batch = session->latest_progress.current_batch();
    }

    // Set pause flag - training loop should check this and pause
    session->is_paused = true;
    session->paused_at_epoch = current_epoch;
    session->paused_at_batch = current_batch;

    // Signal job executor to pause (if available)
    if (job_executor_) {
        job_executor_->PauseJob(request->job_id());
    }

    // Save checkpoint
    std::string checkpoint_path = SaveCheckpoint(request->job_id(), current_epoch, current_batch);
    session->checkpoint_path = checkpoint_path;

    // Build response
    response->set_success(true);
    response->set_checkpoint_path(checkpoint_path);
    response->set_current_epoch(current_epoch);
    response->set_current_batch(current_batch);
    response->set_message("Training paused at epoch " + std::to_string(current_epoch) +
                          ", batch " + std::to_string(current_batch));

    spdlog::info("Training paused for job {} at epoch {}, batch {}",
                request->job_id(), current_epoch, current_batch);
    return grpc::Status::OK;
}

grpc::Status JobExecutionServiceImpl::ResumeTraining(
    grpc::ServerContext* /*context*/,
    const cyxwiz::protocol::ResumeTrainingRequest* request,
    cyxwiz::protocol::ResumeTrainingResponse* response) {

    spdlog::info("ResumeTraining requested for job {}", request->job_id());

    // Find job session
    std::shared_ptr<JobSession> session;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(request->job_id());
        if (it == active_jobs_.end()) {
            response->set_success(false);
            response->set_message("Job not found: " + request->job_id());
            return grpc::Status(grpc::StatusCode::NOT_FOUND, "Job not found");
        }
        session = it->second;
    }

    // Check if job is paused
    if (!session->is_paused) {
        response->set_success(false);
        response->set_message("Job is not paused");
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "Job not paused");
    }

    // Determine checkpoint to resume from
    std::string checkpoint_path = request->checkpoint_path();
    if (checkpoint_path.empty()) {
        checkpoint_path = session->checkpoint_path;  // Use last saved checkpoint
    }

    // Load checkpoint if specified and exists
    if (!checkpoint_path.empty() && fs::exists(checkpoint_path)) {
        LoadCheckpoint(request->job_id(), checkpoint_path);
    }

    // Get paused state
    int resumed_epoch = session->paused_at_epoch;
    int resumed_batch = session->paused_at_batch;

    // Clear pause flag - training loop should resume
    session->is_paused = false;

    // Signal job executor to resume (if available)
    if (job_executor_) {
        job_executor_->ResumeJob(request->job_id());
    }

    // Notify waiting threads
    {
        std::lock_guard<std::mutex> lock(session->pause_mutex);
        session->pause_cv.notify_all();
    }

    // Build response
    response->set_success(true);
    response->set_resumed_epoch(resumed_epoch);
    response->set_resumed_batch(resumed_batch);
    response->set_message("Training resumed from epoch " + std::to_string(resumed_epoch) +
                          ", batch " + std::to_string(resumed_batch));

    spdlog::info("Training resumed for job {} from epoch {}, batch {}",
                request->job_id(), resumed_epoch, resumed_batch);
    return grpc::Status::OK;
}

grpc::Status JobExecutionServiceImpl::CancelTraining(
    grpc::ServerContext* /*context*/,
    const cyxwiz::protocol::CancelTrainingRequest* request,
    cyxwiz::protocol::CancelTrainingResponse* response) {

    spdlog::info("CancelTraining requested for job {}", request->job_id());
    if (!request->reason().empty()) {
        spdlog::info("Cancel reason: {}", request->reason());
    }

    // Find job session
    std::shared_ptr<JobSession> session;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(request->job_id());
        if (it == active_jobs_.end()) {
            response->set_success(false);
            response->set_message("Job not found: " + request->job_id());
            return grpc::Status(grpc::StatusCode::NOT_FOUND, "Job not found");
        }
        session = it->second;
    }

    // Get current training state
    int epochs_completed = 0;
    {
        std::lock_guard<std::mutex> lock(session->metrics_mutex);
        epochs_completed = session->latest_progress.current_epoch();
    }
    session->completed_epochs = epochs_completed;

    // Save partial model if requested
    std::string partial_model_path;
    bool partial_saved = false;
    if (request->save_partial_model() && session->is_running) {
        partial_model_path = SavePartialModel(request->job_id());
        partial_saved = !partial_model_path.empty();
    }

    // Set stop flag - training loop should exit
    session->should_stop = true;
    session->is_running = false;
    session->is_paused = false;

    // Signal job executor to stop (if available)
    if (job_executor_) {
        job_executor_->StopJob(request->job_id());
    }

    // Notify any waiting threads
    {
        std::lock_guard<std::mutex> lock(session->pause_mutex);
        session->pause_cv.notify_all();
    }

    // Build response
    response->set_success(true);
    response->set_epochs_completed(epochs_completed);
    response->set_partial_model_saved(partial_saved);
    response->set_partial_model_path(partial_model_path);
    response->set_message("Training cancelled after " + std::to_string(epochs_completed) +
                          " epochs" + (partial_saved ? ", partial model saved" : ""));

    spdlog::info("Training cancelled for job {}, {} epochs completed, partial_saved={}",
                request->job_id(), epochs_completed, partial_saved);
    return grpc::Status::OK;
}

} // namespace server_node
} // namespace cyxwiz
