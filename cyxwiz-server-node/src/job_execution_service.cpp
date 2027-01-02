#include "job_execution_service.h"
#include "node_group_state.h"
#include "job_limits.h"
#include "core/grpc_listen.h"
#include "node_data_dir.h"
#include "node_job_timing.h"
#include "node_job_route.h"
#include "core/execution_device_preferences.h"
#include "core/path_text.h"
#include "core/route_qualification_snapshot.h"
#include "core/run_measure.h"
#include "job_executor.h"
#include "node_client.h"
#include "remote_dataset_fetcher.h"
#include "cloud_dataset_fetcher.h"
#include "core/backend_manager.h"
#include "core/node_jobs.h"
#include "core/lent_devices.h"
#include "core/metrics_collector.h"
#include <spdlog/spdlog.h>
#include <grpcpp/create_channel.h>
#include <algorithm>
#include <chrono>
#include <thread>
#include <fstream>
#include <filesystem>
#include <queue>
#include <set>
#include <string_view>
#include <condition_variable>
#include "node.grpc.pb.h"

namespace cyxwiz {
namespace server_node {

namespace fs = std::filesystem;
using cyxwiz::servernode::FillEnvironmentFingerprint;
using cyxwiz::servernode::MakeJobTiming;
using cyxwiz::servernode::NodeJobCheckpointDir;
using cyxwiz::servernode::NodeJobDataDir;
using cyxwiz::servernode::NodeJobModelDir;
using cyxwiz::servernode::NodeJobPhases;
using cyxwiz::servernode::DeleteOfJob;
using cyxwiz::servernode::UseJobCheckpoints;

namespace {

// What the port for Engines takes at most. The largest message of an Engine is a graph, or 1 MB
// of a dataset; each open stream holds a thread.
constexpr int kLargestMessage = 16 * 1024 * 1024;
constexpr std::size_t kMemoryOfThePort = 512 * 1024 * 1024;
constexpr int kThreadsOfThePort = 64;

// What somebody sent, for the log: short, and on one line.
std::string LogText(const std::string& text) {
    std::string shown = text.substr(0, 128);
    for (char& c : shown) {
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) c = '?';
    }
    return text.size() > shown.size() ? shown + "..." : shown;
}

}  // namespace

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
    const std::string& node_id) {
    job_executor_ = executor;
    central_server_address_ = central_server_address;
    node_id_ = node_id;
}

bool JobExecutionServiceImpl::StartServer(const std::string& listen_address, const std::function<void()>& before_jobs) {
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

        // Anybody who reaches this port can send to it, and a message is in memory before its
        // ticket can be looked at: none may be larger than a graph is, and all together take no more
        // than this of the computer's memory and threads. What is over it is turned away.
        builder.SetMaxReceiveMessageSize(kLargestMessage);
        builder.SetResourceQuota(grpc::ResourceQuota("jobs").Resize(kMemoryOfThePort).SetMaxThreads(kThreadsOfThePort));

        {
            std::lock_guard<std::mutex> no_job_yet(jobs_mutex_);
            server_ = builder.BuildAndStart();
            if (server_ && before_jobs) before_jobs();
        }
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

    const auto claims = tickets_.ValidateForJob(request->auth_token(), request->job_id(), CurrentNodeId());
    if (!claims) {
        spdlog::warn("Nobody gets in from {} without a valid ticket", context->peer());
        response->set_status(cyxwiz::protocol::STATUS_ERROR);
        response->mutable_error()->set_code(401);
        response->mutable_error()->set_message("Invalid or expired auth token");
        return grpc::Status::OK;
    }

    spdlog::info("========================================");
    spdlog::info("[P2P WORKFLOW] STEP 3: Engine connecting to Server Node!");
    spdlog::info("  Job ID: {}", request->job_id());
    spdlog::info("  Engine Version: {}", LogText(request->engine_version()));
    spdlog::info("  Peer Address: {}", context->peer());
    spdlog::info("========================================");

    // Store connection info
    ConnectionInfo conn_info;
    conn_info.job_id = request->job_id();
    conn_info.auth_token = request->auth_token();
    conn_info.engine_address = context->peer();
    conn_info.connected_at = std::chrono::system_clock::now().time_since_epoch().count();
    conn_info.is_authenticated = true;
    conn_info.reservation_id = claims->reservation_id;
    conn_info.reservation_expires = claims->reservation_expires;
    conn_info.reserved_at = claims->iat;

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
    spdlog::info("[P2P WORKFLOW] Engine {} disconnects: {}", peer,
                 request->reason().empty() ? "no reason given" : LogText(request->reason()));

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

// Windows words its errors in the code page, and a message's text has to be UTF-8.
std::string MessageText(const std::string& text) {
    return cyxwiz::IsUtf8(text) ? text : cyxwiz::PathText(cyxwiz::PathFromText(text));
}

// False when it is still being read
bool DeleteModel(const fs::path& model) {
    std::error_code ec;
    fs::remove(model, ec);
    if (ec) return false;
    fs::remove(model.parent_path(), ec);  // only an empty one goes
    return true;
}

}  // namespace

// The route jobs will train on (NodeJobRoute), whether it is verified, and the
// memory the owner lends of its device, less the `in_use` other jobs need.
cyxwiz::AdmissionFacts JobExecutionServiceImpl::GatherAdmissionFacts(
    const cyxwiz::protocol::JobConfig& config, std::uint64_t in_use) const {
    cyxwiz::AdmissionFacts facts;
    const auto route = cyxwiz::servernode::NodeJobRoute().value_or(
        cyxwiz::ProcessDeviceSelection{cyxwiz::DeviceType::CPU, 0});
    const auto [type, device_id] = std::pair{route.type, route.device_id};
    facts.route = cyxwiz::ExecutionDeviceSelectionBackendName(type) + ":" + std::to_string(device_id);
    facts.route_verified = cyxwiz::servernode::JobRouteVerified(route);
    facts.job_memory = MemoryOf(config);
    const auto whole = cyxwiz::servernode::core::NodeDeviceBytes(type, device_id);
    const auto room = cyxwiz::servernode::core::RoomOn(type, device_id, in_use);
    // 0 says "not known" here, so a device with nothing left counts as one byte
    facts.device_memory = room.lent == 0 ? 0 : std::max<std::uint64_t>(room.Free(), 1);
    if (room.jobs > 0) {
        facts.memory_note = " free for jobs, beside the ones it has";
    } else if (room.models > 0) {
        facts.memory_note = " free for jobs, beside what its owner uses";
    } else if (room.lent < whole) {
        facts.memory_note = " lent by its owner";
    }
    return facts;
}

std::int64_t JobExecutionServiceImpl::ReservedUntil(bool wait) const {
    std::int64_t until = 0;
    HoldJobs(wait, [&](const cyxwiz::servernode::core::JobsNow& jobs) { until = jobs.reserved_until; });
    return until;
}

void JobExecutionServiceImpl::HoldJobs(
    bool wait, const std::function<void(const cyxwiz::servernode::core::JobsNow&)>& look) const {
    std::unique_lock<std::mutex> lock(jobs_mutex_, std::defer_lock);
    if (wait) {
        lock.lock();
    } else if (!lock.try_lock()) {
        return look({jobs_bytes_, jobs_count_, reserved_until_});
    }
    std::int64_t until = 0;
    for (const auto& [id, latest] : reservations_) {
        const auto session = latest.lock();
        if (session) until = std::max(until, session->reservation_expires.load());
    }
    reserved_until_ = until;
    const auto jobs = Jobs(Moment::Accept, {}, {});
    jobs_bytes_ = jobs.bytes;
    jobs_count_ = jobs.with_memory;
    look({jobs.bytes, jobs.with_memory, until});
}

JobExecutionServiceImpl::JobsHere JobExecutionServiceImpl::Jobs(Moment moment, const std::string& but,
                                                                const std::string& but_job) const {
    JobsHere here;
    std::set<std::string> streamed;  // runs that belong to a session
    for (const auto& [reservation, latest] : reservations_) {
        const auto session = latest.lock();
        if (!session) continue;
        streamed.insert(session->job_config.job_id());
        streamed.insert(session->earlier_runs.begin(), session->earlier_runs.end());
        if (!but.empty() && reservation == but) continue;
        ++here.busy;
        if (moment == Moment::Accept ? !session->waiting_for_new_job : session->is_running.load()) {
            here.bytes += MemoryOf(session->job_config);
            ++here.with_memory;
        }
    }
    // Jobs the central server assigned run without a session
    if (job_executor_) {
        for (const auto& [id, memory] : job_executor_->ActiveJobMemory()) {
            if ((!but_job.empty() && id == but_job) || streamed.count(id)) continue;
            ++here.busy;
            here.bytes += memory;
            ++here.with_memory;
        }
    }
    return here;
}

bool JobExecutionServiceImpl::WaitForEarlierRuns(JobSession& session, const std::string& job_id) {
    // What was told to stop may first write the checkpoint of a large model
    const auto until = std::chrono::steady_clock::now() + (job_executor_ ? job_executor_->LongestStop() : std::chrono::minutes(1));
    const auto wait = [&](const auto& ended_within) {
        while (!ended_within(std::chrono::milliseconds(200))) {
            if (std::chrono::steady_clock::now() >= until || session.should_stop || session.replaced ||
                session.reservation_expired || !session.engine_connected) {
                return false;
            }
        }
        return true;
    };
    const auto wait_for_run = [&](const std::string& run) {
        return !job_executor_ || wait([&](auto limit) { return job_executor_->WaitUntilEnded(run, limit); });
    };
    std::shared_ptr<JobSession> earlier;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        earlier = std::move(session.earlier);
    }
    while (earlier) {
        const bool ended = wait([&](auto limit) {
            std::unique_lock<std::mutex> lock(earlier->end_mutex);
            return earlier->end_cv.wait_for(lock, limit, [&] { return earlier->stream_context == nullptr; });
        });
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        if (!ended) {
            session.earlier = std::move(earlier);  // the next try waits for it too
            return false;
        }
        earlier = std::shared_ptr<JobSession>(std::move(earlier->earlier));
    }
    if (!wait_for_run(job_id)) return false;

    std::vector<std::string> runs;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        runs = session.earlier_runs;
    }
    for (const auto& run : runs) {
        if (!wait_for_run(run)) return false;
        if (run != job_id) DeleteOfJob(NodeJobDataDir(run));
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
                                                                     Moment moment, std::int64_t reserved_at) const {
    const auto refuse = [](std::string reason) {
        return Refusal{cyxwiz::TrainingFailureKind::Refused, std::move(reason)};
    };
    const bool accepting = moment == Moment::Accept;
    const auto& limits = cyxwiz::servernode::JobLimits();
    if (accepting) {
        const auto known = reservations_.find(reservation_id);
        const bool has_its_place = known != reservations_.end() && !known->second.expired();
        if (node_stops_) return refuse(cyxwiz::servernode::kNodeStopsRefusal);
        if (cyxwiz::servernode::NodeInGroup().load()) return refuse(cyxwiz::servernode::kNodeInGroupRefusal);
        if (!limits.takes_jobs) return refuse(cyxwiz::servernode::kNodeTakesNoJobsRefusal);
        if (limits.checking_devices) return refuse(cyxwiz::servernode::kNodeChecksDevicesRefusal);
        if (const auto since = limits.offline_since.load(); since > 0) {
            // The server's clock wrote the one, this machine's the other
            if (!has_its_place && (reserved_at == 0 || reserved_at > since + kClocksApart)) {
                return refuse(cyxwiz::servernode::kNodeOfflineRefusal);
            }
        }
        if (const auto problem = cyxwiz::servernode::core::LentProblem(); !problem.empty()) {
            return refuse("This node cannot train now: " + problem);
        }
        if (const auto problem = cyxwiz::servernode::core::JobProgramProblem().why; !problem.empty()) {
            return refuse("This node cannot train now: " + problem + ".");
        }
        // What fills the disk can be this reservation's own data, which goes with its earlier job
        if (const auto problem = has_its_place ? "" : cyxwiz::servernode::DiskProblem(); !problem.empty()) {
            return refuse("This node cannot train now: " + problem + ".");
        }
        if (config.job_id().size() > 128) return refuse("The job's id is longer than 128 characters.");
        // Anything else would name a file of this computer
        if (config.dataset_uri().rfind("remote://", 0) != 0) {
            return refuse("This node trains only on data that the Engine sends, not on files of its own computer.");
        }
    }

    for (const auto& [reservation, latest] : reservations_) {
        const auto session = latest.lock();
        if (!accepting || !session || reservation == reservation_id) continue;
        if (session->job_id == config.job_id() || session->job_config.job_id() == config.job_id()) {
            return refuse("This job still runs here in another reservation. Try again when it has ended.");
        }
    }
    const auto here = Jobs(moment, reservation_id, config.job_id());
    const auto most = static_cast<std::size_t>(limits.max_concurrent_jobs.load());
    if (accepting && here.busy >= most) {
        return refuse(fmt::format("Node at capacity: it takes {} job{} at once and has {}. Try again when one ends.", most,
                                  most == 1 ? "" : "s", here.busy));
    }
    const auto decision = cyxwiz::EvaluateJobAdmission(GatherAdmissionFacts(config, here.bytes));
    return decision.accepted ? Refusal{} : Refusal{decision.failure, decision.reason};
}

// What a job says it needs is its sender's word, and the jobs beside it and the owner's models
// rely on it. So the job's program counts once it has compiled the graph, before the model
// takes any memory, and the node decides.
cyxwiz::AdmissionDecision JobExecutionServiceImpl::CountMemory(JobSession& session, const std::string& job_id,
                                                                std::uint64_t bytes) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    if (session.job_config.job_id() != job_id || bytes <= MemoryOf(session.job_config)) return {};
    auto counted = session.job_config;
    counted.set_estimated_memory(static_cast<std::int64_t>(std::min<std::uint64_t>(bytes, INT64_MAX)));
    const auto here = Jobs(Moment::Start, session.reservation_id, job_id);
    const auto decision = cyxwiz::EvaluateJobAdmission(GatherAdmissionFacts(counted, here.bytes));
    if (!decision.accepted) return decision;
    spdlog::info("Job {} counts with {} MB instead of the {} MB it was sent with", job_id, bytes >> 20,
                 MemoryOf(session.job_config) >> 20);
    session.job_config.set_estimated_memory(counted.estimated_memory());
    return {};
}

cyxwiz::servernode::StopReason JobExecutionServiceImpl::WhyStopped(const JobSession& session) const {
    using Kind = cyxwiz::TrainingFailureKind;
    if (session.replaced) return {Kind::Cancelled, "Its Engine sent it again, or another one in its place."};
    if (session.stopped_by_owner) return {Kind::Cancelled, "It was stopped on this node."};
    if (session.reservation_expired) {
        if (node_stops_) return {Kind::Cancelled, "The node was stopped."};
        return {Kind::ReservationEnded, "The reservation ended."};
    }
    if (!session.engine_connected) return {Kind::Cancelled, "The connection to its Engine was lost."};
    if (session.should_stop) return {Kind::Cancelled, "Its Engine stopped it."};
    return {};
}

cyxwiz::protocol::JobEnd WhoseFailure(cyxwiz::TrainingFailureKind failure, bool ran) {
    using Kind = cyxwiz::TrainingFailureKind;
    // What the job said it needs fitted when the node took it: out of memory
    // before it ran, its owner lends less now; while it ran, it needs more.
    const bool too_large = failure == Kind::OutOfMemory && ran;
    // Crashed: its program had the device, and was at work on the graph and the data
    return failure == Kind::Refused || failure == Kind::DataError || failure == Kind::Crashed || too_large
               ? cyxwiz::protocol::JOB_END_JOB_AT_FAULT
               : cyxwiz::protocol::JOB_END_NODE_AT_FAULT;
}

cyxwiz::protocol::JobEnd JobExecutionServiceImpl::HowItEnded(const JobSession& session, bool success, bool ran,
                                                             cyxwiz::TrainingFailureKind failure) const {
    if (success) return cyxwiz::protocol::JOB_END_FINISHED;
    // In WhyStopped's order. A stopped job can also carry a failure, such as
    // the download that the stop cancelled.
    if (session.stopped_by_owner) return cyxwiz::protocol::JOB_END_STOPPED_BY_OWNER;
    if (session.reservation_expired) {
        return node_stops_ ? cyxwiz::protocol::JOB_END_STOPPED_BY_OWNER : cyxwiz::protocol::JOB_END_RESERVATION_OVER;
    }
    if (!session.engine_connected || session.should_stop) return cyxwiz::protocol::JOB_END_STOPPED_BY_SENDER;
    return WhoseFailure(failure, ran);
}

bool JobExecutionServiceImpl::StopForOwner(const std::string& job_id) {
    // A job that has ended keeps its session until its results are out
    const auto listed = cyxwiz::servernode::core::JobsOfThisNode().Find(job_id);
    if (listed && cyxwiz::servernode::core::HasEnded(listed->phase)) return false;

    std::shared_ptr<JobSession> session;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& [id, candidate] : active_jobs_) {
            if (candidate->job_config.job_id() != job_id || candidate->waiting_for_new_job) continue;
            session = candidate;
            session->stopped_by_owner = true;
            session->should_stop = true;
        }
    }
    if (!session) {
        // From the central server
        return job_executor_ && job_executor_->StopJobWithCheckpoint(
                                    job_id, {cyxwiz::TrainingFailureKind::Cancelled, "It was stopped on this node."});
    }
    {
        std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
        if (session->dataset_fetcher) session->dataset_fetcher->Cancel();
        if (session->cloud_fetcher) session->cloud_fetcher->Cancel();
    }
    if (job_executor_ && session->is_running) job_executor_->StopJobWithCheckpoint(job_id, WhyStopped(*session));
    if (!session->stream_started) {
        // Its Engine has not come for it yet; when it does, the job does not start
        const auto why = WhyStopped(*session);
        cyxwiz::servernode::core::JobsOfThisNode().EndedBeforeRun(
            job_id, cyxwiz::servernode::core::JobPhase::Stopped, cyxwiz::TrainingFailureCode(why.kind), why.text);
    }
    return true;
}

namespace {

cyxwiz::servernode::core::NodeJob ListedJob(const cyxwiz::protocol::JobConfig& config, const std::string& reservation_id,
                                            const std::string& engine) {
    cyxwiz::servernode::core::NodeJob job;
    job.id = config.job_id();
    job.name = config.name();
    job.reservation = reservation_id;
    job.sender = engine;
    job.epochs = config.epochs();
    return job;
}

}  // namespace

grpc::Status JobExecutionServiceImpl::SendJob(
    grpc::ServerContext* context,
    const cyxwiz::protocol::SendJobRequest* request,
    cyxwiz::protocol::SendJobResponse* response) {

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

    spdlog::info("========================================");
    spdlog::info("[P2P WORKFLOW] STEP 3b: Received job config from Engine!");
    spdlog::info("  Job ID: {}", LogText(request->job_id()));
    spdlog::info("  Dataset URI: {}", LogText(request->config().dataset_uri()));
    spdlog::info("  Epochs: {}, Batch Size: {}", request->config().epochs(), request->config().batch_size());
    spdlog::info("========================================");

    // Cleanup any stale jobs before checking capacity
    // This handles the case where an Engine disconnected after SendJob but before StreamTrainingMetrics
    CleanupStaleJobs(Now());

    const auto refuse = [&](const Refusal& refusal) {
        spdlog::warn("SendJob refused job {}: {}", LogText(request->job_id()), refusal.Text());
        cyxwiz::servernode::core::JobsOfThisNode().AddRefused(
            ListedJob(request->config(), connection.reservation_id, context->peer()),
            cyxwiz::TrainingFailureCode(refusal.kind), refusal.reason);
        response->set_status(cyxwiz::protocol::STATUS_ERROR);
        response->set_accepted(false);
        response->set_rejection_reason(refusal.Text());
        response->mutable_error()->set_message(refusal.Text());
        return grpc::Status::OK;
    };
    auto config = request->config();
    if (!request->dataset_uri().empty()) config.set_dataset_uri(request->dataset_uri());
    Refusal refusal;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        refusal = RefusalNow(config, connection.reservation_id, Moment::Accept, connection.reserved_at);
    }
    if (refusal) return refuse(refusal);

    // Create job session
    auto session = std::make_shared<JobSession>();
    session->job_id = request->job_id();
    session->engine_address = context->peer();
    session->job_config = config;
    session->is_running = false;
    session->should_stop = false;

    // HOTEL ROOM MODEL: the reservation and its end come from the Central
    // Server's token, not from the Engine (TOFIX118 gap 2).
    session->reservation_id = connection.reservation_id;
    session->reservation_expires = connection.reservation_expires;
    session->engine_connected = true;
    spdlog::info("[HOTEL ROOM] Reservation {}: {}s left", session->reservation_id,
                 connection.reservation_expires - Now());

    // The job takes its place. Asked again here: another job may have taken the
    // last one since the first look.
    std::shared_ptr<JobSession> replaced;
    std::string replaced_run;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        refusal = RefusalNow(config, connection.reservation_id, Moment::Accept, connection.reserved_at);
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
            cyxwiz::servernode::core::JobsOfThisNode().Add(
                ListedJob(request->config(), connection.reservation_id, context->peer()));
        }
    }
    if (refusal) return refuse(refusal);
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
        if (!replaced_run.empty()) {
            const auto why = WhyStopped(*replaced);
            if (job_executor_) job_executor_->StopJobWithCheckpoint(replaced_run, why);
            if (replaced_run != request->job_id()) {
                cyxwiz::servernode::core::JobsOfThisNode().EndedBeforeRun(
                    replaced_run, cyxwiz::servernode::core::JobPhase::Stopped, cyxwiz::TrainingFailureCode(why.kind),
                    why.text);
            }
        }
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
    } else {
        // Fallback: try connection lookup by peer address
        std::lock_guard<std::mutex> lock(connections_mutex_);
        auto it = connections_.find(context->peer());
        if (it != connections_.end()) {
            job_id = it->second.job_id;
        }
    }

    if (job_id.empty()) {
        spdlog::error("StreamTrainingMetrics: No job_id found in metadata or connection (peer={})", context->peer());
        return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "Not connected - no job_id");
    }

    const std::string caller = CallersReservation(*context);
    if (caller.empty()) {
        spdlog::warn("StreamTrainingMetrics: no valid ticket (peer={})", context->peer());
        return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "No valid reservation for this node");
    }

    std::shared_ptr<JobSession> session;
    std::string engine_address;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(job_id);
        // Another reservation's job: the same answer as for none
        if (it == active_jobs_.end() || it->second->reservation_id != caller) {
            spdlog::error("StreamTrainingMetrics: Job {} not in active_jobs_ (size={})", LogText(job_id), active_jobs_.size());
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
    const auto read_commands = [&, job_id, session]() {
        cyxwiz::protocol::TrainingCommand command;
        while (stream->Read(&command)) {
            if (command.has_pause()) {
                // The executor holds training between batches (TOFIX118 P4d).
                if (job_executor_) {
                    if (command.pause()) {
                        job_executor_->PauseJob(JobOf(*session));
                    } else {
                        job_executor_->ResumeJob(JobOf(*session));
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
                const std::string stopped = JobOf(*session);
                // Not before it runs: a run of this id may still be the earlier
                // one, which keeps its checkpoint. Its start looks at should_stop.
                if (job_executor_ && session->is_running && !session->replaced) {
                    job_executor_->CancelJob(stopped, WhyStopped(*session));
                }
                spdlog::info("Job {} stop requested", stopped);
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
                if (fetcher) fetcher->OnChunk(std::move(*command.mutable_dataset_file_chunk()));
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
                claims = tickets_.ValidateToken(command.reservation_extension_token());
                if (claims && claims->reservation_id == session->reservation_id &&
                    claims->node_id == CurrentNodeId() &&
                    claims->reservation_expires > session->reservation_expires.load()) {
                    session->reservation_expires = claims->reservation_expires;
                    deadline_cv.notify_all();
                    spdlog::info("[RESERVATION] Extended: {}s left", claims->reservation_expires - Now());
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

            const auto remaining = session->reservation_expires.load() - Now();
            if (remaining > 0) {
                spdlog::warn("[HOTEL ROOM] Reservation has {}s remaining", remaining);
                spdlog::warn("[HOTEL ROOM] Waiting for timer to expire (no refund - user paid for time slot)");
                spdlog::warn("[HOTEL ROOM] Engine can reconnect with valid token before timer expires");
                spdlog::warn("========================================");
                {
                    // deadline_thread says when its time is over, by the clock on the wall:
                    // a wait for so many seconds does not count those the computer sleeps
                    std::unique_lock<std::mutex> lock(session->end_mutex);
                    session->end_cv.wait_for(lock, longest_absence_, [&] {
                        return session->replaced || session->reservation_expired || node_stops_;
                    });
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
    };

    // At the reservation's end, or when the node stops: a running job stops with
    // a checkpoint (its completion says which), and no new job is
    // waited for.
    const auto watch_deadline = [&, session]() {
        std::unique_lock<std::mutex> lock(deadline_mutex);
        while (!stream_done && !reservation_ended && !engine_disconnected) {
            if (Now() >= session->reservation_expires || node_stops_) {
                session->reservation_expired = true;
                break;
            }
            // Not longer, to see soon that the node stops: it can have 5 s in all
            deadline_cv.wait_for(lock, std::chrono::milliseconds(200));
        }
        if (!session->reservation_expired) return;
        lock.unlock();
        { std::lock_guard<std::mutex> end_lock(session->end_mutex); }
        session->end_cv.notify_all();
        spdlog::warn("[RESERVATION] {}; stopping", node_stops_ ? "This node stops"
                                                               : "Reservation " + session->reservation_id + " ended");
        cancel_fetch();
        if (session->is_running && !session->replaced && job_executor_) {
            job_executor_->StopJobWithCheckpoint(JobOf(*session), WhyStopped(*session));
        }
        {
            std::lock_guard<std::mutex> job_lock(new_job_mutex);
            reservation_ended = true;
        }
        new_job_cv.notify_one();
    };

    std::thread deadline_thread, command_thread;
    try {
        deadline_thread = std::thread(watch_deadline);
        command_thread = std::thread(read_commands);
    } catch (const std::system_error& e) {  // the system has no thread left: the Engine can send the job again
        spdlog::error("The stream of job {} could not start: {}", job_id, e.what());
        stream_done = true;
        if (deadline_thread.joinable()) deadline_thread.join();
        CleanupJob(job_id, session.get());
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "The node has no room for the job now");
    }

    // ========== MULTI-JOB TRAINING LOOP ==========
    // This loop runs multiple training jobs within the same reservation
    int job_number = 0;
    bool start_new_job = false;  // Flag to continue loop for new jobs
    try {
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
        double final_accuracy = cyxwiz::kNoAccuracy;
        int epochs_completed = 0;

        // Progress update queue for streaming to Engine
        std::queue<cyxwiz::protocol::TrainingUpdate> update_queue;
        std::mutex queue_mutex;
        std::condition_variable queue_cv;
        const auto to_engine = [&](cyxwiz::protocol::TrainingUpdate&& update) {
            std::lock_guard<std::mutex> lock(queue_mutex);
            if (update_queue.size() >= 1000) return;  // its Engine does not listen
            update_queue.push(std::move(update));
            queue_cv.notify_one();
        };

    // remote://: fetch the graph's dataset files from the Engine, then train
    // like a local job (TOFIX118 P2, whole-file shipping). Supplied Test
    // inputs stay on the Engine.
    cyxwiz::protocol::JobConfig run_config = session->job_config;
    std::filesystem::path saved_weights_path;
    NodeJobPhases phases;  // where the job's time goes (TOFIX118 P3)
    cyxwiz::TrainingFailureKind failure = cyxwiz::TrainingFailureKind::None;  // why it failed (P4a)
    std::filesystem::path job_data_dir;
    std::shared_ptr<cyxwiz::servernode::JobExecutor::JobCallbackSlot> callbacks_set;
    auto& jobs_here = cyxwiz::servernode::core::JobsOfThisNode();
    bool job_runs = false;  // the executor has it, and says how it ends
    try {
    bool job_ready = WaitForEarlierRuns(*session, current_job_id);
    if (!job_ready) {
        std::lock_guard<std::mutex> lock(error_mutex);
        training_error = "the job's earlier run on this node has not stopped yet; send it again";
        failure = cyxwiz::TrainingFailureKind::Internal;
    }
    UseJobCheckpoints(current_job_id);  // now, and again when its data has arrived
    if (job_ready && run_config.dataset_uri().rfind("remote://", 0) == 0) {
        jobs_here.LoadsData(current_job_id);
        job_data_dir = NodeJobDataDir(current_job_id);
        auto fetcher = std::make_shared<RemoteDatasetFetcher>(write_update, current_job_id, job_data_dir);
        auto cloud_fetcher = std::make_shared<CloudDatasetFetcher>(job_data_dir, cloud_gateway_);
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
        jobs_here.DataLoaded(current_job_id, phases.transfer_seconds);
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

                to_engine(std::move(update));
            };

        // Resume checkpoints (TOFIX118 P4e-3): tell the Engine each one the
        // node wrote. The weights stay on the node (resume, and the final
        // download); the update names the checkpoint and its model hash.
        job_callbacks.checkpoint =
            [&, current_job_id](const std::string&, const std::string& model_sha256, int epoch, int next_batch) {
                cyxwiz::protocol::TrainingUpdate update;
                update.set_job_id(current_job_id);
                update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());
                auto* ckpt = update.mutable_checkpoint();
                ckpt->set_epoch(epoch);
                ckpt->set_compression_type("none");
                ckpt->set_weights_size(0);
                ckpt->set_checkpoint_hash(model_sha256);
                (*ckpt->mutable_metrics_at_checkpoint())["next_batch"] = next_batch;
                to_engine(std::move(update));
            };

        job_callbacks.memory = [this, session](const std::string& job_id, std::uint64_t bytes,
                                               cyxwiz::AdmissionDecision& decision) {
            decision = CountMemory(*session, job_id, bytes);
        };

        // Before the job counts as finished: without its model it is not. Of a stopped
        // one only its Engine gets what there is, when it is the one that stopped it.
        job_callbacks.save = [&, current_job_id](const std::string&, bool finished, std::string& problem) {
            if (!finished && (!session->should_stop || session->stopped_by_owner || session->reservation_expired)) return;
            const auto save_start = std::chrono::steady_clock::now();
            const auto path = SaveModel(current_job_id, problem);
            if (!problem.empty()) {
                problem = "The training finished, but this node could not save the model: " + problem + ".";
                std::error_code ec;
                if (std::filesystem::exists(NodeJobCheckpointDir(current_job_id), ec)) {
                    problem += " It kept the job's checkpoints: sent again, the job goes on from there.";
                }
            }
            std::lock_guard<std::mutex> lock(error_mutex);
            saved_weights_path = path;
            phases.save_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - save_start).count();
        };

        // Set up completion callback
        job_callbacks.completion =
            [&, current_job_id](const std::string&, bool success, const std::string& error_msg) {
                const auto run_timing = job_executor_->GetJobRunTiming(current_job_id);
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

        // Start real training, unless whoever wanted it stopped asked before,
        // its time ended, or its Engine sent it again: under the lock that a
        // new session takes this one's place with
        {
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            job_ready = !session->should_stop && !session->reservation_expired && !session->replaced;
            if (job_ready) {
                session->is_running = true;
                session->waiting_for_new_job = false;
                callbacks_set = job_executor_->SetJobCallbacks(current_job_id, std::move(job_callbacks));
                job_runs = job_executor_->ExecuteJobAsync(run_config, session->reservation_id);
            }
        }
        if (!job_ready) {
            // Said below
        } else if (!job_runs) {
            std::lock_guard<std::mutex> lock(error_mutex);
            training_error = "the node could not start the job";
            failure = cyxwiz::TrainingFailureKind::Internal;
        } else if (session->should_stop && !session->stopped_by_owner) {
            // In the moment it started
            job_executor_->CancelJob(current_job_id, WhyStopped(*session));
        } else if (session->replaced || session->reservation_expired || session->stopped_by_owner) {
            job_executor_->StopJobWithCheckpoint(current_job_id, WhyStopped(*session));
        }
    }
    if (!job_runs) {
        training_success = false;
        training_complete = true;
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
                session->engine_connected = false;
                session->should_stop = true;

                cancel_fetch();
                // Its Engine may come back and go on from here. Sent again: a run
                // of this id may be the new session's by now.
                if (job_executor_ && !session->replaced) {
                    job_executor_->StopJobWithCheckpoint(current_job_id, WhyStopped(*session));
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
    } catch (const std::exception& e) {
        // The failure of this job, whatever it was: the node and its other jobs go on
        if (job_executor_) job_executor_->ClearJobCallbacks(current_job_id, callbacks_set);
        spdlog::error("Job {} ended by an error of the node: {}", current_job_id, e.what());
        if (job_runs) job_executor_->StopJobWithCheckpoint(current_job_id, {cyxwiz::TrainingFailureKind::Internal, e.what()});
        std::lock_guard<std::mutex> lock(error_mutex);
        training_error = e.what();
        failure = cyxwiz::TrainingFailureKind::Internal;
        training_success = false;
    }
    // The callbacks use this job's variables above, and the job may still run
    if (job_executor_) job_executor_->ClearJobCallbacks(current_job_id, callbacks_set);
    // Weights that no Engine was told of
    const auto drop_unoffered = [&] {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!saved_weights_path.empty() && saved_weights_path != session->final_weights_path) DeleteModel(saved_weights_path);
    };
    if (session->replaced) {  // the new session reports the job
        drop_unoffered();
        break;
    }
    if (!job_runs) {
        using cyxwiz::servernode::core::JobPhase;
        const auto why = WhyStopped(*session);
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!why.text.empty()) {
            jobs_here.EndedBeforeRun(current_job_id, JobPhase::Stopped, cyxwiz::TrainingFailureCode(why.kind), why.text);
        } else {
            jobs_here.EndedBeforeRun(current_job_id, JobPhase::Failed, cyxwiz::TrainingFailureCode(failure),
                                     training_error);
        }
    }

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
                std::chrono::duration<double>(std::chrono::steady_clock::now() - session->job_accepted_at).count();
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

            // Written whole, or the job would not count as finished
            std::filesystem::path weights_path;
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                weights_path = saved_weights_path;
            }
            complete->set_weights_location(cyxwiz::PathText(weights_path));
            KeepModel(*session, current_job_id, weights_path);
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
        } else if (session->stopped_by_owner) {
            auto* error = complete_update.mutable_error();
            error->set_error_code(cyxwiz::TrainingFailureCode(cyxwiz::TrainingFailureKind::Cancelled));
            error->set_error_message("The node's owner stopped this job. Sent again, it goes on from the node's last "
                                     "checkpoint of it.");
            error->set_recoverable(true);  // the reservation goes on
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
            std::filesystem::path partial_model_path;
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                partial_model_path = saved_weights_path;
            }
            if (!partial_model_path.empty()) {
                complete->set_weights_location(cyxwiz::PathText(partial_model_path));
                KeepModel(*session, current_job_id, partial_model_path);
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
                error->set_error_message(MessageText(training_error));
            }
            // Errors are recoverable within the reservation - user can try again
            error->set_recoverable(true);
        }

        bool told = false;
        {
            std::lock_guard<std::mutex> stream_lock(*stream_mutex);
            told = stream->Write(complete_update) && !context->IsCancelled();
        }
        if (training_success && told && !session->replaced) {
            // Nothing left to resume. An Engine that did not hear of its model sends the job again.
            DeleteOfJob(NodeJobCheckpointDir(current_job_id));
        }
    }

    drop_unoffered();

    // ========== POST-TRAINING: WAIT FOR NEXT ACTION ==========
    spdlog::info("[RESERVATION] Job #{} training finished. Waiting for next action...", job_number);

    // Report job completion for reputation (NOT payment)
    {
        std::map<std::string, double> last_metrics;
        int epochs = 0;
        cyxwiz::protocol::JobEnd end;
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            end = HowItEnded(*session, training_success, job_runs, failure);
            epochs = epochs_completed;
            if (epochs > 0) {
                last_metrics["loss"] = final_loss;
                if (cyxwiz::IsAccuracy(final_accuracy)) last_metrics["accuracy"] = final_accuracy;
            }
        }
        ReportJobComplete(*session, current_job_id, end, epochs, last_metrics);
    }

    if (!job_data_dir.empty()) {
        if (job_executor_) job_executor_->WaitUntilEnded(current_job_id, job_executor_->LongestStop());
        DeleteOfJob(job_data_dir);
    }
    if (session->replaced) break;

    // Reset session state for potential new job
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
                    jobs_here.Add(ListedJob(pending_job_config, session->reservation_id, session->engine_address));
                    session->job_config = pending_job_config;
                    session->job_accepted_at = std::chrono::steady_clock::now();
                    session->waiting_for_new_job = false;
                    session->should_stop = stop_next;
                }
            }
            if (taken_over) break;
            if (refusal) {
                spdlog::warn("[RESERVATION] Next job {} refused: {}", pending_job_config.job_id(), refusal.reason);
                jobs_here.AddRefused(ListedJob(pending_job_config, session->reservation_id, session->engine_address),
                                     cyxwiz::TrainingFailureCode(refusal.kind), refusal.reason);
                cyxwiz::protocol::TrainingUpdate reject_update;
                reject_update.set_job_id(pending_job_config.job_id());
                auto* err = reject_update.mutable_error();
                err->set_error_code(cyxwiz::TrainingFailureCode(refusal.kind));
                err->set_error_message(MessageText(refusal.reason));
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
    } catch (const std::exception& e) {
        // As when the connection is lost: its Engine can come back and send the job again
        spdlog::error("The stream of job {} ended by an error of the node: {}", job_id, e.what());
        session->is_running = false;
        context->TryCancel();
        std::unique_lock<std::mutex> lock(new_job_mutex);
        new_job_cv.wait(lock, [&] { return reservation_ended || engine_disconnected; });
    }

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
    const auto kernels = cyxwiz::servernode::NodeKernelDir(session->reservation_id);
    const auto old_kernels = std::filesystem::path(kernels) += ".old";
    {
        // From here on nothing takes this session over: its reservation ends with it
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        replaced = session->replaced;
        if (!replaced) {
            reservations_.erase(session->reservation_id);
            std::error_code none;
            std::filesystem::rename(kernels, old_kernels, none);
        }
    }
    if (!replaced) {  // not in there: a job can have left a great many
        DeleteOfJob(old_kernels);
        DeleteOfJob(kernels);  // when one of them was still open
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
    ReportReservationEnd(*session);

    spdlog::info("[CLEANUP] Removing job from active tracking...");
    CleanupJob(job_id, session.get());

    // Also cleanup any other jobs from this Engine that might be orphaned
    // (e.g., if Engine submitted multiple jobs but only streamed one)
    if (!engine_address.empty()) {
        CleanupJobsFromEngine(engine_address, true);
    }

    // Cleanup any stale jobs from other engines that never started streaming
    CleanupStaleJobs(Now());

    spdlog::info("========================================");
    spdlog::info("[RESERVATION COMPLETE]");
    spdlog::info("  Reservation: {}", reservation_id);
    spdlog::info("  Jobs completed: {}", jobs_completed);
    spdlog::info("  Node status: FREE (ready for new reservations)");
    spdlog::info("========================================");
    return grpc::Status::OK;
}

grpc::Status JobExecutionServiceImpl::DownloadWeights(
    grpc::ServerContext* context,
    const cyxwiz::protocol::DownloadRequest* request,
    grpc::ServerWriter<cyxwiz::protocol::WeightsChunk>* writer) {

    const std::string caller = CallersReservation(*context);
    if (caller.empty()) {
        spdlog::warn("Weights download refused: no valid ticket (peer={})", context->peer());
        return grpc::Status(grpc::StatusCode::UNAUTHENTICATED, "No valid reservation for this node");
    }
    spdlog::info("Weights download requested for job {}", LogText(request->job_id()));

    std::filesystem::path weights_path;

    // First try to find active job session
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(request->job_id());
        if (it != active_jobs_.end() && it->second->reservation_id == caller) {
            weights_path = it->second->final_weights_path;
        }
    }

    // If not in active jobs, check completed models
    if (weights_path.empty()) {
        std::lock_guard<std::mutex> lock(completed_models_mutex_);
        auto it = completed_models_.find(request->job_id());
        if (it != completed_models_.end() && it->second.reservation_id == caller) {
            weights_path = it->second.path;
            spdlog::info("Found completed model for job {}: {}", request->job_id(), PathText(weights_path));
        }
    }

    if (weights_path.empty()) {
        spdlog::error("Job not found and no completed model available: {}", LogText(request->job_id()));
        return grpc::Status(grpc::StatusCode::NOT_FOUND, "Job not found");
    }

    // Try to read actual weights file
    std::ifstream file(weights_path, std::ios::binary | std::ios::ate);
    size_t total_size = 0;

    if (file.is_open()) {
        total_size = file.tellg();
        file.seekg(0, std::ios::beg);
        spdlog::info("Reading weights file: {} ({} bytes)", PathText(weights_path), total_size);
    } else {
        // Fail closed (tofix118 P1): never stream placeholder bytes as weights.
        spdlog::error("Weights file not found for job {}: {}", request->job_id(), PathText(weights_path));
        return grpc::Status(grpc::StatusCode::NOT_FOUND, "The model is no longer on the node");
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

std::string JobExecutionServiceImpl::CallersReservation(const grpc::ServerContext& context) {
    const auto& sent = context.client_metadata();
    constexpr std::string_view kBearer = "Bearer ";
    if (const auto found = sent.find("authorization"); found != sent.end()) {
        const std::string value(found->second.data(), found->second.size());
        if (value.rfind(kBearer, 0) == 0) {
            const auto claims = tickets_.ValidateToken(value.substr(kBearer.size()));
            if (claims && claims->node_id == CurrentNodeId()) return claims->reservation_id;
        }
    }
    // A reservation that was extended outlives the ticket it began with
    std::lock_guard<std::mutex> lock(connections_mutex_);
    const auto signed_in = connections_.find(context.peer());
    return signed_in != connections_.end() && signed_in->second.is_authenticated ? signed_in->second.reservation_id
                                                                                : std::string();
}

namespace {
// Tickets last this long after their reservation (P2P_TOKEN_GRACE_SECONDS on the central server)
constexpr int64_t kTicketGraceSeconds = 300;
}  // namespace

std::string JobExecutionServiceImpl::JobOf(const JobSession& session) const {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    return session.job_config.job_id();
}

void JobExecutionServiceImpl::KeepModel(JobSession& session, const std::string& job_id, const fs::path& path) {
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        session.final_weights_path = path;
    }
    std::lock_guard<std::mutex> lock(completed_models_mutex_);
    auto& model = completed_models_[job_id];
    if (!model.path.empty() && model.path != path) DeleteModel(model.path);  // the same job, sent again
    model = {path, session.reservation_id, session.reservation_expires + kTicketGraceSeconds};
}

void JobExecutionServiceImpl::CleanUp(int64_t now) {
    CleanupStaleJobs(now);
    DeleteModelsPastUse(now);
}

void JobExecutionServiceImpl::DeleteModelsPastUse(int64_t now) {
    std::unordered_map<std::string, int64_t> ends;  // an extension moved some
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& [reservation, latest] : reservations_) {
            if (const auto session = latest.lock()) ends[reservation] = session->reservation_expires + kTicketGraceSeconds;
        }
    }
    std::lock_guard<std::mutex> lock(completed_models_mutex_);
    std::erase_if(completed_models_, [&](auto& entry) {
        auto& model = entry.second;
        if (const auto end = ends.find(model.reservation_id); end != ends.end()) model.until = std::max(model.until, end->second);
        return now > model.until && DeleteModel(model.path);
    });
}

void JobExecutionServiceImpl::CleanupJob(const std::string& job_id, const JobSession* only, bool never_streamed) {
    spdlog::info("Cleaning up job {}...", job_id);

    // Find and stop the job session
    std::shared_ptr<JobSession> session;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(job_id);
        // The job was sent again: its new session goes on
        if (it != active_jobs_.end() && it->second.get() != only) return;
        if (never_streamed && it != active_jobs_.end() && it->second->stream_started) return;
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
    }

    if (session) {
        // One that never got to run
        cyxwiz::servernode::core::JobsOfThisNode().EndedBeforeRun(
            session->job_config.job_id(), cyxwiz::servernode::core::JobPhase::Stopped,
            cyxwiz::TrainingFailureCode(cyxwiz::TrainingFailureKind::Cancelled),
            session->stream_started ? "The connection to its Engine was lost."
                                    : "Its Engine sent the job and did not come back for it.");
    }

    // Data an earlier stream fetched for a job that came again and never started
    if (session && !session->stream_started) {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& run : session->earlier_runs) {
            if (!job_executor_ || job_executor_->WaitUntilEnded(run, std::chrono::milliseconds(0))) {
                DeleteOfJob(NodeJobDataDir(run));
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
        CleanupJob(session->job_id, session.get(), only_never_streamed);
    }

    if (!jobs_to_cleanup.empty()) {
        spdlog::info("[CLEANUP] Cleaned up {} jobs from engine {}", jobs_to_cleanup.size(), engine_address);
    }
}

void JobExecutionServiceImpl::CleanupStaleJobs(int64_t now) {
    // Cleanup jobs that were created but never started training (stream never connected)
    // Stale threshold: 60 seconds without StreamTrainingMetrics being called
    static constexpr int64_t STALE_THRESHOLD = 60;

    std::vector<std::shared_ptr<JobSession>> stale_jobs;

    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& [job_id, session] : active_jobs_) {
            // Job is stale if:
            // 1. Stream hasn't started (Engine never called StreamTrainingMetrics)
            // 2. Job is not running
            // 3. Created more than STALE_THRESHOLD ago
            if (!session->stream_started && !session->is_running) {
                const auto age = now - session->created_at;
                if (age > STALE_THRESHOLD) {
                    stale_jobs.push_back(session);
                    spdlog::warn("[STALE] Job {} is stale (age: {}s, stream never started)", job_id, age);
                }
            }
        }
    }

    // Cleanup stale jobs
    for (const auto& session : stale_jobs) {
        spdlog::info("[CLEANUP] Removing stale job {} (Engine never started stream)", session->job_id);
        CleanupJob(session->job_id, session.get(), true);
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

    // A dataset download belongs to one job
    {
        std::lock_guard<std::mutex> lock(session->dataset_fetcher_mutex);
        if (session->dataset_fetcher) session->dataset_fetcher->Cancel();
        if (session->cloud_fetcher) session->cloud_fetcher->Cancel();
        session->dataset_fetcher.reset();
        session->cloud_fetcher.reset();
    }

    // Increment jobs completed counter
    session->jobs_completed_in_reservation++;

    // A stop meant for the job that ended must not reach the next one
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        session->final_weights_path.clear();
        session->is_running = false;
        session->should_stop = false;
        session->stopped_by_owner = false;
        session->waiting_for_new_job = true;
    }

    spdlog::info("Job session reset. Jobs completed in reservation: {}",
                 session->jobs_completed_in_reservation.load());
}

void JobExecutionServiceImpl::ReportJobComplete(const JobSession& session, const std::string& job_id,
                                                cyxwiz::protocol::JobEnd end, int epochs,
                                                const std::map<std::string, double>& metrics) {
    // For this node's score; the payment is released when the reservation ends
    if (!node_client_) {
        spdlog::warn("Without a central server nobody hears of the end of job {}", job_id);
        return;
    }
    cyxwiz::protocol::ReportJobCompleteFromNodeRequest report;
    report.set_reservation_id(session.reservation_id);
    report.set_job_id(job_id);
    report.set_success(end == cyxwiz::protocol::JOB_END_FINISHED);
    report.set_end(end);
    for (const auto& [name, value] : metrics) (*report.mutable_final_metrics())[name] = value;
    report.set_training_time_seconds(static_cast<int64_t>(session.last_job_timing.train_seconds()));
    report.set_epochs_completed(epochs);
    *report.mutable_timing() = session.last_job_timing;
    *report.mutable_environment() = session.last_job_environment;
    node_client_->ReportJobEnd(std::move(report), session.reservation_expires);
}

// The central server releases the payment, and offers this node to others again
void JobExecutionServiceImpl::ReportReservationEnd(const JobSession& session) {
    if (!node_client_) {
        spdlog::error("Without a central server nobody hears of the end of reservation {}", session.reservation_id);
        return;
    }
    cyxwiz::protocol::ReportReservationEndFromNodeRequest report;
    report.set_reservation_id(session.reservation_id);
    report.set_jobs_completed(session.jobs_completed_in_reservation);
    report.set_node_available(true);
    node_client_->ReportReservationEnd(std::move(report), session.reservation_expires);
}

fs::path JobExecutionServiceImpl::SaveModel(const std::string& job_id, std::string& problem) {
    fs::path file;
    try {
        const fs::path folder = NodeJobModelDir(job_id);
        std::error_code ec;
        fs::create_directories(folder, ec);  // now: a model past its use takes its folder along
        if (ec) {
            problem = PathText(folder) + " cannot be made (" + ec.message() + ")";
        } else {
            file = folder / ("model_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".weights");
            if (job_executor_->SaveModel(job_id, file, problem)) {
                spdlog::info("Job {}: model saved as {}", job_id, PathText(file));
                return file;
            }
        }
    } catch (const std::exception& e) {
        problem = e.what();
    }
    if (!file.empty()) DeleteModel(file);  // half of one is none
    spdlog::error("The model of job {} is not saved: {}", job_id, problem);
    return {};
}

} // namespace server_node
} // namespace cyxwiz
