// daemon_service.cpp - gRPC service implementation for daemon management
#include "ipc/daemon_service.h"
#include "core/grpc_listen.h"
#include "auth/account_service.h"
#include "common/server_address_view.h"
#include "common/server_ca_view.h"
#include "core/closed_in.h"
#include "core/node_devices.h"
#include "core/node_jobs.h"
#include "core/node_memory.h"
#include "core/path_text.h"
#include "core/processor.h"
#include "core/sign_in_presentation.h"
#include "core/stay_awake.h"
#include "core/utf8_text.h"
#include "device_check.h"
#include "ipc/job_messages.h"
#include "machine_account.h"

// Generated protobuf/gRPC headers
#include <daemon.grpc.pb.h>
#include <daemon.pb.h>
#include "job_limits.h"
#include "node_data_dir.h"
#include "node_group_state.h"
#include "node_job_route.h"
#include "deployment_manager.h"
#include "node_client.h"
#include "core/metrics_collector.h"
#include "core/backend_manager.h"
#include "core/config_manager.h"
#include "core/log_level.h"
#include "core/node_log.h"
#include "core/lent_devices.h"
#include "core/lent_memory.h"
#include "model_tensors.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/device.h>

#include <spdlog/spdlog.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <ctime>
#include <set>
#include <thread>
#include <tuple>
#include <functional>

namespace cyxwiz::servernode::ipc {

namespace {

// Where the system can do it, and the settings do not say otherwise
bool ClosesJobsIn() { return core::kClosesJobsIn && !JobLimits().jobs_are_open; }
bool CanTryPaths() { return ClosesJobsIn() && core::JobProgramProblem().why.empty(); }

}  // namespace

using namespace cyxwiz::daemon;

DaemonServiceImpl::DaemonServiceImpl(
    const std::string& node_id,
    StopJob stop_job,
    ReservedUntil reserved_until,
    DeploymentManager* deployment_manager,
    NodeClient* node_client,
    core::NodeMemoryFile& memory,
    core::MetricsCollector* metrics,
    core::ConfigManager* config)
    : node_id_(node_id)
    , stop_job_(std::move(stop_job))
    , reserved_until_(std::move(reserved_until))
    , deployment_manager_(deployment_manager)
    , node_client_(node_client)
    , memory_(memory)
    , metrics_(metrics)
    , config_(config) {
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
    if (metrics_ && core::CardCounters::Known()) {
        metrics_->LookEvery(std::chrono::seconds(10), [this] { SeeOwnWork(); });
    }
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
    // After the port is free: a driver that hangs holds this up
    if (metrics_) metrics_->LookEvery({}, {});
    spdlog::info("Daemon IPC service stopped");
}

// ============================================================================
// Status
// ============================================================================

std::int64_t DaemonServiceImpl::HeldUntil(bool wait) const {
    return std::max(reserved_until_ ? reserved_until_(wait) : 0, node_client_ ? node_client_->ReservedUntil() : 0);
}

static void Fill(cyxwiz::daemon::SystemMetrics* message, const core::SystemMetrics& m, const std::string& lent_card) {
    message->set_cpu_usage(m.cpu_usage);
    message->set_gpu_usage(m.gpu_usage);
    message->set_ram_usage(m.ram_usage);
    message->set_vram_usage(m.vram_usage);
    message->set_ram_total_bytes(m.ram_total_bytes);
    message->set_ram_used_bytes(m.ram_used_bytes);
    message->set_vram_total_bytes(m.vram_total_bytes);
    message->set_vram_used_bytes(m.vram_used_bytes);
    message->set_gpu_count(m.gpu_count);
    for (const auto& gpu : m.gpus) {
        auto* one = message->add_gpus();
        one->set_device_id(gpu.device_id);
        one->set_name(core::Utf8(gpu.name));
        one->set_vendor(gpu.vendor);
        one->set_usage_3d(gpu.usage_3d);
        one->set_usage_known(gpu.usage_known);
        one->set_usage_others(gpu.usage_others);
        one->set_others_known(gpu.others_known);
        one->set_jobs_train_on_it(!lent_card.empty() && gpu.counted_as == lent_card);
        one->set_usage_copy(gpu.usage_copy);
        one->set_usage_video_decode(gpu.usage_video_decode);
        one->set_usage_video_encode(gpu.usage_video_encode);
        one->set_memory_usage(gpu.memory_usage);
        one->set_vram_used_bytes(gpu.vram_used_bytes);
        one->set_vram_total_bytes(gpu.vram_total_bytes);
        one->set_temperature_celsius(gpu.temperature_celsius);
        one->set_power_watts(gpu.power_watts);
        one->set_is_nvidia(gpu.is_nvidia);
    }
}

std::string DaemonServiceImpl::LentCard() const {
    const auto route = NodeJobRoute();
    const auto paths = core::GetLentPaths();
    if (!metrics_ || !route || !paths) return {};
    const auto path = std::find_if(paths->begin(), paths->end(), [&](const auto& one) {
        return one.type == route->type && one.device_id == route->device_id;
    });
    return path == paths->end() ? std::string() : core::LentCard(*path, memory_.Get().devices, metrics_->Cards());
}

void DaemonServiceImpl::SeeOwnWork() {
    if (ending_) return;
    const auto card = memory_.Get().takes_part ? LentCard() : "";
    if (!card.empty()) card_counters_.Read();
    if (!card_counters_.Work() && sees_own_use_.exchange(false)) {
        spdlog::warn("This Windows does not count who uses the graphics cards: the node stays offered while its owner uses the lent one");
    }
    const auto use = card_counters_.Of(card);
    if (use && use->others >= core::OwnWork::kMuch && use->busiest != busiest_.first) {
        busiest_ = {use->busiest, core::ProgramName(use->busiest)};
    }
    SeeOwnWork(card, use, busiest_.second, static_cast<std::int64_t>(std::time(nullptr)));
}

void DaemonServiceImpl::SeeOwnWork(const std::string& card, const std::optional<core::CardUse>& use, const std::string& program,
                                   std::int64_t now) {
    auto& limits = JobLimits();
    const bool was_busy = limits.BusyWithOwnWork();
    bool same_card = true;
    {
        std::lock_guard<std::mutex> lock(own_work_mutex_);
        same_card = std::exchange(lent_card_, card) == card;
        if (!same_card) own_work_.Forget();
        if (limits.checking_devices) {
            // In programs of their own, and they are the node's
        } else if (!use) {
            own_work_.SawNothing(now);
        } else {
            own_work_.Saw(*use, now);
            if (use->others >= core::OwnWork::kMuch) own_program_ = program;
        }
        limits.own_work_since = own_work_.Since();
    }
    if (limits.BusyWithOwnWork() == was_busy) return;
    // Not which program: a log is shown to others
    if (!was_busy) {
        spdlog::info("The owner's own programs keep the lent card busy: nobody new gets in meanwhile");
    } else if (same_card) {
        spdlog::info("The owner's own programs do not keep the lent card busy any more");
    }
    if (node_client_) node_client_->BeatNow();
}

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
    if (const auto memory = memory_.Get(); memory.takes_part) {  // else nobody wants it lent
        facts.devices_problem = core::LentProblem();
        const auto paths = core::GetLentPaths();
        for (size_t i = 0; ClosesJobsIn() && paths && i < memory.devices.size(); ++i) {
            const auto path = std::find_if(paths->begin(), paths->end(), [&](const auto& one) { return one.device == i; });
            auto& which = path == paths->end() ? facts.left_out : facts.open_devices;
            if (memory.devices[i].lent && (path == paths->end() || path->open)) which.push_back(memory.devices[i].name);
        }
        const auto program = core::JobProgramProblem();
        facts.program_problem = program.why;
        facts.program_next_step = program.next_step;
        facts.jobs_are_open = JobLimits().jobs_are_open;
        facts.disk_problem = DiskKeepsItOffOffer();
    }
    facts.jobs = static_cast<int>(core::JobsOfThisNode().NotEnded());
    facts.reserved_until = HeldUntil(false);
    facts.offline = JobLimits().offline_since > 0;
    facts.on_battery = core::OnBattery();
    if (JobLimits().BusyWithOwnWork()) facts.own_work_since = JobLimits().own_work_since;
    {
        std::lock_guard<std::mutex> lock(own_work_mutex_);
        if (own_work_.Use() >= core::OwnWork::kMuch) facts.own_use = static_cast<int>(std::lround(own_work_.Use() * 100.0f));
        facts.own_program = own_program_;
    }
    if (device_check_) {
        const auto check = device_check_->Now();
        facts.checking = check.running;
        facts.trying = check.alone;
        facts.check_step = check.now;
    }
    {
        std::lock_guard<std::mutex> lock(models_problem_mutex_);
        facts.models_problem = models_problem_;
    }
    facts.not_free_until = not_free_until_;
    const auto now = static_cast<std::int64_t>(std::time(nullptr));
    auto status = core::StatusOf(facts, now);
    if (status.state != core::NodeState::Online) not_free_until_ = now;
    return status;
}

grpc::Status DaemonServiceImpl::GetStatus(
    grpc::ServerContext* /*context*/,
    const GetStatusRequest* /*request*/,
    GetStatusResponse* response) {

    response->set_node_id(node_client_ ? node_client_->GetNodeId() : node_id_);
    response->set_version(cyxwiz::GetVersionString());

    const auto link = node_client_ ? node_client_->Link().state : core::ServerLink::State::NotJoined;
    response->set_central_server_status(
        link == core::ServerLink::State::SignInNeeded     ? ConnectionStatus::CONNECTION_STATUS_AUTH_REQUIRED
        : link == core::ServerLink::State::Connected      ? ConnectionStatus::CONNECTION_STATUS_CONNECTED
        : !memory_.Get().takes_part                       ? ConnectionStatus::CONNECTION_STATUS_DISCONNECTED
        : link == core::ServerLink::State::Refused        ? ConnectionStatus::CONNECTION_STATUS_REFUSED
                                                          : ConnectionStatus::CONNECTION_STATUS_CONNECTING);

    if (node_client_) {
        response->set_central_server(node_client_->ServerAddress());
        response->set_accounts_address(node_client_->AuthApiUrl());
    }
    if (machine_account_) {
        response->set_machine_known(machine_account_->Known());
        response->set_machine_problem(core::Utf8(machine_account_->Problem()));
        response->set_machine_name(core::Utf8(machine_account_->Name()));
    }
    auto* started = response->mutable_started();
    started->set_program(cyxwiz::PathText(start_.program));
    started->set_folder(cyxwiz::PathText(start_.folder));
    started->mutable_arguments()->Add(start_.arguments.begin(), start_.arguments.end());
    started->mutable_environment()->insert(start_.environment.begin(), start_.environment.end());
    response->set_has_icon(has_icon_);
    const auto status = Status();
    auto* node = response->mutable_node();
    // The message's states are these, after "unspecified"
    static_assert(static_cast<int>(core::NodeState::SignedOut) + 1 == NODE_STATE_SIGNED_OUT &&
                  static_cast<int>(core::NodeState::OwnWork) + 1 == NODE_STATE_OWN_WORK);
    static_assert(static_cast<int>(core::NodeStep::OtherAccount) == NODE_STEP_OTHER_ACCOUNT);
    node->set_state(static_cast<NodeState>(static_cast<int>(status.state) + 1));
    node->set_title(status.title);
    node->set_text(core::Utf8(status.text));
    node->set_next_step(status.next_step);
    node->set_since(status.since);
    node->set_step(static_cast<NodeStep>(status.step));
    node->set_reserved_until(status.reserved_until);
    node->set_offline(status.offline);
    node->set_notice(core::Utf8(status.notice));

    response->set_uptime_seconds(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started_).count());

    // Job/deployment counts
    response->set_active_jobs(static_cast<int32_t>(core::JobsOfThisNode().NotEnded()));
    if (deployment_manager_) {
        response->set_active_deployments(static_cast<int32_t>(deployment_manager_->Answering()));
    }

    // Metrics
    if (metrics_) {
        auto m = metrics_->GetCurrentMetrics();
        std::string lent_card;
        {
            std::lock_guard<std::mutex> lock(own_work_mutex_);
            lent_card = lent_card_;
        }
        Fill(response->mutable_metrics(), m, lent_card);

        // GPU info from first GPU or default
        if (!m.gpus.empty()) {
            response->set_gpu_name(core::Utf8(m.gpus[0].name));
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

// ============================================================================
// Jobs
// ============================================================================

grpc::Status DaemonServiceImpl::ListJobs(
    grpc::ServerContext* /*context*/,
    const ListJobsRequest* request,
    ListJobsResponse* response) {

    const auto most = static_cast<std::size_t>(std::max(request->limit(), 0));
    for (const auto& job : core::JobsOfThisNode().List(request->include_completed(), most)) {
        FillJobInfo(job, *response->add_jobs());
    }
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

// ============================================================================
// Models
// ============================================================================

namespace {

void Fill(daemon::ServedModel* message, const ServedModelInfo& info) {
    message->set_id(info.model.id);
    message->set_name(core::Utf8(info.model.name));
    message->set_state(info.state == ModelState::Answers   ? daemon::MODEL_STATE_ANSWERS
                       : info.state == ModelState::Loading ? daemon::MODEL_STATE_LOADING
                                                           : daemon::MODEL_STATE_FAILED);
    message->set_problem(core::Utf8(info.problem));
    message->set_format(info.model.format);
    message->set_runs_on(info.runs_on);
    message->set_memory_bytes(info.memory);
    message->set_since(info.since);
    message->set_requests(info.requests);
    message->set_last_request(info.last_request);
    message->set_average_ms(info.mean_ms);
    message->set_path(core::Utf8(info.model.path));
    message->set_rows_at_once(info.rows_at_once);
    for (const auto& spec : info.inputs) {
        auto* input = message->add_inputs();
        input->set_name(spec.name);
        if (spec.dtype == "string") continue;
        for (const auto size : ExampleShape(spec)) input->add_shape(static_cast<std::int64_t>(size));
        input->set_example(spec.example);
    }
}

}  // namespace

std::string DaemonServiceImpl::Serve(bool on, bool anew) {
    std::lock_guard<std::mutex> one_at_a_time(serve_mutex_);
    const std::string problem = serve_models_ ? serve_models_(on, anew) : "";
    if (!problem.empty()) spdlog::error("This node serves no models: {}", problem);
    std::lock_guard<std::mutex> lock(models_problem_mutex_);
    models_problem_ = problem;
    return problem;
}

grpc::Status DaemonServiceImpl::ListModels(
    grpc::ServerContext* /*context*/,
    const ListModelsRequest* /*request*/,
    ListModelsResponse* response) {

    response->set_serving(deployment_manager_ && deployment_manager_->Serving());
    response->set_address(models_address_);
    response->set_only_this_machine(models_for_this_machine_);
    {
        std::lock_guard<std::mutex> lock(models_problem_mutex_);
        response->set_problem(core::Utf8(models_problem_));
    }
    std::vector<ModelPlace> places;
    if (const auto route = NodeJobRoute()) places.push_back({route->type, route->device_id});
    if (deployment_manager_) {
        for (const auto& info : deployment_manager_->List()) {
            Fill(response->add_models(), info);
            if (info.memory > 0) places.push_back(info.place);
        }
    }

    const auto lent = core::GetLentPaths();
    if (!lent) return grpc::Status::OK;
    const auto jobs = core::JobsOfThisMoment();
    std::vector<std::size_t> shown;  // devices of the owner's choice
    for (const auto& place : places) {
        const auto path = std::find_if(lent->begin(), lent->end(), [&](const auto& one) {
            return one.type == place.type && one.device_id == place.device_id;
        });
        if (path == lent->end() || std::find(shown.begin(), shown.end(), path->device) != shown.end()) continue;
        const auto room = core::RoomOn(place.type, place.device_id, jobs.bytes);
        if (room.lent == 0) continue;
        shown.push_back(path->device);
        auto* message = response->add_rooms();
        message->set_device(cyxwiz::DeviceDisplayName(core::NodeDeviceName(place.type, place.device_id)));
        message->set_lent_bytes(room.lent);
        message->set_models_bytes(room.models);
        message->set_jobs_bytes(room.jobs);
        if (core::JobsTrainOn(place.type, place.device_id)) message->set_jobs(jobs.count);
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::StopModel(
    grpc::ServerContext* /*context*/,
    const StopModelRequest* request,
    StopModelResponse* response) {

    const auto stopped = deployment_manager_ ? deployment_manager_->Stop(request->model()) : DeploymentManager::Stopped{};
    response->set_success(stopped.found);
    response->set_name(stopped.name);
    response->set_memory_bytes(stopped.memory);
    if (!stopped.found) response->set_error_message("No model \"" + request->model() + "\" is served here.");
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::TryModelAgain(
    grpc::ServerContext* /*context*/,
    const TryModelAgainRequest* request,
    TryModelAgainResponse* response) {

    const auto problem = deployment_manager_ ? deployment_manager_->TryAgain(request->model()) : "This node serves no models.";
    response->set_success(problem.empty());
    response->set_error_message(problem);
    return grpc::Status::OK;
}

// ============================================================================
// Configuration
// ============================================================================

namespace {

// These are the ones the daemon started with; the others count at once. What an
// option decides stays the same at the next start.
bool CountsFromTheNextStart(const core::NodeConfig& saved, const core::NodeOptions& options) {
    const auto started = [](const core::NodeConfig& c) {
        return std::tie(c.node_name, c.region, c.server_ca_file, c.central_server, c.auth_api_url, c.http_api_port);
    };
    const auto next = core::WithOptions(saved, options);
    return started(core::BackendManager::Instance().GetConfig()) != started(next);
}

// As ResolveServerAddress judges a server; this one is a URL with a path
std::string AccountsServiceProblem(const std::string& url) {
    const auto host = url.find("://");
    const auto scheme = url.substr(0, host == std::string::npos ? 0 : host);
    if (scheme != "https" && scheme != "http") {
        return "The accounts service is an address like http://localhost:3002/api";
    }
    const auto problem = cyxwiz::protocol::ResolveServerAddress(url.substr(0, url.find_first_of("/?#", host + 3))).error;
    return problem.empty() ? "" : "The accounts service: " + problem;
}

}  // namespace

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
    response->set_cyxwiz_server(cfg.cyxwiz_server);
    response->set_server_ca_file(cfg.server_ca_file);
    response->set_auth_api_url(cfg.auth_api_url);
    response->set_http_api_port(cfg.http_api_port);
    response->set_restart_required(CountsFromTheNextStart(cfg, options_));
    response->set_serve_models(cfg.deployment_enabled);
    response->set_memory_for_models_mb(cfg.memory_for_models_mb);
    response->set_usual_memory_for_models_mb(core::UsualMemoryForModels());
    response->set_serve_models_again(cfg.serve_models_again);
    response->set_offered_while_in_use(cfg.offered_while_in_use);
    response->set_sees_own_use(sees_own_use_);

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

    // With a server or a CA that cannot be, the node would start again without a way to its server
    if (!request->cyxwiz_server().empty()) {
        using namespace cyxwiz::protocol;
        const auto problem = DescribeServerAddress(request->cyxwiz_server(), ServiceSet::NodeServices).problem;
        if (!problem.empty()) {
            response->set_error_message(problem);
            return grpc::Status::OK;
        }
    }
    if (!request->server_ca_file().empty()) {
        std::string problem;
        if (cyxwiz::protocol::CertificateFingerprint(request->server_ca_file(), &problem).empty()) {
            response->set_error_message("The certificate authority cannot be used: " + problem);
            return grpc::Status::OK;
        }
    }
    if (request->has_http_api_port() && (request->http_api_port() < 1 || request->http_api_port() > 65535)) {
        response->set_error_message("A port is a number from 1 to 65535");
        return grpc::Status::OK;
    }

    const auto change = [&](core::NodeConfig& cfg) {
        cfg.node_name = request->node_name();
        if (request->has_region()) cfg.region = request->region();
        cfg.central_server = request->central_server_address();
        if (request->has_training_enabled()) cfg.training_enabled = request->training_enabled();
        cfg.max_concurrent_jobs = request->max_concurrent_jobs();
        cfg.log_level = request->log_level();
        if (request->has_cyxwiz_server()) cfg.cyxwiz_server = request->cyxwiz_server();
        if (request->has_server_ca_file()) cfg.server_ca_file = request->server_ca_file();
        if (request->has_auth_api_url()) cfg.auth_api_url = request->auth_api_url();
        if (request->has_http_api_port()) cfg.http_api_port = request->http_api_port();
        if (request->has_serve_models()) cfg.deployment_enabled = request->serve_models();
        if (request->has_memory_for_models_mb()) {
            cfg.memory_for_models_mb = static_cast<int>(std::min<std::uint64_t>(request->memory_for_models_mb(), INT_MAX));
        }
        if (request->has_serve_models_again()) cfg.serve_models_again = request->serve_models_again();
        if (request->has_offered_while_in_use()) cfg.offered_while_in_use = request->offered_while_in_use();
    };
    const auto before = config_->GetConfig();
    auto after = before;
    change(after);
    std::string problem = core::DecidedByOption(before, after, options_);
    // The sign-in goes there. An address that the server's own replaces harms nobody.
    if (problem.empty() && (after.cyxwiz_server.empty() || after.auth_api_url != before.auth_api_url) &&
        !after.auth_api_url.empty()) {
        problem = AccountsServiceProblem(after.auth_api_url);
    }
    if (!problem.empty()) {
        response->set_error_message(problem);
        return grpc::Status::OK;
    }

    if (!config_->Update(change)) {
        response->set_success(false);
        response->set_error_message("The settings file could not be written; see the node's log");
        return grpc::Status::OK;
    }
    const auto saved_config = config_->GetConfig();
    core::SetNodeLogLevel(saved_config.log_level);
    SetJobLimits(saved_config.training_enabled, saved_config.max_concurrent_jobs, saved_config.offered_while_in_use);
    if (node_client_ && (saved_config.training_enabled != before.training_enabled ||
                         saved_config.offered_while_in_use != before.offered_while_in_use)) {
        node_client_->BeatNow();  // the server offers it from now on, or no more
    }
    core::SetMemoryForModels(static_cast<std::uint64_t>(std::max(saved_config.memory_for_models_mb, 0)));
    if (!ending_) {
        if (const auto failed = Serve(saved_config.deployment_enabled); !failed.empty()) {
            response->set_problem(core::Utf8(failed + " The node tries again at its next start."));
        }
    }
    if (request->has_offered_while_in_use() && !request->offered_while_in_use() && !sees_own_use_ && response->problem().empty()) {
        response->set_problem("This system does not tell the node which programs use the graphics card, so the machine stays "
                              "offered while you use it.");
    }

    response->set_success(true);
    response->set_restart_required(CountsFromTheNextStart(saved_config, options_));

    return grpc::Status::OK;
}

// ============================================================================
// Logs
// ============================================================================

static void Fill(cyxwiz::daemon::LogEntry* entry, const core::NodeLogLine& line) {
    entry->set_timestamp(line.time);
    entry->set_level(line.level);
    entry->set_message(core::Utf8(line.text));
    entry->set_number(line.number);
}

grpc::Status DaemonServiceImpl::GetLogs(
    grpc::ServerContext* /*context*/,
    const GetLogsRequest* request,
    GetLogsResponse* response) {

    const std::size_t most = request->limit() > 0 ? request->limit() : 100;
    for (const auto& line : core::NodeLogLines(request->after(), most, request->level_filter())) {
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

static constexpr const char* kOtherAccount =
    "This node is registered to another account. Sign it out first, or sign in with that one.";

// Why the accounts service gave no sign-in
static std::string SignInRefusal(const auth::ServiceAnswer& answer, const std::string& service_url) {
    const auto refusal = core::RefusalOf(answer.http_status, answer.error, service_url);
    spdlog::warn("{}", refusal.log_line);
    return refusal.title + ". " + refusal.body;
}

grpc::Status DaemonServiceImpl::SignIn(
    grpc::ServerContext* /*context*/,
    const SignInRequest* request,
    SignInResponse* response) {
    if (!node_client_ || (request->jwt_token().empty() && (request->email().empty() || request->password().empty()))) {
        response->set_error_message("No sign-in was given");
        return grpc::Status::OK;
    }
    if (ending_) {
        response->set_error_message(kNodeStopsRefusal);
        return grpc::Status::OK;
    }
    std::string token = request->jwt_token();
    if (token.empty()) {
        const auto answer = auth::SignInWithPassword(node_client_->AuthApiUrl(), request->email(), request->password());
        if (answer.token.empty()) {
            response->set_error_message(SignInRefusal(answer, node_client_->AuthApiUrl()));
            return grpc::Status::OK;
        }
        token = answer.token;
    }
    std::lock_guard<std::mutex> lock(account_mutex_);
    response->set_success(node_client_->SignIn(token));
    OfflineAsRemembered();
    if (response->success()) {
        ++account_changes_;
    } else {
        response->set_error_message(kOtherAccount);
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::SignInWithCode(grpc::ServerContext* context, const SignInWithCodeRequest* /*request*/,
                                               grpc::ServerWriter<SignInWithCodeUpdate>* writer) {
    using Clock = std::chrono::steady_clock;
    SignInWithCodeUpdate update;
    const auto refuse = [&](std::string words) {
        if (words.empty() || words.back() != '.') words += '.';
        spdlog::info("No sign-in with a code: {}", words);
        update.mutable_end()->set_error_message(words);
        writer->Write(update);
        return grpc::Status::OK;
    };
    if (!node_client_ || !machine_account_) return refuse("This node cannot sign in.");
    if (ending_) return refuse(kNodeStopsRefusal);
    if (node_client_->KeepsItsAccount()) {
        return refuse("This node works for an account already. To change that, sign it out first.");
    }
    const auto code = machine_account_->AskForCode();
    if (code.http_status == 404 || code.http_status == 501) {
        update.mutable_end()->set_no_codes(true);
        return refuse("This CyxWiz service has no codes to sign in with.");
    }
    if (code.http_status >= 400 && code.http_status < 500) {
        // Its own words also say how long to wait, when there were too many
        return refuse(code.in_its_words ? code.error : "The CyxWiz service didn't accept it: " + code.error);
    }
    if (!code.Done()) return refuse(SignInRefusal(code, node_client_->AuthApiUrl()));
    const auto mine = ++account_changes_;
    const auto runs_out = Clock::now() + std::chrono::seconds(code.expires_in);
    const auto pause = std::chrono::seconds(std::max(code.interval, 1));
    auto* shown = update.mutable_code();
    shown->set_address(code.address);
    shown->set_code(code.code);
    shown->set_seconds(code.expires_in);
    if (!writer->Write(update)) return grpc::Status::OK;
    spdlog::info("Waiting for the owner to allow this machine on the website");

    // Why this code counts no more; empty: it does
    const auto over = [&]() -> std::string {
        if (ending_ || !running_) return kNodeStopsRefusal;
        if (account_changes_ != mine || node_client_->KeepsItsAccount()) {
            return "This node was signed in or out in another way, or shows a newer code. This one counts no more.";
        }
        return {};
    };
    bool signed_in = false;
    const auto take = [&](const auth::ServiceAnswer& answer) {
        std::lock_guard<std::mutex> lock(account_mutex_);
        signed_in = !context->IsCancelled() && over().empty() &&
                    node_client_->SignIn(answer.token, {answer.machine_id, answer.machine_key});
        OfflineAsRemembered();
        return signed_in;
    };
    for (auto next = Clock::now() + pause; !context->IsCancelled();) {
        if (const auto why = over(); !why.empty()) return refuse(why);
        const auto now = Clock::now();
        if (now >= runs_out) return refuse("The code ran out. Ask for a new one.");
        if (now < next) {
            std::this_thread::sleep_for(std::min<Clock::duration>(next - now, std::chrono::milliseconds(100)));
            continue;
        }
        const auto answer = machine_account_->Collect(code.code_secret, take);
        next = Clock::now() + pause;
        if (signed_in) {
            auto* end = update.mutable_end();
            end->set_success(true);
            end->set_account(answer.account);
            writer->Write(update);
            return grpc::Status::OK;
        }
        if (context->IsCancelled()) break;
        if (!answer.machine_key.empty()) {  // allowed, and too late
            const auto why = over();
            return refuse(why.empty() ? kOtherAccount : why);
        }
        if (answer.http_status == 410) return refuse("The code ran out. Ask for a new one.");
        // Its own no is the end; anything else can pass by itself
        if (answer.in_its_words && answer.http_status < 500 && answer.http_status != 429) return refuse(answer.error);
    }
    spdlog::info("Nobody waits for the sign-in with a code any more");
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::SignOut(grpc::ServerContext* /*context*/, const SignOutRequest* /*request*/,
                                        SignOutResponse* response) {
    std::lock_guard<std::mutex> lock(account_mutex_);
    ++account_changes_;
    const bool kept = node_client_ && !node_client_->SignOut();
    OfflineAsRemembered();
    if (kept) {
        response->set_problem("The node is signed out, but the sign-in is still in its file: the disk does not answer. "
                              "The node goes on trying to remove it.");
    }
    return grpc::Status::OK;
}

std::vector<core::ChosenDevice> DaemonServiceImpl::FindDevices() const {
    std::vector<core::ChosenDevice> found;
#ifdef _WIN32
    // Windows lists each card once; elsewhere only the compute libraries know them
    if (metrics_) {
        for (const auto& gpu : metrics_->Cards()) {
            found.push_back({true, gpu.device_id, gpu.name, false, gpu.vram_total_bytes / (1024 * 1024)});
        }
    }
#endif
    if (found.empty()) found = core::CardsOf(core::GetNodeDeviceMemory());
    found.push_back({false, 0, core::ProcessorName()});
    return found;
}

std::optional<cyxwiz::RouteQualificationRecord> DaemonServiceImpl::PathToTry(bool next_job) {
    const auto lent = core::GetLentPaths();
    const auto memory = memory_.Get();
    if (!lent || !memory.takes_part || !CanTryPaths()) return std::nullopt;
    // The one that jobs take, and of each lent device the best
    std::vector<cyxwiz::ProcessDeviceSelection> taken;
    if (const auto route = NodeJobRoute()) taken.push_back(*route);
    std::set<std::size_t> devices;
    for (const auto& path : *lent) {
        if (!next_job && devices.insert(path.device).second) taken.push_back({path.type, path.device_id});
    }
    const auto machine = Capability();
    const auto trials = core::TrialsOf(*machine, memory.trials);
    for (const auto& path : taken) {
        if (core::LentOpen(path.type, path.device_id) || core::TrialOf(trials, path.type, path.device_id)) continue;
        for (const auto& known : machine->routes) {
            if (known.route.type == path.type && known.route.device_id == path.device_id) return known.route;
        }
    }
    return std::nullopt;
}

void DaemonServiceImpl::TryPaths(bool all, const TryPath& try_path) {
    bool known = true;
    const auto try_one = [&](const cyxwiz::RouteQualificationRecord& path) {
        const auto why = try_path(path);
        if (!why) {
            known = false;  // what was known stays
            return;
        }
        const auto machine = Capability();
        memory_.Change([&](core::NodeMemory& memory) { core::Remember(memory.trials, *machine, path, core::Utf8(*why)); });
    };
    if (all && CanTryPaths()) {
        {
            std::lock_guard<std::mutex> lock(capability_mutex_);
            capability_.reset();
        }
        for (const auto& path : core::PathsForJobs(*Capability())) {
            // oneAPI is for an owner who prefers it, and then it is among those below
            if (path.certified && cyxwiz::SuggestedForTraining(path.type)) try_one(path);
        }
    }
    GoOn();
    while (known) {
        const auto path = PathToTry(HeldUntil(false) > static_cast<std::int64_t>(std::time(nullptr)));  // it is the renter's time
        if (!path) break;
        try_one(*path);
        GoOn();  // without it jobs take another one, perhaps
    }
}

void DaemonServiceImpl::TryPathsWhenDue(const std::optional<cyxwiz::ProcessDeviceSelection>& refused,
                                        std::chrono::steady_clock::time_point now) {
    using namespace std::chrono_literals;
    if (refused) {
        memory_.Change([&](core::NodeMemory& memory) { core::Forget(memory.trials, refused->type, refused->device_id); });
        next_try_ = {};
        job_was_refused_ = true;  // the renter's next one could not begin either
    }
    if (!device_check_ || ending_) return;
    if (!PathToTry()) {
        next_try_ = {};
        try_wait_ = 0min;
        job_was_refused_ = false;
        return;
    }
    if (device_check_->Now().running) {
        next_try_ = std::max(next_try_, now + try_wait_);  // it counts from the end
    } else if (now >= next_try_ && WhoHasIt(job_was_refused_, false).empty() &&  // without keeping jobs out yet
               device_check_->Start([this] { return WhoHasIt(job_was_refused_); }, false).empty()) {
        try_wait_ = std::clamp<std::chrono::minutes>(2 * try_wait_, 10min, 2h);
        next_try_ = now + try_wait_;
        job_was_refused_ = false;
        if (node_client_) node_client_->BeatNow();
    }
}

std::string DaemonServiceImpl::WhoHasIt(bool also_reserved, bool wait) const {
    if (NodeInGroup()) return "This machine trains in a group. Check the devices when the group has ended.";
    // First: a job that got in just before jobs were kept out is on the list after it
    const auto until = HeldUntil(wait);
    if (core::JobsOfThisNode().NotEnded() > 0) return "A job is on this machine. Check the devices when it has ended.";
    if (const auto now = static_cast<std::int64_t>(std::time(nullptr)); until > now && !also_reserved) {
        return "This machine is reserved until " + core::ClockTime(until, now) + ". Check the devices after that.";
    }
    return {};
}

std::shared_ptr<const cyxwiz::MachineCapability> DaemonServiceImpl::Capability() {
    std::error_code ignored;  // no file: nothing was measured
    const auto measured = std::filesystem::last_write_time(cyxwiz::GetTrainingBenchmarkCachePath(), ignored);
    std::lock_guard<std::mutex> lock(capability_mutex_);
    if (!capability_ || measured != measured_) {
        capability_ = std::make_shared<const cyxwiz::MachineCapability>(cyxwiz::DetectMachineCapability());
        measured_ = measured;
    }
    return capability_;
}

grpc::Status DaemonServiceImpl::GetDevices(grpc::ServerContext* /*context*/, const GetDevicesRequest* /*request*/,
                                           GetDevicesResponse* response) {
    response->set_uses_all_threads(!core::CanLimitThreads());
    const auto memory = memory_.Get();
    const auto machine = Capability();
    const auto trials = core::TrialsOf(*machine, memory.trials);
    for (const auto& device : core::DescribeDevices(FindDevices(), core::ProcessorThreads(), memory.devices, *machine,
                                                    ClosesJobsIn() ? &trials : nullptr)) {
        auto* message = response->add_devices();
        auto* choice = message->mutable_choice();
        choice->set_device_type(device.choice.gpu ? DEVICE_TYPE_GPU : DEVICE_TYPE_CPU);
        choice->set_device_id(device.choice.device_id);
        choice->set_device_name(core::Utf8(device.choice.name));
        choice->set_is_enabled(device.choice.lent);
        choice->set_vram_total_mb(device.choice.memory_total_mb);
        choice->set_vram_allocated_mb(device.choice.memory_lent_mb);
        choice->set_cores_total(device.threads_total);
        // Remembered from another system it can be a part, which this one would refuse
        choice->set_cores_allocated(core::CanLimitThreads() ? device.choice.cores_lent : device.threads_total);
        choice->set_priority(static_cast<AllocationPriority>(device.choice.priority));
        choice->set_not_closed_in(device.choice.not_closed_in);
        message->set_check(static_cast<DeviceCheckResult>(device.check));
        message->set_problem(core::Utf8(device.problem));
        message->set_path(device.path);
        message->set_tokens_per_second(device.tokens_per_second);
        message->set_memory_for_jobs_mb(device.memory_for_jobs_mb);
        message->set_closed_in_path(device.closed_in_path);
        message->set_closed_in_tried(device.closed_in_tried);
        message->set_open_path(device.open_path);
        message->set_open_because(device.open_because);
    }
    if (device_check_) {
        const auto check = device_check_->Now();
        response->set_checking(check.running);
        response->set_check_step(core::Utf8(check.now));
        response->set_check_problem(core::Utf8(check.problem));
    }
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::CheckDevices(grpc::ServerContext* /*context*/, const CheckDevicesRequest* request,
                                             CheckDevicesResponse* response) {
    std::string refusal;
    if (!device_check_) {
        refusal = "This node cannot check its devices.";
    } else if (request->stop()) {
        if (device_check_->Now().running) {
            device_check_->Stop();
        } else {
            refusal = "No device check runs.";
        }
    } else if (ending_) {
        refusal = kNodeStopsRefusal;
    } else {
        refusal = device_check_->Start([this] { return WhoHasIt(false); });
        if (refusal.empty() && node_client_) node_client_->BeatNow();
    }
    response->set_success(refusal.empty());
    response->set_error_message(refusal);
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::SetOffline(grpc::ServerContext* /*context*/, const SetOfflineRequest* request,
                                           SetOfflineResponse* response) {
    response->set_error_message(GoOffline(request->offline()));
    response->set_success(response->error_message().empty());
    return grpc::Status::OK;
}

// Without account_mutex_: who holds that may be waiting for the central server, and a
// machine goes offline at once. What is remembered decides, and changes in one step.
std::string DaemonServiceImpl::GoOffline(bool offline) {
    if (ending_) return kNodeStopsRefusal;
    bool lent = true;
    memory_.Change([&](core::NodeMemory& memory) {
        lent = memory.takes_part;
        if (!offline) {
            memory.offline_since = 0;
        } else if (lent && memory.offline_since == 0) {  // told again: the first time counts
            memory.offline_since = static_cast<std::int64_t>(std::time(nullptr));
        }
        JobLimits().offline_since = memory.offline_since;
    });
    if (offline && !lent) return "This node is not lent to others, so nobody can reserve it as it is.";
    spdlog::info(offline ? "Offline by its owner's choice: nobody new gets in" : "Online again");
    if (node_client_) node_client_->BeatNow();
    return {};
}

void DaemonServiceImpl::OfflineAsRemembered() {
    memory_.Change([](core::NodeMemory& memory) { JobLimits().offline_since = memory.offline_since; });
}

grpc::Status DaemonServiceImpl::AskServer(grpc::ServerContext* /*context*/, const AskServerRequest* /*request*/,
                                          AskServerResponse* response) {
    if (ending_) {
        response->set_error_message(kNodeStopsRefusal);
    } else if (!node_client_ || !node_client_->TakesPart()) {
        response->set_error_message("This node is not lent to others, so there is nothing to ask the server.");
    } else {
        node_client_->AskNow(std::chrono::seconds(20));  // a renewal of the sign-in and a call, each with its own end
        response->set_success(true);
    }
    return grpc::Status::OK;
}

std::string DaemonServiceImpl::Lend(std::vector<core::ChosenDevice>& chosen,
                                    std::vector<DeviceAllocation>& in_service, std::string* next_step, bool as_before) {
    std::vector<core::OfferedDevice> offered;
    for (const auto& device : chosen) {
        offered.push_back({device.gpu, device.name, device.lent, device.memory_total_mb, device.memory_lent_mb,
                           device.not_closed_in});
    }
    const auto machine = Capability();
    const auto routes = core::PathsForJobs(*machine);
    const auto trials = ClosesJobsIn() ? core::TrialsOf(*machine, memory_.Get().trials) : core::PathTrials{};
    auto choice = core::ResolveLentDevices(offered, routes, trials);
    if (as_before && !choice.refusal.empty()) {
        for (size_t i = 0; i < offered.size(); ++i) {
            if (!offered[i].lent || offered[i].not_closed_in || !choice.only_open[i]) continue;
            spdlog::warn("{} is not lent any more: it does not work closed in", offered[i].name);
            offered[i].lent = false;
        }
        if (std::any_of(offered.begin(), offered.end(), [](const auto& one) { return one.lent; })) {
            choice = core::ResolveLentDevices(offered, routes, trials);
        }
    }
    if (!choice.refusal.empty()) {
        if (next_step) *next_step = " " + choice.next_step;
        return choice.refusal;
    }
    for (size_t i = 0; i < chosen.size(); ++i) {
        const auto& path = choice.best[i];
        const auto* trial = path ? core::TrialOf(trials, path->type, path->device_id) : nullptr;
        if (trial && trial->why.empty()) chosen[i].not_closed_in = false;  // else it would count when that changes
    }
    const auto processor = std::find_if(chosen.begin(), chosen.end(), [](const auto& one) { return !one.gpu && one.lent; });
    const int threads = processor == chosen.end() ? 0 : processor->cores_lent;
    if (const auto problem = core::UseThreads(threads < core::ProcessorThreads() ? threads : 0); !problem.empty()) {
        return "This machine cannot lend only a part of its processor: " + problem;
    }
    core::SetLentPaths(choice.paths);
    if (const auto route = NodeJobRoute()) {
        spdlog::info("Lent devices: jobs train on {}:{}, {} MB lent",
                     cyxwiz::ExecutionDeviceSelectionBackendName(route->type), route->device_id,
                     core::LentDeviceBytes(route->type, route->device_id) / (1024 * 1024));
    }

    // What the central server hears of them: it sends jobs by the device's type
    using core::kMegabyte;
    for (size_t i = 0; i < chosen.size(); ++i) {
        const auto& path = choice.best[i];
        if (!path) continue;
        const auto bytes = path->gpu ? core::NodeDeviceBytes(path->type, path->device_id) : 0;
        const bool known = bytes > 0;
        DeviceAllocation device{};
        device.device_type = path->gpu ? core::AllocationTypeOf(path->type) : core::kAllocCpu;
        device.device_id = path->device_id;
        device.device_name = chosen[i].name;
        device.is_enabled = true;
        device.vram_total_mb = known ? bytes / kMegabyte : chosen[i].memory_total_mb;
        // Its models have a part of it, and 0 would say that all of it is lent
        device.vram_allocated_mb = known ? std::max<std::uint64_t>(
                                               core::RoomOn(path->type, path->device_id, 0).Free() / kMegabyte, 1)
                                         : chosen[i].memory_lent_mb;
        device.cores_allocated = chosen[i].cores_lent;
        device.memory_total = device.vram_total_mb * kMegabyte;
        in_service.push_back(device);
    }
    return {};
}

void DaemonServiceImpl::GoOn() {
    {
        std::lock_guard<std::mutex> lock(capability_mutex_);
        capability_.reset();  // the devices may have been checked anew
    }
    std::lock_guard<std::mutex> lock(account_mutex_);
    if (ending_) return;
    OfflineAsRemembered();
    auto before = memory_.Get();
    if (std::none_of(before.devices.begin(), before.devices.end(), [](const auto& device) { return device.lent; })) return;
    std::vector<DeviceAllocation> in_service;
    if (const auto problem = Lend(before.devices, in_service, nullptr, true); !problem.empty()) {
        spdlog::error("This node cannot lend what it lent before: {}", problem);
        core::SetLentProblem(problem);
        return;
    }
    memory_.Change([&](core::NodeMemory& memory) {
        for (size_t i = 0; i < std::min(memory.devices.size(), before.devices.size()); ++i) {
            if (!before.devices[i].not_closed_in) memory.devices[i].not_closed_in = false;
        }
    });
    if (before.takes_part && node_client_) node_client_->OfferDevices(in_service);
}

namespace {

std::vector<core::ChosenDevice> Chosen(const google::protobuf::RepeatedPtrField<daemon::DeviceAllocation>& allocations) {
    std::vector<core::ChosenDevice> chosen;
    for (const auto& alloc : allocations) {
        chosen.push_back({alloc.device_type() == daemon::DEVICE_TYPE_GPU, alloc.device_id(), alloc.device_name(),
                          alloc.is_enabled(), alloc.vram_total_mb(), alloc.vram_allocated_mb(), alloc.cores_allocated(),
                          static_cast<int>(alloc.priority()), alloc.is_enabled() && alloc.not_closed_in()});
    }
    return chosen;
}

} // namespace

grpc::Status DaemonServiceImpl::SetAllocations(
    grpc::ServerContext* /*context*/,
    const SetAllocationsRequest* request,
    SetAllocationsResponse* response) {

    // Before the lock: an accounts service that hangs must not hold up going offline or a sign-out
    if (node_client_ && node_client_->HasAuthToken()) node_client_->RefreshAuthTokenIfDue();
    std::lock_guard<std::mutex> lock(account_mutex_);
    const auto answer = [&] {
        if (!node_client_ || !node_client_->IsRegistered()) return;
        response->set_connected_to_central(node_client_->Link().state == core::ServerLink::State::Connected);
        response->set_node_id(node_client_->GetNodeId());
    };
    const auto refuse = [&](const std::string& reason) {
        spdlog::warn("SetAllocations refused: {}", reason);
        response->set_success(false);
        response->set_error_message(core::Utf8(reason));
        answer();
        return grpc::Status::OK;
    };
    if (!node_client_) return refuse("NodeClient not initialized");
    if (ending_) return refuse(kNodeStopsRefusal);

    // The sign-in the owner has now, also for a node that takes part: its old
    // one may have run out.
    if (!request->jwt_token().empty()) {
        if (!node_client_->SignIn(request->jwt_token())) {
            return refuse("This node is registered to another account. Sign in with that account.");
        }
        ++account_changes_;
    }
    if (!node_client_->HasAuthToken()) return refuse("Sign in before you lend this machine.");

    // It counts from here on, whether the central server can be reached or not
    auto chosen = Chosen(request->allocations());
    std::vector<DeviceAllocation> in_service;
    std::string next_step;
    if (const auto problem = Lend(chosen, in_service, &next_step); !problem.empty()) return refuse(problem + next_step);
    memory_.Change([&](core::NodeMemory& memory) {
        memory.devices = std::move(chosen);
        memory.takes_part = true;  // so that its owner can already go offline while the server is asked
    });

    std::string refusal;
    node_client_->TakePart(in_service, &refusal);
    if (!refusal.empty()) return refuse("The central server refused this node: " + refusal);
    response->set_success(true);
    answer();
    return grpc::Status::OK;
}

grpc::Status DaemonServiceImpl::DisconnectFromCentral(
    grpc::ServerContext* /*context*/,
    const DisconnectFromCentralRequest* request,
    DisconnectFromCentralResponse* response) {

    if (!node_client_) {
        response->set_success(true);  // Already disconnected
        return grpc::Status::OK;
    }

    std::lock_guard<std::mutex> lock(account_mutex_);
    if (ending_) {
        response->set_error_message(kNodeStopsRefusal);
        return grpc::Status::OK;
    }
    node_client_->Disconnect();
    OfflineAsRemembered();
    if (!request->allocations().empty()) {
        memory_.Change([&](core::NodeMemory& memory) { memory.devices = Chosen(request->allocations()); });
    }
    response->set_success(true);
    return grpc::Status::OK;
}

} // namespace cyxwiz::servernode::ipc
