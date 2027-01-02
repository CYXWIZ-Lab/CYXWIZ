// A renter's jobs on this node: who gets in, which jobs train, and how each of them ends.
#include <algorithm>
#include <cctype>
#include <set>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_session.hpp>
#include <grpcpp/grpcpp.h>
#include <thread>
#include <fstream>
#include <chrono>
#include <ctime>
#include <condition_variable>
#include <functional>
#include <future>
#include <random>
#include <utility>
#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>

#include "../src/job_execution_service.h"
#include "../src/job_limits.h"
#include "../src/job_executor.h"
#include "../src/remote_dataset_fetcher.h"
#include "../src/cloud_dataset_fetcher.h"
#include "fake_cloud_gateway.h"
#include "ticket_key.h"
#include "network/dataset_file_server.h"
#include "core/arrow_dataset.h"
#include "core/child_process.h"
#include "core/graph_training_job.h"
#include "core/path_text.h"
#include "core/graph_compiler_dataset_hooks.h"
#include "../../cyxwiz-engine/tests/causal_lm_token_window_fixture.h"
#include "../../cyxwiz-engine/tests/route_qualification_test_fixture.h"
#include "../../cyxwiz-engine/tests/support/test_device_switch.h"
#include "../src/node_client.h"
#include "core/jwt_expiry.h"
#include <httplib.h>
#include "core/job_admission.h"
#include "../src/node_data_dir.h"
#include "../src/node_doctor.h"
#include "core/training_checkpoint.h"
#include "../src/core/closed_in.h"
#include "../src/core/folder_use.h"
#include "../src/core/lent_devices.h"
#include "../src/core/metrics_collector.h"
#include "../src/core/node_jobs.h"
#include "../src/core/own_programs.h"
#include "../src/node_job_route.h"
#include "../src/node_job_timing.h"
#include "core/compute_runtime_paths.h"
#include "core/debug_run_paths.h"
#include "core/training_benchmark.h"
#include "execution.grpc.pb.h"
#include "job.grpc.pb.h"
#include "reservation.grpc.pb.h"
#include "node.grpc.pb.h"
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>

#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#include <winioctl.h>
#include <aclapi.h>
#include <sddl.h>
#include <userenv.h>
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "userenv.lib")
#pragma comment(lib, "ws2_32.lib")
#else
#include <cerrno>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace cyxwiz::server_node;
using namespace cyxwiz::protocol;

// Test constants
// The central server's key for tickets
const TicketKey& ServersKey() {
    static const TicketKey key;
    return key;
}
static const std::string TEST_NODE_ID = "test_node";
static constexpr int TEST_RPC_DEADLINE_SECONDS = 12;

// A stream with a training on it. On a busy PC the 200 epochs of some tests
// take minutes; only a training that hangs may run into this.
constexpr int kTrainingSeconds = 300;

void SetRpcDeadline(grpc::ClientContext& context,
                    int seconds = TEST_RPC_DEADLINE_SECONDS) {
    context.set_deadline(
        std::chrono::system_clock::now() + std::chrono::seconds(seconds));
}

void SetStreamJobId(grpc::ClientContext& context,
                    const std::string& job_id) {
    context.AddMetadata("x-job-id", job_id);
}

// The ticket an Engine sends with every call.
void SetTicket(grpc::ClientContext& context, const std::string& ticket) {
    context.AddMetadata("authorization", "Bearer " + ticket);
}

// A variable of this process, for a while
class Variable {
public:
    Variable(const char* name, const std::filesystem::path& value)
        : name_(name), before_(cyxwiz::servernode::FolderInVariable(name)) { Set(value); }
    ~Variable() { Set(before_); }

private:
    void Set(const std::filesystem::path& value) const {
#ifdef _WIN32
        _wputenv_s(name_.c_str(), value.c_str());  // also letters that the code page lacks
#else
        value.empty() ? unsetenv(name_.c_str()) : setenv(name_.c_str(), value.c_str(), 1);
#endif
    }
    std::filesystem::path name_, before_;
};

// The node's data folder, for a while
struct DataDir : Variable {
    explicit DataDir(const std::filesystem::path& folder) : Variable("CYXWIZ_NODE_DATA_DIR", folder) {}
};

// An executor of jobs as the daemon has it: closed in, where that can be done
constexpr cyxwiz::servernode::core::JobBounds kBounds{4ull << 30, 50ull << 30};
std::shared_ptr<cyxwiz::servernode::JobExecutor> MakeExecutor(const std::filesystem::path& program = CYXWIZ_NODE_JOB) {
    auto executor = std::make_shared<cyxwiz::servernode::JobExecutor>("test_node", program);
    if (cyxwiz::servernode::core::kClosesJobsIn) executor->CloseJobsIn(kBounds);
    return executor;
}

// A file that a job may read: among the data that it brought
std::filesystem::path DataOfJob(const std::string& job_id, const char* name) {
    const auto folder = cyxwiz::servernode::NodeJobDataDir(job_id);
    std::filesystem::create_directories(folder);
    return folder / name;
}

// The Engine's side of the stream closes; the node ends the reservation on
// its own deadline (no end signal from the Engine since 2026-10-07).
bool CloseStream(grpc::ClientReaderWriter<TrainingCommand, TrainingUpdate>* stream) {
    return stream->WritesDone();
}

// A ticket as the central server gives it
std::string GenerateTestJwt(const std::string& job_id,
                            const std::string& node_id = TEST_NODE_ID,
                            int expires_in_seconds = 3600) {
    return Ticket(job_id, node_id, std::chrono::seconds(expires_in_seconds)).sign(SignedWith(ServersKey()));
}

// Test fixture for JobExecutionService
class JobExecutionServiceTest {
public:
    JobExecutionServiceTest() {
        // A verified node: its devices' route evidence is loaded, as the
        // daemon does at startup (admission refuses unverified routes).
        cyxwiz::test::InstallQualifiedRouteSnapshot();
        // The daemon records the device it activates at startup; jobs train
        // on that route whatever thread asks (NodeJobRoute).
        if (const auto* device = cyxwiz::Device::GetCurrentDevice()) {
            cyxwiz::Device::RecordProcessDevice(device->GetType(), device->GetDeviceId());
        }

        // Create service instance
        service = std::make_unique<JobExecutionServiceImpl>();
        executor = MakeExecutor();

        // Jobs train with the shared core; Central Server is not running.
        service->Initialize(executor, "localhost:50051", "test_node");
        service->SetTicketKeys({ServersKey().checks});
        service->SetLongestAbsence(std::chrono::seconds(1));

        // Start server on any free port: a fixed one collides with a node
        // running on the same machine (its daemon listens on 50052-50054)
        REQUIRE(service->StartServer("127.0.0.1:0"));
        REQUIRE(service->BoundPort() > 0);

        // Create client channel
        channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(service->BoundPort()),
                                     grpc::InsecureChannelCredentials());
        stub = JobExecutionService::NewStub(channel);

        // Wait for server to be ready
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    ~JobExecutionServiceTest() {
        service->StopServer();
    }

    std::shared_ptr<cyxwiz::servernode::JobExecutor> executor;
    std::unique_ptr<JobExecutionServiceImpl> service;
    std::shared_ptr<grpc::Channel> channel;
    std::unique_ptr<JobExecutionService::Stub> stub;
};

// A remote:// job whose graph and dataset live on the "Engine" (this test):
// the causal-LM token-window graph, its Parquet registered in the Engine's
// dataset catalog and file server.
struct RemoteGraphJob {
    std::filesystem::path work;
    std::shared_ptr<cyxwiz::ArrowDataset> dataset;
    network::DatasetFileServer files;
};

void PrepareRemoteGraphJob(RemoteGraphJob& job, JobConfig& config, int epochs, size_t copies = 1) {
    namespace fs = std::filesystem;
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    job.work = fs::temp_directory_path() / ("cyxwiz_p2p_" + config.job_id());
    std::error_code ec;
    fs::remove_all(job.work, ec);
    fs::create_directories(job.work);
    const fs::path parquet = job.work / "tokens.parquet";
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8, copies));
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    job.dataset = cyxwiz::ArrowDataset::FromParquet(parquet.string(), "tiny_causal_lm_tokens");
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.arrow_dataset = [dataset = job.dataset](const std::string& name) -> std::shared_ptr<cyxwiz::ArrowDataset> {
        return name == "tiny_causal_lm_tokens" ? dataset : nullptr;
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);

    auto graph = cyxwiz::test::LoadTokenWindowGraph(root);
    for (auto& node : graph["nodes"]) {
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataLoader)) {
            node["parameters"]["checkpoint_dir"] = (job.work / "checkpoints").string();
            node["parameters"]["early_stopping_patience"] = "0";  // it trains all its epochs, whatever comes of them
        }
    }
    config.set_model_definition(graph.dump());
    config.set_dataset_uri("remote://engine");
    config.set_epochs(epochs);
    std::string error;
    REQUIRE(job.files.RegisterJob(config.job_id(), config.model_definition(), job.work / "engine_cache", error));
}

// Plays the Engine on the training stream: serves the node's dataset file
// requests, ends the reservation once the job has finished, and returns every
// update the node sent.
std::vector<TrainingUpdate> RunAsEngine(JobExecutionServiceTest& test, const std::string& job_id,
                                        RemoteGraphJob& job, grpc::Status& status, const std::string& ticket = {}) {
    grpc::ClientContext stream_ctx;
    SetRpcDeadline(stream_ctx, kTrainingSeconds);
    SetStreamJobId(stream_ctx, job_id);
    if (!ticket.empty()) SetTicket(stream_ctx, ticket);
    auto stream = test.stub->StreamTrainingMetrics(&stream_ctx);
    std::vector<TrainingUpdate> updates;
    bool ended = false;
    TrainingUpdate update;
    while (stream->Read(&update)) {
        updates.push_back(update);
        if (update.has_dataset_file_request()) {
            job.files.HandleRequest(update.dataset_file_request(), [&stream](const DatasetFileChunk& chunk) {
                TrainingCommand command;
                *command.mutable_dataset_file_chunk() = chunk;
                return stream->Write(command);
            });
        }
        if (!ended && (update.has_complete() || update.has_error())) ended = CloseStream(stream.get());
    }
    status = stream->Finish();
    return updates;
}

// The Engine's ConnectToNode and SendJob for the job's reservation, or a later job of `reservation`;
// "" when the node takes the job.
std::string SendJobAs(JobExecutionServiceTest& test, const JobConfig& config, std::string reservation = {}) {
    if (reservation.empty()) reservation = config.job_id();
    ConnectRequest connect;
    connect.set_job_id(reservation);
    connect.set_auth_token(GenerateTestJwt(reservation));
    connect.set_engine_version("1.0.0");
    ConnectResponse connected;
    grpc::ClientContext connect_context;
    SetRpcDeadline(connect_context);
    test.stub->ConnectToNode(&connect_context, connect, &connected);

    SendJobRequest request;
    request.set_job_id(config.job_id());
    *request.mutable_config() = config;
    SendJobResponse response;
    grpc::ClientContext context;
    SetRpcDeadline(context);
    const auto status = test.stub->SendJob(&context, request, &response);
    if (!status.ok()) return status.error_message();
    return response.accepted() ? "" : response.rejection_reason();
}

JobConfig FreshRemoteJob(const std::string& job_id, int epochs, RemoteGraphJob& job, size_t copies = 1) {
    std::error_code ec;
    std::filesystem::remove_all(cyxwiz::servernode::NodeJobCheckpointDir(job_id), ec);
    JobConfig config;
    config.set_job_id(job_id);
    config.set_job_type(JOB_TYPE_TRAINING);
    config.set_batch_size(32);
    PrepareRemoteGraphJob(job, config, epochs, copies);
    return config;
}

// What the node's list says of a job.
cyxwiz::servernode::core::NodeJob Listed(const std::string& job_id) {
    return cyxwiz::servernode::core::JobsOfThisNode().Find(job_id).value_or(cyxwiz::servernode::core::NodeJob{});
}

// Its phase, and why it ended: "stopped: The reservation ended."
std::string ListedState(const std::string& job_id) {
    const auto job = Listed(job_id);
    return cyxwiz::servernode::core::JobPhaseName(job.phase) + (job.reason.empty() ? "" : ": " + job.reason);
}

// The central server, as far as a job's end reaches it.
class FakeCentral final : public NodeService::Service {
public:
    // "job <id> done", "job <id> stopped by its sender" and so on (Said), and "reservation <id> over", in the order they came
    std::atomic<int> slow_ms{0};  // before it answers that a job is done
    std::atomic<int> epochs{-1};  // of the last job it heard of
    std::atomic<double> last_loss{-1.0};

    std::vector<std::string> Reports() {
        std::lock_guard<std::mutex> lock(mutex_);
        return reports_;
    }
    // The node reports after it has told the Engine
    bool WaitFor(const std::string& report) {
        for (int i = 0; i < 400; ++i) {
            const auto reports = Reports();
            if (std::find(reports.begin(), reports.end(), report) != reports.end()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        UNSCOPED_INFO("the server heard: " << Catch::Detail::stringify(Reports()));
        return false;
    }

    // A report goes out beside the node's work: all until this one came
    std::vector<std::string> ReportsUntil(const std::string& last) {
        WaitFor(last);
        return Reports();
    }

    FakeCentral() { Start(); }
    ~FakeCentral() { Stop(); }
    // It goes away, and is there again under the same address
    void Stop() {
        server_->Shutdown(std::chrono::system_clock::now());
        server_.reset();
    }
    void Start() {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:" + std::to_string(port_), grpc::InsecureServerCredentials(), &port_);
        builder.RegisterService(this);
        builder.RegisterService(&reservations_);
        server_ = builder.BuildAndStart();
        REQUIRE(server_);
    }

    std::shared_ptr<cyxwiz::servernode::NodeClient> RegisteredNode() {
        auto node = std::make_shared<cyxwiz::servernode::NodeClient>("127.0.0.1:" + std::to_string(port_), "test_node");
        REQUIRE(node->SignIn(GenerateTestJwt("owner")));
        REQUIRE(node->TakePart({}));
        node->StartHeartbeat(1);
        return node;
    }

    grpc::Status RegisterNode(grpc::ServerContext*, const RegisterNodeRequest*, RegisterNodeResponse* response) override {
        response->set_status(STATUS_SUCCESS);
        response->set_node_id("test_node");
        response->add_ticket_keys("the key");
        return grpc::Status::OK;
    }
    grpc::Status Heartbeat(grpc::ServerContext*, const HeartbeatRequest*, HeartbeatResponse* response) override {
        response->set_status(STATUS_SUCCESS);
        response->set_keep_alive(true);
        response->add_ticket_keys("the key");
        return grpc::Status::OK;
    }

private:
    struct Reservations final : JobReservationService::Service {
        explicit Reservations(FakeCentral& central) : central(central) {}
        grpc::Status ReportJobCompleteFromNode(grpc::ServerContext*, const ReportJobCompleteFromNodeRequest* request,
                                               ReportJobCompleteFromNodeResponse* response) override {
            std::this_thread::sleep_for(std::chrono::milliseconds(central.slow_ms.load()));
            CHECK(request->success() == (request->end() == JOB_END_FINISHED));
            central.Add("job " + request->job_id() + Said(request->end()));
            central.epochs = request->epochs_completed();
            central.last_loss = request->final_metrics().count("loss") ? request->final_metrics().at("loss") : -1.0;
            response->set_status(STATUS_SUCCESS);
            return grpc::Status::OK;
        }
        grpc::Status ReportReservationEndFromNode(grpc::ServerContext*, const ReportReservationEndFromNodeRequest* request,
                                                  ReportReservationEndFromNodeResponse* response) override {
            central.Add("reservation " + request->reservation_id() + " over");
            response->set_status(STATUS_SUCCESS);
            return grpc::Status::OK;
        }
        static std::string Said(JobEnd end) {
            switch (end) {
                case JOB_END_FINISHED: return " done";
                case JOB_END_STOPPED_BY_SENDER: return " stopped by its sender";
                case JOB_END_RESERVATION_OVER: return " out of time";
                case JOB_END_STOPPED_BY_OWNER: return " stopped by the owner";
                case JOB_END_JOB_AT_FAULT: return " cannot train";
                case JOB_END_NODE_AT_FAULT: return " lost by the node";
                default: return " ended without a reason";
            }
        }
        FakeCentral& central;
    };
    void Add(std::string report) {
        std::lock_guard<std::mutex> lock(mutex_);
        reports_.push_back(std::move(report));
    }

    std::mutex mutex_;
    std::vector<std::string> reports_;
    Reservations reservations_{*this};
    int port_ = 0;
    std::unique_ptr<grpc::Server> server_;
};

// ========== Test Cases ==========

TEST_CASE("JobExecutionService - Server Startup", "[p2p][service]") {
    auto test_service = std::make_unique<JobExecutionServiceImpl>();
    test_service->Initialize(nullptr, "localhost:50051", "test_node_startup");

    SECTION("Server starts successfully") {
        REQUIRE(test_service->StartServer("127.0.0.1:0"));
        CHECK(test_service->BoundPort() > 0);
        test_service->StopServer();
        CHECK(test_service->BoundPort() == 0);
    }

    SECTION("Server rejects duplicate start") {
        REQUIRE(test_service->StartServer("127.0.0.1:0"));
        const std::string bound = "127.0.0.1:" + std::to_string(test_service->BoundPort());
        REQUIRE_FALSE(test_service->StartServer(bound));
        test_service->StopServer();
    }
}

TEST_CASE("JobExecutionService - ConnectToNode", "[p2p][connect]") {
    JobExecutionServiceTest test;

    SECTION("Connect with valid auth token") {
        ConnectRequest request;
        request.set_job_id("test_job_001");
        request.set_auth_token(GenerateTestJwt("test_job_001"));
        request.set_engine_version("1.0.0");

        ConnectResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);

        grpc::Status status = test.stub->ConnectToNode(&context, request, &response);

        REQUIRE(status.ok());
        REQUIRE(response.status() == STATUS_SUCCESS);
        REQUIRE_FALSE(response.node_id().empty());
        REQUIRE(response.has_capabilities());
        REQUIRE(response.capabilities().supported_devices_size() > 0);
    }

    SECTION("Connect with empty auth token fails") {
        ConnectRequest request;
        request.set_job_id("test_job_002");
        request.set_auth_token("");  // Empty token
        request.set_engine_version("1.0.0");

        ConnectResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);

        grpc::Status status = test.stub->ConnectToNode(&context, request, &response);

        REQUIRE(status.ok());  // gRPC call succeeds
        REQUIRE(response.status() == STATUS_ERROR);  // But auth fails
        REQUIRE(response.has_error());
    }

    SECTION("A token without the reservation is refused") {
        // The node reports the reservation's end under its id and enforces
        // its end time, so both claims are required (TOFIX118 gap 2).
        using jwt_traits = jwt::traits::nlohmann_json;
        const auto now = std::chrono::system_clock::now();
        const std::string token = jwt::create<jwt_traits>()
                                      .set_issuer("CyxWiz-Central-Server")
                                      .set_subject("test_user")
                                      .set_issued_at(now)
                                      .set_expires_at(now + std::chrono::hours(1))
                                      .set_payload_claim("job_id", std::string("test_job_004"))
                                      .set_payload_claim("node_id", std::string(TEST_NODE_ID))
                                      .sign(SignedWith(ServersKey()));
        ConnectRequest request;
        request.set_job_id("test_job_004");
        request.set_auth_token(token);
        request.set_engine_version("1.0.0");

        ConnectResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);

        REQUIRE(test.stub->ConnectToNode(&context, request, &response).ok());
        REQUIRE(response.status() == STATUS_ERROR);
        REQUIRE(response.error().code() == 401);
    }

    SECTION("A ticket of somebody else is refused, and so is every one before the node has a key") {
        const TicketKey stranger;
        ConnectRequest request;
        request.set_job_id("test_job_005");
        for (const bool has_key : {true, false}) {
            if (!has_key) test.service->SetTicketKeys({});
            request.set_auth_token(has_key ? Ticket("test_job_005", TEST_NODE_ID).sign(SignedWith(stranger))
                                           : GenerateTestJwt("test_job_005"));
            ConnectResponse response;
            grpc::ClientContext context;
            SetRpcDeadline(context);
            REQUIRE(test.stub->ConnectToNode(&context, request, &response).ok());
            CHECK(response.status() == STATUS_ERROR);
            CHECK(response.error().code() == 401);
        }
    }

    SECTION("A message larger than a graph is turned away before anybody reads it") {
        ConnectRequest request;
        request.set_job_id("test_job_006");
        request.set_auth_token(std::string(20 * 1024 * 1024, 'x'));
        ConnectResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);
        CHECK(test.stub->ConnectToNode(&context, request, &response).error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED);
    }

    SECTION("Node capabilities are populated") {
        ConnectRequest request;
        request.set_job_id("test_job_003");
        request.set_auth_token(GenerateTestJwt("test_job_003"));
        request.set_engine_version("1.0.0");

        ConnectResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);

        test.stub->ConnectToNode(&context, request, &response);

        auto& caps = response.capabilities();
        REQUIRE(caps.max_memory() > 0);
        REQUIRE(caps.max_batch_size() > 0);
        REQUIRE(caps.supported_optimizers_size() > 0);
        REQUIRE(caps.supports_checkpointing());
    }
}

struct RestoreJobLimits {
    ~RestoreJobLimits() {
        cyxwiz::servernode::SetJobLimits(true, 2);
        cyxwiz::servernode::JobLimits().offline_since = 0;
        cyxwiz::servernode::JobLimits().checking_devices = false;
    }
};

TEST_CASE("The owner's limits decide which jobs a node takes", "[p2p][job]") {
    JobExecutionServiceTest test;
    RestoreJobLimits restore;

    // Connects as the holder of `job_id`'s reservation and sends that job.
    const auto send = [&](const std::string& job_id) {
        ConnectRequest connect;
        connect.set_job_id(job_id);
        connect.set_auth_token(GenerateTestJwt(job_id));
        ConnectResponse connected;
        grpc::ClientContext connect_context;
        SetRpcDeadline(connect_context);
        REQUIRE(test.stub->ConnectToNode(&connect_context, connect, &connected).ok());

        SendJobRequest request;
        request.set_job_id(job_id);
        request.mutable_config()->set_job_id(job_id);
        request.mutable_config()->set_job_type(JOB_TYPE_TRAINING);
        request.mutable_config()->set_epochs(1);
        request.mutable_config()->set_batch_size(1);
        request.mutable_config()->set_model_definition("{}");
        request.mutable_config()->set_dataset_uri("remote://engine");
        SendJobResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);
        REQUIRE(test.stub->SendJob(&context, request, &response).ok());
        return response;
    };

    cyxwiz::servernode::SetJobLimits(true, 1);
    CHECK(send("limit_a").accepted());
    const auto full = send("limit_b");
    CHECK_FALSE(full.accepted());
    CHECK(full.rejection_reason() == "Node at capacity: it takes 1 job at once and has 1. Try again when one ends.");
    // An Engine that lost the connection sends its job again
    CHECK(send("limit_a").accepted());

    // The owner allows one more while the node runs
    cyxwiz::servernode::SetJobLimits(true, 2);
    CHECK(send("limit_b").accepted());
    CHECK_FALSE(send("limit_c").accepted());

    cyxwiz::servernode::SetJobLimits(false, 5);
    const auto closed = send("limit_c");
    CHECK_FALSE(closed.accepted());
    CHECK(closed.rejection_reason() == cyxwiz::servernode::kNodeTakesNoJobsRefusal);

    cyxwiz::servernode::SetJobLimits(true, 5);
    auto& limits = cyxwiz::servernode::JobLimits();
    limits.checking_devices = true;
    CHECK(send("limit_c").rejection_reason() == cyxwiz::servernode::kNodeChecksDevicesRefusal);
    limits.checking_devices = false;

    // Offline since ten minutes ago: this reservation is newer. A minute ago: the two
    // clocks may be that far apart, so it may have been there first
    const auto now = static_cast<std::int64_t>(std::time(nullptr));
    limits.offline_since = now - 600;
    CHECK(send("limit_c").rejection_reason() == cyxwiz::servernode::kNodeOfflineRefusal);
    limits.offline_since = now - 60;
    CHECK(send("limit_c").accepted());
}

TEST_CASE("JobExecutionService - SendJob", "[p2p][job]") {
    JobExecutionServiceTest test;

    // First connect
    ConnectRequest conn_req;
    conn_req.set_job_id("test_job_004");
    conn_req.set_auth_token(GenerateTestJwt("test_job_004"));
    conn_req.set_engine_version("1.0.0");

    ConnectResponse conn_resp;
    grpc::ClientContext conn_ctx;
    SetRpcDeadline(conn_ctx);
    test.stub->ConnectToNode(&conn_ctx, conn_req, &conn_resp);

    SECTION("Send job with inline dataset") {
        SendJobRequest request;
        request.set_job_id("test_job_004");

        auto* config = request.mutable_config();
        config->set_job_id("test_job_004");
        config->set_job_type(JOB_TYPE_TRAINING);
        config->set_epochs(10);
        config->set_batch_size(32);
        config->set_model_definition("{\"layers\": [64, 32, 10]}");
        config->set_dataset_uri("remote://engine");

        SendJobResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);

        grpc::Status status = test.stub->SendJob(&context, request, &response);

        REQUIRE(status.ok());
        REQUIRE(response.status() == STATUS_SUCCESS);
        REQUIRE(response.accepted());
        REQUIRE(response.estimated_start_time() > 0);
    }

    SECTION("A job that names data of the node's computer is refused") {
        const auto uri = GENERATE(as<std::string>{}, "", "file:///etc/hosts", "file://C:/Users/owner/data.parquet",
                                  "C:/Users/owner/data.parquet", "http://localhost/data.parquet");
        const bool beside_the_config = GENERATE(false, true);
        const bool inline_data = GENERATE(false, true);
        SendJobRequest request;
        request.set_job_id("test_job_005");
        auto* config = request.mutable_config();
        config->set_job_id("test_job_005");
        config->set_job_type(JOB_TYPE_TRAINING);
        if (beside_the_config) request.set_dataset_uri(uri);
        else config->set_dataset_uri(uri);
        if (inline_data) request.set_initial_dataset(std::string(1024, 'D'));

        SendJobResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);
        REQUIRE(test.stub->SendJob(&context, request, &response).ok());
        INFO(uri);
        CHECK_FALSE(response.accepted());
        CHECK(response.rejection_reason() ==
              "This node trains only on data that the Engine sends, not on files of its own computer.");
    }

    SECTION("Refused before start when the job does not fit what the owner lends") {
        namespace core = cyxwiz::servernode::core;
        const auto route = cyxwiz::servernode::NodeJobRoute();
        REQUIRE(route.has_value());
        constexpr std::uint64_t kGigabyte = 1024ull * 1024 * 1024;
        struct Forget {
            ~Forget() {
                core::SetLentPaths({});
                core::SetNodeDeviceMemory({});
            }
        } forget;
        core::SetNodeDeviceMemory({{route->type, route->device_id, 8 * kGigabyte}});
        SendJobRequest request;
        request.set_job_id("test_job_007");
        auto* config = request.mutable_config();
        config->set_job_id("test_job_007");
        config->set_job_type(JOB_TYPE_TRAINING);
        config->set_estimated_memory(3 * kGigabyte);  // measured by the Engine
        request.set_dataset_uri("remote://engine");

        SendJobResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);
        REQUIRE(test.stub->SendJob(&context, request, &response).ok());
        INFO(response.rejection_reason());
        CHECK(response.accepted());

        // The owner lends 2 GB of it
        core::SetLentPaths({{route->type, route->device_id, true, 2048}});
        request.set_job_id("test_job_008");
        config->set_job_id("test_job_008");
        SendJobResponse refused;
        grpc::ClientContext again;
        SetRpcDeadline(again);
        REQUIRE(test.stub->SendJob(&again, request, &refused).ok());
        INFO(refused.rejection_reason());
        CHECK_FALSE(refused.accepted());
        CHECK(refused.rejection_reason().rfind("Out of memory: ", 0) == 0);
        CHECK(refused.rejection_reason().find("has 2.0 GB lent by its owner") != std::string::npos);
    }

    SECTION("Refused before start when the node's route is not verified") {
        cyxwiz::ClearRouteQualificationSnapshot();
        SendJobRequest request;
        request.set_job_id("test_job_006");
        auto* config = request.mutable_config();
        config->set_job_id("test_job_006");
        config->set_job_type(JOB_TYPE_TRAINING);
        request.set_dataset_uri("remote://engine");

        SendJobResponse response;
        grpc::ClientContext context;
        SetRpcDeadline(context);
        grpc::Status status = test.stub->SendJob(&context, request, &response);
        cyxwiz::test::InstallQualifiedRouteSnapshot();

        REQUIRE(status.ok());
        CHECK_FALSE(response.accepted());
        INFO(response.rejection_reason());
        CHECK(response.rejection_reason().rfind("Device problem: ", 0) == 0);
        CHECK(response.rejection_reason().find("not verified") != std::string::npos);
    }
}

TEST_CASE("JobExecutionService - StreamTrainingMetrics", "[p2p][streaming]") {
    JobExecutionServiceTest test;

    // Connect first
    ConnectRequest conn_req;
    conn_req.set_job_id("test_job_stream");
    conn_req.set_auth_token(GenerateTestJwt("test_job_stream"));
    conn_req.set_engine_version("1.0.0");

    ConnectResponse conn_resp;
    grpc::ClientContext conn_ctx;
    SetRpcDeadline(conn_ctx);
    test.stub->ConnectToNode(&conn_ctx, conn_req, &conn_resp);

    // Send job
    SendJobRequest job_req;
    job_req.set_job_id("test_job_stream");
    auto* config = job_req.mutable_config();
    config->set_job_id("test_job_stream");
    config->set_job_type(JOB_TYPE_TRAINING);
    config->set_batch_size(32);
    RemoteGraphJob remote;
    PrepareRemoteGraphJob(remote, *config, 3);  // short run

    SendJobResponse job_resp;
    grpc::ClientContext job_ctx;
    SetRpcDeadline(job_ctx);
    grpc::Status job_status = test.stub->SendJob(&job_ctx, job_req, &job_resp);

    REQUIRE(job_status.ok());
    REQUIRE(job_resp.accepted());

    SECTION("Receive training progress updates") {
        grpc::Status status;
        const auto updates = RunAsEngine(test, "test_job_stream", remote, status);

        int progress_updates = 0;
        bool batch_position_seen = false;  // P4c: live batch position
        int checkpoint_updates = 0;
        bool got_completion = false;
        bool updates_are_valid = true;
        bool fetched_dataset = false;

        for (const auto& update : updates) {
            fetched_dataset = fetched_dataset || update.has_dataset_file_request();
            updates_are_valid =
                updates_are_valid &&
                update.job_id() == "test_job_stream" &&
                update.timestamp() > 0;

            if (update.has_progress()) {
                progress_updates++;
                auto& prog = update.progress();
                batch_position_seen = batch_position_seen ||
                                      (prog.total_batches() > 0 && prog.current_batch() > 0 &&
                                       prog.current_batch() <= prog.total_batches());

                updates_are_valid =
                    updates_are_valid &&
                    prog.current_epoch() > 0 &&
                    prog.total_epochs() == 3 &&
                    prog.progress_percentage() >= 0.0 &&
                    prog.progress_percentage() <= 1.0 &&
                    prog.metrics().count("loss") > 0 &&
                    prog.metrics().count("accuracy") > 0 &&
                    prog.gpu_usage() >= 0.0 &&
                    prog.gpu_usage() <= 1.0;
            }
            else if (update.has_checkpoint()) {
                checkpoint_updates++;
                auto& ckpt = update.checkpoint();
                updates_are_valid =
                    updates_are_valid &&
                    ckpt.epoch() > 0 &&
                    !ckpt.checkpoint_hash().empty();
            }
            else if (update.has_complete()) {
                got_completion = true;
                auto& complete = update.complete();
                updates_are_valid =
                    updates_are_valid &&
                    complete.success() &&
                    !complete.weights_location().empty() &&
                    complete.total_epochs_completed() == 3;
                // Where the time went and what ran it (TOFIX118 P3 S4).
                const auto& timing = complete.timing();
                INFO("transfer " << timing.transfer_seconds() << " prepare " << timing.prepare_seconds()
                                 << " train " << timing.train_seconds() << " wall " << timing.wall_seconds());
                CHECK(timing.transfer_seconds() > 0.0);
                CHECK(timing.prepare_seconds() > 0.0);
                CHECK(timing.train_seconds() > 0.0);
                CHECK(timing.wall_seconds() >= timing.transfer_seconds() + timing.prepare_seconds() +
                                                   timing.train_seconds() + timing.save_seconds() - 1e-9);
                CHECK(timing.goodput() > 0.0);
                CHECK(timing.goodput() <= 1.0);
                CHECK(timing.samples_trained() > 0);
                CHECK(timing.tokens_trained() > 0);
                CHECK(timing.tokens_per_second() > 0.0);
                CHECK(complete.environment().fingerprint().size() == 64);
            }
        }

        REQUIRE(status.ok());
        REQUIRE(fetched_dataset);
        REQUIRE(updates_are_valid);
        REQUIRE(progress_updates > 0);
        CHECK(batch_position_seen);
        CHECK(checkpoint_updates > 0);  // P4e-3: epoch-end resume checkpoints reach the Engine
        REQUIRE(got_completion);
    }

    SECTION("Send pause command") {
        grpc::ClientContext stream_ctx;
        SetRpcDeadline(stream_ctx);
        SetStreamJobId(stream_ctx, "test_job_stream");
        auto stream = test.stub->StreamTrainingMetrics(&stream_ctx);

        // Send pause command
        TrainingCommand pause_cmd;
        pause_cmd.set_pause(true);
        bool pause_written = stream->Write(pause_cmd);

        // Wait a bit
        std::this_thread::sleep_for(std::chrono::milliseconds(200));

        // Send resume command
        TrainingCommand resume_cmd;
        resume_cmd.set_pause(false);
        bool resume_written = stream->Write(resume_cmd);
        bool stream_closed = CloseStream(stream.get());

        // Read some updates
        TrainingUpdate update;
        int updates_received = 0;
        while (stream->Read(&update)) {
            updates_received++;
        }

        grpc::Status status = stream->Finish();

        REQUIRE(pause_written);
        REQUIRE(resume_written);
        REQUIRE(stream_closed);
        REQUIRE(status.ok());
        REQUIRE(updates_received > 0);
    }

    SECTION("Send stop command") {
        grpc::ClientContext stream_ctx;
        SetRpcDeadline(stream_ctx);
        SetStreamJobId(stream_ctx, "test_job_stream");
        auto stream = test.stub->StreamTrainingMetrics(&stream_ctx);

        // Send stop command
        TrainingCommand stop_cmd;
        stop_cmd.set_stop(true);
        bool stop_written = stream->Write(stop_cmd);
        bool stream_closed = CloseStream(stream.get());

        // Training should end
        TrainingUpdate update;
        bool stream_ended = false;
        while (stream->Read(&update)) {
            // May receive a few more updates before stopping
            if (update.has_complete()) {
                stream_ended = true;
            }
        }

        auto status = stream->Finish();

        // Stream should close cleanly
        REQUIRE(stop_written);
        REQUIRE(stream_closed);
        REQUIRE(status.ok());
        REQUIRE(stream_ended);
    }
}

TEST_CASE("Two jobs that run together each report to their own Engine", "[p2p][concurrent]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RestoreJobLimits restore;
    cyxwiz::servernode::SetJobLimits(true, 2);

    const std::pair<const char*, int> jobs[] = {{"together_long", 40}, {"together_short", 2}};
    RemoteGraphJob files[2];
    for (int i = 0; i < 2; ++i) {
        auto config = FreshRemoteJob(jobs[i].first, jobs[i].second, files[i]);
        config.set_name(std::string("graph ") + jobs[i].first);
        REQUIRE(SendJobAs(test, config) == "");
        CHECK(ListedState(jobs[i].first) == "waiting");
    }

    std::vector<TrainingUpdate> updates[2];
    grpc::Status status[2];
    std::vector<std::thread> engines;
    for (int i = 0; i < 2; ++i) {
        // Two Engines on one connection: each shows its ticket, as every Engine does
        engines.emplace_back([&, i] {
            updates[i] = RunAsEngine(test, jobs[i].first, files[i], status[i], GenerateTestJwt(jobs[i].first));
        });
    }
    for (auto& engine : engines) engine.join();

    for (int i = 0; i < 2; ++i) {
        INFO(jobs[i].first << ": " << status[i].error_message());
        REQUIRE(status[i].ok());
        int ends = 0;
        int last_epoch = 0;
        bool only_its_own = true;
        for (const auto& update : updates[i]) {
            only_its_own = only_its_own && update.job_id() == jobs[i].first;
            if (update.has_progress()) last_epoch = update.progress().current_epoch();
            if (!update.has_complete()) continue;
            ++ends;
            CHECK(update.complete().success());
            CHECK(update.complete().total_epochs_completed() == last_epoch);
        }
        CHECK(only_its_own);
        CHECK(ends == 1);
        // The long one may stop early, once it no longer improves
        CHECK((i == 0 ? last_epoch > jobs[1].second : last_epoch == jobs[1].second));

        const auto listed = Listed(jobs[i].first);
        CHECK(ListedState(jobs[i].first) == "finished");
        CHECK(listed.name == std::string("graph ") + jobs[i].first);
        CHECK(listed.reservation == jobs[i].first);
        CHECK_FALSE(listed.sender.empty());
        CHECK_FALSE(listed.device.empty());
        CHECK(listed.path.find(" device ") != std::string::npos);
        CHECK(listed.last.epoch == last_epoch);
        REQUIRE(listed.losses.size() == static_cast<std::size_t>(last_epoch));
        CHECK(listed.last.loss == listed.losses.back());
        CHECK(listed.progress == 1.0);
        CHECK(listed.data_seconds > 0.0);
        CHECK(listed.received_at <= listed.started_at);
        CHECK(listed.started_at <= listed.ended_at);
        if (i == 0) {  // it ended last
            CHECK(central.epochs == last_epoch);
            CHECK(central.last_loss == listed.last.loss);
        }
    }
    // The central server hears of each once; the short one ended first
    CHECK(central.ReportsUntil("reservation together_long over") ==
          std::vector<std::string>{"job together_short done", "reservation together_short over", "job together_long done",
                                   "reservation together_long over"});
}

TEST_CASE("A job sent again takes over from its earlier stream", "[p2p][resume]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files;
    const auto config = FreshRemoteJob("sent_again", 200, files);
    REQUIRE(SendJobAs(test, config) == "");

    grpc::ClientContext first_context;
    SetRpcDeadline(first_context, kTrainingSeconds);
    SetStreamJobId(first_context, "sent_again");
    auto first = test.stub->StreamTrainingMetrics(&first_context);
    TrainingUpdate update;
    bool training = false;
    while (!training && first->Read(&update)) {
        if (update.has_dataset_file_request()) {
            files.files.HandleRequest(update.dataset_file_request(), [&](const DatasetFileChunk& chunk) {
                TrainingCommand command;
                *command.mutable_dataset_file_chunk() = chunk;
                return first->Write(command);
            });
        }
        training = update.has_progress();
    }
    REQUIRE(training);

    // The Engine starts over while the node still holds its first stream: that
    // one ends at once, and neither the reservation nor the new job with it.
    REQUIRE(SendJobAs(test, config) == "");
    bool first_reported_an_end = false;
    while (first->Read(&update)) first_reported_an_end = first_reported_an_end || update.has_complete();
    CHECK_FALSE(first->Finish().ok());
    CHECK_FALSE(first_reported_an_end);

    grpc::Status status;
    const auto updates = RunAsEngine(test, "sent_again", files, status);
    // It goes on from what the first run trained, on data it fetched again. A
    // fresh start would report the first batch of the first epoch; stopped right
    // after that batch, the next run reports the epoch without one of its own
    const auto progress = std::find_if(updates.begin(), updates.end(), [](const auto& u) { return u.has_progress(); });
    REQUIRE(progress != updates.end());
    CHECK_FALSE((progress->progress().current_epoch() == 1 && progress->progress().current_batch() == 1));
    INFO(status.error_message());
    CHECK(status.ok());
    REQUIRE_FALSE(updates.empty());
    const auto end = std::find_if(updates.begin(), updates.end(), [](const auto& u) { return u.has_complete() || u.has_error(); });
    REQUIRE(end != updates.end());
    INFO(end->error().error_message());
    REQUIRE(end->has_complete());
    CHECK(end->complete().success());
    // Nothing of the first run reached the central server
    CHECK(central.ReportsUntil("reservation sent_again over") ==
          std::vector<std::string>{"job sent_again done", "reservation sent_again over"});
}

namespace {

struct LendAll {
    ~LendAll() {
        cyxwiz::servernode::core::SetLentPaths({});
        cyxwiz::servernode::core::SetNodeDeviceMemory({});
    }
};

// An open stream of a job, read by hand.
struct EngineStream {
    grpc::ClientContext context;
    std::unique_ptr<grpc::ClientReaderWriter<TrainingCommand, TrainingUpdate>> stream;
    TrainingUpdate update;
    EngineStream(JobExecutionServiceTest& test, const std::string& job_id) {
        SetRpcDeadline(context, kTrainingSeconds);
        SetStreamJobId(context, job_id);
        stream = test.stub->StreamTrainingMetrics(&context);
    }
    void SendData(RemoteGraphJob& files) {
        files.files.HandleRequest(update.dataset_file_request(), [&](const DatasetFileChunk& chunk) {
            TrainingCommand command;
            *command.mutable_dataset_file_chunk() = chunk;
            return stream->Write(command);
        });
    }
    // Reads on, sending the data the node asks for, until `found` holds
    bool Until(RemoteGraphJob& files, const std::function<bool(const TrainingUpdate&)>& found) {
        while (stream->Read(&update)) {
            if (update.has_dataset_file_request()) SendData(files);
            if (found(update)) return true;
        }
        return false;
    }
    // Reads until the node asks for data, and leaves it waiting
    bool AsksForData() {
        while (stream->Read(&update)) {
            if (update.has_dataset_file_request()) return true;
        }
        return false;
    }
    bool Stop() {
        TrainingCommand command;
        command.set_stop(true);
        return stream->Write(command);
    }
    bool SendNext(const JobConfig& job) {
        TrainingCommand command;
        *command.mutable_new_job_config() = job;
        return stream->Write(command);
    }
};

bool Progress(const TrainingUpdate& update) { return update.has_progress(); }
bool Ended(const TrainingUpdate& update) { return update.has_complete() || update.has_error(); }

// A job that is still in its first epoch when a test stops it, on a fast machine too
constexpr size_t kLongEpochs = 1500;

// Written when the job stopped, inside an epoch; each epoch's end writes one too (batch 0)
bool KeptACheckpoint(const std::string& job_id) {
    const auto last = cyxwiz::FindRunCheckpoint(cyxwiz::servernode::NodeJobCheckpointDir(job_id),
                                                cyxwiz::RunCheckpoint::LatestResume);
    if (!last) return false;
    const std::string name = std::filesystem::path(*last).filename().string();  // resume-<epoch>-<batch>
    return std::stoi(name.substr(name.rfind('-') + 1)) > 0;
}

bool KeptAModel(const std::string& job_id) {
    return std::filesystem::exists(cyxwiz::servernode::NodeJobModelDir(job_id));
}

}  // namespace

TEST_CASE("A job trains in a data folder with any letters in its name", "[p2p][data]") {
    namespace fs = std::filesystem;
    const auto name = GENERATE(as<std::u8string>{}, u8"J\u00FCrgen", u8"\u6771\u4EAC \u0141\u00F3d\u017A");
    const fs::path work = fs::temp_directory_path() / (u8"cyxwiz " + name);
    std::error_code ec;
    fs::remove_all(work, ec);
    {
        const DataDir data_dir(work);
        JobExecutionServiceTest test;
        RemoteGraphJob files;
        REQUIRE(SendJobAs(test, FreshRemoteJob("any_letters", 2, files)) == "");
        EngineStream engine(test, "any_letters");
        std::string checkpoint_hash;
        REQUIRE(engine.Until(files, [&](const TrainingUpdate& update) {
            if (update.has_checkpoint()) checkpoint_hash = update.checkpoint().checkpoint_hash();
            return Ended(update);
        }));
        INFO(engine.update.error().error_message());
        CHECK(engine.update.complete().success());
        CHECK(checkpoint_hash.size() == 64);
        CHECK(KeptAModel("any_letters"));

        DownloadRequest request;
        request.set_job_id("any_letters");
        grpc::ClientContext context;
        SetRpcDeadline(context);
        SetTicket(context, GenerateTestJwt("any_letters"));
        auto weights = test.stub->DownloadWeights(&context, request);
        WeightsChunk chunk;
        std::size_t bytes = 0;
        while (weights->Read(&chunk)) bytes += chunk.data().size();
        CHECK(weights->Finish().ok());
        CHECK(bytes > 0);
    }
    fs::remove_all(work, ec);
}

#ifdef _WIN32
TEST_CASE("An error on the way ends the job, not the node", "[p2p][data]") {
    // The data folder is the user's temporary folder, and that is gone
    struct NoTempFolder {
        std::wstring before[2] = {_wgetenv(L"TMP"), _wgetenv(L"TEMP")};
        NoTempFolder() {
            for (const wchar_t* name : {L"TMP", L"TEMP"}) _wputenv_s(name, L"Z:\\not\\there");
        }
        ~NoTempFolder() {
            _wputenv_s(L"TMP", before[0].c_str());
            _wputenv_s(L"TEMP", before[1].c_str());
        }
    };
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files, next_files;
    const auto next = FreshRemoteJob("after_the_error", 2, next_files);
    REQUIRE(SendJobAs(test, FreshRemoteJob("on_the_way", 2, files)) == "");
    EngineStream engine(test, "on_the_way");
    {
        const DataDir none({});
        const NoTempFolder gone;
        REQUIRE(engine.Until(files, Ended));
        CHECK(cyxwiz::servernode::DiskProblem() == "the disk for the data of jobs does not answer");
    }
    REQUIRE(engine.update.has_error());
    CHECK(engine.update.error().error_code() == "INTERNAL");
    CHECK(engine.update.error().recoverable());
    CHECK(ListedState("on_the_way").find("failed: ") == 0);
    CHECK(central.WaitFor("job on_the_way lost by the node"));

    // The reservation goes on
    REQUIRE(engine.SendNext(next));
    REQUIRE(engine.Until(next_files, Ended));
    INFO(engine.update.error().error_message());
    CHECK(engine.update.complete().success());
}
#endif

TEST_CASE("A model that cannot be saved is said, and the job goes on from its checkpoint", "[p2p][resume]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    // No folder for models can be made where a file has its name
    const auto models = cyxwiz::servernode::NodeDataRoot() / "models";
    std::error_code ec;
    std::filesystem::remove_all(models, ec);
    std::filesystem::create_directories(models.parent_path());
    std::ofstream(models) << "in the way";

    RemoteGraphJob files;
    const auto config = FreshRemoteJob("not_saved", 2, files);
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream engine(test, "not_saved");
    REQUIRE(engine.Until(files, Ended));
    std::filesystem::remove(models, ec);
    REQUIRE(engine.update.has_error());
    CHECK(engine.update.error().error_code() == "INTERNAL");
    CHECK(engine.update.error().error_message().find("could not save the model") != std::string::npos);
    CHECK(engine.update.error().recoverable());
    CHECK(ListedState("not_saved").find("failed: ") == 0);
    CHECK(central.WaitFor("job not_saved lost by the node"));
    const auto checkpoints = cyxwiz::servernode::NodeJobCheckpointDir("not_saved");
    REQUIRE(cyxwiz::FindRunCheckpoint(checkpoints, cyxwiz::RunCheckpoint::LatestResume));

    // Sent again, it has nothing left to train, and gives its model and what the training came to
    REQUIRE(engine.SendNext(config));
    REQUIRE(engine.Until(files, Ended));
    INFO(engine.update.error().error_message());
    CHECK(engine.update.complete().success());
    CHECK(engine.update.complete().total_epochs_completed() == 2);
    CHECK(engine.update.complete().final_metrics().at("loss") > 0.0);
    CHECK(KeptAModel("not_saved"));
    for (int i = 0; i < 100 && std::filesystem::exists(checkpoints); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK_FALSE(std::filesystem::exists(checkpoints));
}

TEST_CASE("A job whose Engine never comes for it leaves", "[p2p][job]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("never_fetched", 2, files)) == "");
    const auto now = static_cast<int64_t>(std::time(nullptr));
    test.service->CleanUp(now + 30);
    CHECK(ListedState("never_fetched") == "waiting");
    test.service->CleanUp(now + 90);
    CHECK(ListedState("never_fetched") == "stopped: Its Engine sent the job and did not come back for it.");
    CHECK(test.service->ReservedUntil(true) == 0);
}

TEST_CASE("The next job does not wait for the central server", "[p2p][reservation]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files[3];
    JobConfig jobs[3];
    for (int i = 0; i < 3; ++i) jobs[i] = FreshRemoteJob("unheard_" + std::to_string(i), 2, files[i]);
    REQUIRE(SendJobAs(test, jobs[0]) == "");
    EngineStream engine(test, "unheard_0");

    central.slow_ms = 3000;
    REQUIRE(engine.Until(files[0], Ended));
    const auto ended = std::chrono::steady_clock::now();
    REQUIRE(engine.SendNext(jobs[1]));
    REQUIRE(engine.Until(files[1], [](const TrainingUpdate& update) { return update.job_id() == "unheard_1"; }));
    CHECK(std::chrono::steady_clock::now() - ended < std::chrono::milliseconds(1500));
    CHECK(central.WaitFor("job unheard_0 done"));

    // It goes away, and hears of the job when it is back: once
    central.slow_ms = 0;
    central.Stop();
    REQUIRE(engine.Until(files[1], Ended));
    REQUIRE(engine.update.complete().success());
    REQUIRE(engine.SendNext(jobs[2]));
    REQUIRE(engine.Until(files[2], Ended));
    REQUIRE(engine.update.complete().success());
    central.Start();
    CHECK(central.WaitFor("job unheard_2 done"));
    CloseStream(engine.stream.get());
    CHECK(central.ReportsUntil("reservation unheard_0 over") ==
          std::vector<std::string>{"job unheard_0 done", "job unheard_1 done", "job unheard_2 done", "reservation unheard_0 over"});
}

TEST_CASE("A reservation whose Engine left ends at its time, also when the computer slept", "[p2p][reservation]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    test.service->SetLongestAbsence(std::chrono::hours(48));
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("slept", 2, files)) == "");
    EngineStream engine(test, "slept");
    REQUIRE(engine.Until(files, Ended));
    CloseStream(engine.stream.get());
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    CHECK(test.service->ReservedUntil(true) > 0);  // it keeps its place

    test.service->SetClockAhead(std::chrono::hours(24));
    CHECK(central.WaitFor("reservation slept over"));
    CHECK(test.service->ReservedUntil(true) == 0);
}

TEST_CASE("The machine is measured while somebody looks or it is busy, and only then", "[metrics]") {
    using namespace std::chrono_literals;
    cyxwiz::servernode::core::MetricsCollector collector;
    std::atomic<bool> busy{false}, ends{false};
    collector.MeasureWhile([&] { return busy.load(); });
    collector.StartCollection();
    std::thread work([&] { while (!ends) {} });  // so that the processor has a use
    std::this_thread::sleep_for(1500ms);
    CHECK(collector.Measured() == 0);

    // The first look waits for new figures
    const auto asked = std::chrono::steady_clock::now();
    const auto first = collector.GetCurrentMetrics();
    CHECK(std::chrono::steady_clock::now() - asked < 2s);
    CHECK(collector.Measured() == 1);
    CHECK(first.cpu_usage > 0.0f);
    CHECK(first.ram_used_bytes > 0);
    CHECK(first.ram_used_bytes < first.ram_total_bytes);
    for (const auto& gpu : first.gpus) {
        INFO(gpu.name << ": use " << gpu.usage_3d << (gpu.usage_known ? "" : " (not said)") << ", memory "
                      << gpu.vram_used_bytes << " of " << gpu.vram_total_bytes);
        CHECK(gpu.usage_3d <= 1.0f);
        CHECK(gpu.vram_used_bytes <= gpu.vram_total_bytes);
    }

    // It goes on for a while: who looked looks again. The list of the cards is no look
    for (int i = 0; i < 80; ++i) {
        CHECK(collector.Cards().size() == first.gpus.size());
        std::this_thread::sleep_for(100ms);
    }
    const int after_the_look = collector.Measured();
    CHECK(after_the_look >= 4);
    CHECK(after_the_look <= 7);
    std::this_thread::sleep_for(2s);
    CHECK(collector.Measured() == after_the_look);

    busy = true;
    std::this_thread::sleep_for(3500ms);
    CHECK(collector.Measured() >= after_the_look + 2);
    ends = true;
    work.join();
    collector.StopCollection();

    // To stop does not wait for the next second. Other programs can hold it up once, not three times
    std::chrono::steady_clock::duration quickest = 1h;
    for (int i = 0; i < 3; ++i) {
        collector.StartCollection();
        std::this_thread::sleep_for(300ms);
        const auto stop = std::chrono::steady_clock::now();
        collector.StopCollection();
        quickest = std::min(quickest, std::chrono::steady_clock::now() - stop);
    }
    CHECK(quickest < 500ms);
}

TEST_CASE("The thread that measures looks now and then, also while nobody asks", "[metrics]") {
    using namespace std::chrono_literals;
    cyxwiz::servernode::core::MetricsCollector collector;
    collector.StartCollection();
    std::atomic<int> looks{0};
    std::atomic<bool> hangs{false}, in_it{false};
    collector.LookEvery(1s, [&] {
        ++looks;
        in_it = true;
        while (hangs) std::this_thread::sleep_for(10ms);
        in_it = false;
    });
    std::this_thread::sleep_for(4500ms);
    CHECK(looks >= 2);
    CHECK(looks <= 4);
    CHECK(collector.Measured() == 0);

    // One that hangs holds up who asks for two seconds, and no longer
    hangs = true;
    while (!in_it) std::this_thread::sleep_for(10ms);
    const auto asked = std::chrono::steady_clock::now();
    collector.GetCurrentMetrics();
    CHECK(std::chrono::steady_clock::now() - asked < 5s);
    std::thread later([&] {
        std::this_thread::sleep_for(300ms);
        hangs = false;
    });
    collector.LookEvery({}, {});
    CHECK_FALSE(in_it);  // whom it asks can go now
    later.join();
    const int before = looks;
    std::this_thread::sleep_for(1500ms);
    CHECK(looks == before);
    collector.StopCollection();
}

TEST_CASE("A job's time does not count the jobs before it", "[p2p][timing]") {
    JobExecutionServiceTest test;
    RemoteGraphJob first_files, second_files;
    const auto second = FreshRemoteJob("timed_2", 2, second_files);
    REQUIRE(SendJobAs(test, FreshRemoteJob("timed_1", 2, first_files)) == "");
    EngineStream engine(test, "timed_1");
    REQUIRE(engine.Until(first_files, Ended));
    std::this_thread::sleep_for(std::chrono::seconds(4));
    const auto sent = std::chrono::steady_clock::now();
    REQUIRE(engine.SendNext(second));
    REQUIRE(engine.Until(second_files, Ended));
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - sent).count();
    REQUIRE(engine.update.complete().success());
    CHECK(engine.update.complete().timing().wall_seconds() <= took + 0.1);
}

TEST_CASE("Short epochs report once each, ten a second at most, and the last one always", "[p2p][streaming]") {
    using Clock = std::chrono::steady_clock;
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("short_epochs", 60, files)) == "");
    EngineStream engine(test, "short_epochs");
    int reports = 0;
    std::vector<int> epochs;  // the points of the Engine's curve
    Clock::time_point first;
    REQUIRE(engine.Until(files, [&](const TrainingUpdate& update) {
        if (update.has_progress()) {
            if (reports++ == 0) first = Clock::now();
            const int epoch = update.progress().current_epoch();
            if (epoch > 0 && (epochs.empty() || epochs.back() != epoch)) epochs.push_back(epoch);
        }
        return Ended(update);
    }));
    const double seconds = std::chrono::duration<double>(Clock::now() - first).count();
    INFO(reports << " reports of " << epochs.size() << " epochs in " << seconds << " s");
    CHECK(engine.update.complete().success());
    const auto at_least = std::min(40, static_cast<int>(seconds * 3));  // some of the quickest are left out
    CHECK(static_cast<int>(epochs.size()) >= at_least);
    CHECK(static_cast<int>(epochs.size()) <= 3 + static_cast<int>(seconds * 10));
    CHECK(reports <= static_cast<int>(epochs.size()) + 3 + static_cast<int>(seconds / 2));  // and few of batches
    REQUIRE_FALSE(epochs.empty());
    CHECK(epochs.back() == 60);
    CHECK(Listed("short_epochs").losses.size() > 20);  // the curve has its points
}

TEST_CASE("A later job of a reservation goes on after a lost connection", "[p2p][resume]") {
    // The Engine sends such a job again under its own id, not the reservation's
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RestoreJobLimits restore;
    cyxwiz::servernode::SetJobLimits(true, 1);  // one place, which its earlier session holds

    RemoteGraphJob first_files, later_files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("held", 2, first_files)) == "");
    EngineStream before(test, "held");
    REQUIRE(before.Until(first_files, Ended));
    REQUIRE(before.update.has_complete());
    const auto later = FreshRemoteJob("held_2", 200, later_files);
    REQUIRE(before.SendNext(later));
    REQUIRE(before.Until(later_files, Progress));

    SECTION("the same job") {
        REQUIRE(SendJobAs(test, later, "held") == "");
        CHECK_FALSE(before.Until(later_files, Ended));
        CHECK_FALSE(before.stream->Finish().ok());

        EngineStream after(test, "held_2");
        REQUIRE(after.Until(later_files, Progress));
        CHECK((after.update.progress().current_epoch() > 1 || after.update.progress().current_batch() > 1));
        REQUIRE(after.Until(later_files, Ended));
        INFO(after.update.error().error_message());
        CHECK(after.update.complete().success());
        CloseStream(after.stream.get());
        while (after.stream->Read(&after.update)) {
        }
        CHECK(after.stream->Finish().ok());
        CHECK(central.ReportsUntil("reservation held over") ==
              std::vector<std::string>{"job held done", "job held_2 done", "reservation held over"});
    }
    SECTION("another job, after the Engine left") {
        grpc::ClientContext leave;
        SetRpcDeadline(leave);
        DisconnectRequest request;
        DisconnectResponse response;
        RemoteGraphJob other_files;
        const auto other = FreshRemoteJob("held_3", 2, other_files);  // before leaving: tests wait a second for an Engine
        REQUIRE(test.stub->DisconnectFromNode(&leave, request, &response).ok());
        before.context.TryCancel();

        // Its place stays its own meanwhile
        JobConfig someone_elses;
        someone_elses.set_job_id("not_held");
        someone_elses.set_job_type(JOB_TYPE_TRAINING);
        someone_elses.set_dataset_uri("remote://engine");
        CHECK(SendJobAs(test, someone_elses).find("Node at capacity") != std::string::npos);
        REQUIRE(SendJobAs(test, other, "held") == "");
        grpc::Status status;
        const auto updates = RunAsEngine(test, "held_3", other_files, status);
        CHECK(status.ok());
        const auto end = std::find_if(updates.begin(), updates.end(), Ended);
        REQUIRE(end != updates.end());
        INFO(end->error().error_message());
        CHECK(end->complete().success());
        // held_2 may be reported as stopped, when its stream ended before held_3 came; the reservation ends once
        const auto reports = central.ReportsUntil("reservation held over");
        CHECK(std::count(reports.begin(), reports.end(), "reservation held over") == 1);
        CHECK(reports.back() == "reservation held over");
        std::error_code ec;
        CHECK_FALSE(std::filesystem::exists(cyxwiz::servernode::NodeJobDataDir("held_2"), ec));  // nothing of it stays
    }
}

TEST_CASE("A job sent again while its data arrives", "[p2p][resume]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    const auto config = FreshRemoteJob("sent_early", 2, files);
    // Its checkpoints are kept from now on, however long the data takes
    namespace fs = std::filesystem;
    const auto checkpoints = cyxwiz::servernode::NodeJobCheckpointDir("sent_early");
    const auto oldest = fs::file_time_type::clock::now() - cyxwiz::servernode::kNodeCheckpointsKept;
    fs::create_directories(checkpoints);
    fs::last_write_time(checkpoints, oldest - std::chrono::hours(1));
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream first(test, "sent_early");
    REQUIRE(first.AsksForData());  // and no answer
    CHECK(fs::last_write_time(checkpoints) > oldest);
    CHECK(ListedState("sent_early") == "loading data");

    REQUIRE(SendJobAs(test, config) == "");
    CHECK_FALSE(first.Until(files, Ended));
    grpc::Status status;
    const auto updates = RunAsEngine(test, "sent_early", files, status);
    CHECK(status.ok());
    const auto end = std::find_if(updates.begin(), updates.end(), Ended);
    REQUIRE(end != updates.end());
    INFO(end->error().error_message());
    CHECK(end->complete().success());
    CHECK(ListedState("sent_early") == "finished");  // and not what the first stream's end says
}

TEST_CASE("Stop counts while a job waits for its earlier run", "[p2p][resume]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    const auto config = FreshRemoteJob("stop_early", 500, files, kLongEpochs);
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream first(test, "stop_early");
    REQUIRE(first.Until(files, Progress));

    REQUIRE(SendJobAs(test, config) == "");
    EngineStream again(test, "stop_early");
    REQUIRE(again.Stop());
    REQUIRE(again.Until(files, Ended));
    INFO(again.update.error().error_message());
    REQUIRE(again.update.has_complete());
    CHECK_FALSE(again.update.complete().success());
    for (int i = 0; i < 1000 && !KeptACheckpoint("stop_early"); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(KeptACheckpoint("stop_early"));  // the Stop is not the earlier run's, which may still write it
    CHECK(ListedState("stop_early") == "stopped: Its Engine stopped it.");
    CHECK(Listed("stop_early").started_at == 0);  // the second one never ran
}

TEST_CASE("Stop counts for a job that was sent early", "[p2p][resume]") {
    // The Engine sends the next job as soon as one has ended; the node still reports that one
    FakeCentral central;
    central.slow_ms = 1500;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob first_files, next_files;
    const auto next = FreshRemoteJob("next_early", 500, next_files, kLongEpochs);
    REQUIRE(SendJobAs(test, FreshRemoteJob("ends_first", 2, first_files)) == "");
    EngineStream engine(test, "ends_first");
    REQUIRE(engine.Until(first_files, Ended));
    REQUIRE(engine.SendNext(next));
    REQUIRE(engine.Stop());
    REQUIRE(engine.Until(next_files, Ended));
    CHECK(engine.update.job_id() == "next_early");
    REQUIRE(engine.update.has_complete());
    CHECK_FALSE(engine.update.complete().success());
    CHECK(ListedState("ends_first") == "finished");
    CHECK(ListedState("next_early") == "stopped: Its Engine stopped it.");
    CHECK(Listed("next_early").reservation == "ends_first");
    CHECK(central.WaitFor("job next_early stopped by its sender"));
}

TEST_CASE("A job follows what the owner lends when its data has arrived", "[p2p][job]") {
    namespace core = cyxwiz::servernode::core;
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    LendAll lend_all;
    constexpr std::uint64_t kGigabyte = 1024ull * 1024 * 1024;
    const auto route = cyxwiz::servernode::NodeJobRoute();
    REQUIRE(route);
    core::SetNodeDeviceMemory({{route->type, route->device_id, 8 * kGigabyte}});
    RemoteGraphJob files;
    auto config = FreshRemoteJob("lent_less", 2, files);
    config.set_estimated_memory(static_cast<std::int64_t>(4 * kGigabyte));
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream engine(test, "lent_less");
    REQUIRE(engine.AsksForData());
    core::SetNodeDeviceMemory({{route->type, route->device_id, kGigabyte}});
    engine.SendData(files);
    bool trained = false;
    REQUIRE(engine.Until(files, [&](const TrainingUpdate& update) {
        trained = trained || update.has_progress();
        return Ended(update);
    }));
    CHECK_FALSE(trained);
    REQUIRE(engine.update.has_error());
    CHECK(engine.update.error().recoverable());  // the reservation goes on
    CHECK(engine.update.error().error_message().find("GB") != std::string::npos);
    CHECK(ListedState("lent_less") == "failed: " + engine.update.error().error_message());
    CHECK(Listed("lent_less").reason_code == engine.update.error().error_code());
    CHECK(central.WaitFor("job lent_less lost by the node"));  // it fitted when the node took it
}

TEST_CASE("Whose doing a failed job is", "[p2p][job]") {
    using Kind = cyxwiz::TrainingFailureKind;
    using cyxwiz::server_node::WhoseFailure;
    for (const bool ran : {false, true}) {
        CHECK(WhoseFailure(Kind::Refused, ran) == JOB_END_JOB_AT_FAULT);
        CHECK(WhoseFailure(Kind::DataError, ran) == JOB_END_JOB_AT_FAULT);
        CHECK(WhoseFailure(Kind::Crashed, ran) == JOB_END_JOB_AT_FAULT);
        CHECK(WhoseFailure(Kind::DeviceError, ran) == JOB_END_NODE_AT_FAULT);
        CHECK(WhoseFailure(Kind::Internal, ran) == JOB_END_NODE_AT_FAULT);
        CHECK(WhoseFailure(Kind::None, ran) == JOB_END_NODE_AT_FAULT);
    }
    CHECK(WhoseFailure(Kind::OutOfMemory, true) == JOB_END_JOB_AT_FAULT);    // it needs more than it said
    CHECK(WhoseFailure(Kind::OutOfMemory, false) == JOB_END_NODE_AT_FAULT);  // less is lent than when it came
}

TEST_CASE("A job that cannot train is not the node's doing", "[p2p][job]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files;
    auto config = FreshRemoteJob("cannot_train", 2, files);

    SECTION("its data does not come") {
        files.files.UnregisterJob("cannot_train");
    }
    SECTION("its data does not fit its graph") {
        auto graph = nlohmann::json::parse(config.model_definition());
        for (auto& node : graph["nodes"]) {
            if (node["parameters"].contains("token_column")) node["parameters"]["token_column"] = "not_there";
        }
        config.set_model_definition(graph.dump());
    }
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream engine(test, "cannot_train");
    REQUIRE(engine.Until(files, Ended));
    REQUIRE(engine.update.has_error());
    INFO(engine.update.error().error_code() << ": " << engine.update.error().error_message());
    CHECK(central.WaitFor("job cannot_train cannot train"));
}

TEST_CASE("A job whose Engine is gone keeps a checkpoint", "[p2p][resume]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("engine_gone", 500, files, kLongEpochs)) == "");
    EngineStream engine(test, "engine_gone");
    REQUIRE(engine.Until(files, Progress));
    engine.context.TryCancel();
    for (int i = 0; i < 400 && ListedState("engine_gone") == "training"; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(ListedState("engine_gone") == "stopped: The connection to its Engine was lost.");
    // The node notices at its next message, which can be the epoch's last one
    CHECK(cyxwiz::FindRunCheckpoint(cyxwiz::servernode::NodeJobCheckpointDir("engine_gone"),
                                    cyxwiz::RunCheckpoint::LatestResume));
    CHECK(central.WaitFor("job engine_gone stopped by its sender"));
}

TEST_CASE("A job that finished while its Engine was gone keeps its checkpoint", "[p2p][resume]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    const auto config = FreshRemoteJob("finished_alone", 1, files, 30);
    REQUIRE(SendJobAs(test, config) == "");
    const auto checkpoints = cyxwiz::servernode::NodeJobCheckpointDir("finished_alone");
    {
        // After the last epoch's checkpoint, while the node still saves the model
        EngineStream engine(test, "finished_alone");
        REQUIRE(engine.Until(files, [](const TrainingUpdate& update) { return update.has_checkpoint(); }));
        engine.context.TryCancel();
    }
    for (int i = 0; i < 400 && ListedState("finished_alone") == "training"; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // it tells its Engine now
    CHECK(cyxwiz::FindRunCheckpoint(checkpoints, cyxwiz::RunCheckpoint::LatestResume));

    // Its Engine comes back: there is nothing left to train
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream engine(test, "finished_alone");
    REQUIRE(engine.Until(files, Ended));
    INFO(engine.update.error().error_message());
    CHECK(engine.update.complete().success());
    CHECK(KeptAModel("finished_alone"));
    for (int i = 0; i < 100 && std::filesystem::exists(checkpoints); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK_FALSE(std::filesystem::exists(checkpoints));  // the Engine knows of its model
}

TEST_CASE("The node's owner stops a job", "[p2p][resume]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files, next_files;
    const auto config = FreshRemoteJob("owner_stops", 500, files, kLongEpochs);
    CHECK_FALSE(test.service->StopForOwner("owner_stops"));  // not there yet
    REQUIRE(SendJobAs(test, config) == "");

    SECTION("while it trains") {
        EngineStream engine(test, "owner_stops");
        REQUIRE(engine.Until(files, Progress));
        CHECK(ListedState("owner_stops") == "training");
        REQUIRE(test.service->StopForOwner("owner_stops"));
        REQUIRE(engine.Until(files, Ended));
        REQUIRE(engine.update.has_error());
        CHECK(engine.update.error().error_code() == "CANCELLED");
        CHECK(engine.update.error().error_message().find("The node's owner stopped this job") == 0);
        CHECK(engine.update.error().recoverable());
        CHECK(KeptACheckpoint("owner_stops"));
        CHECK_FALSE(KeptAModel("owner_stops"));  // its Engine is not offered one
        CHECK(ListedState("owner_stops") == "stopped: It was stopped on this node.");
        CHECK_FALSE(test.service->StopForOwner("owner_stops"));

        // The reservation goes on, and its next job is not stopped
        REQUIRE(engine.SendNext(FreshRemoteJob("after_owner_stop", 2, next_files)));
        REQUIRE(engine.Until(next_files, Ended));
        INFO(engine.update.error().error_message());
        CHECK(engine.update.complete().success());
        CHECK(KeptAModel("after_owner_stop"));
        CloseStream(engine.stream.get());
        while (engine.stream->Read(&engine.update)) {
        }
        CHECK(central.ReportsUntil("reservation owner_stops over") ==
              std::vector<std::string>{"job owner_stops stopped by the owner", "job after_owner_stop done",
                                       "reservation owner_stops over"});
    }
    SECTION("while its data arrives") {
        EngineStream engine(test, "owner_stops");
        REQUIRE(engine.AsksForData());
        REQUIRE(test.service->StopForOwner("owner_stops"));
        REQUIRE(engine.Until(files, Ended));
        CHECK(engine.update.error().error_message().find("The node's owner stopped this job") == 0);
        CHECK(ListedState("owner_stops") == "stopped: It was stopped on this node.");
        CHECK(Listed("owner_stops").started_at == 0);
        CHECK(central.WaitFor("job owner_stops stopped by the owner"));
    }
    SECTION("before its Engine comes for it") {
        REQUIRE(test.service->StopForOwner("owner_stops"));
        CHECK(ListedState("owner_stops") == "stopped: It was stopped on this node.");
        EngineStream engine(test, "owner_stops");
        REQUIRE(engine.Until(files, Ended));
        CHECK(engine.update.error().error_message().find("The node's owner stopped this job") == 0);
        CHECK(Listed("owner_stops").started_at == 0);
    }
}

TEST_CASE("A job that trains goes on whatever else its node's owner chooses", "[p2p][resume]") {
    namespace core = cyxwiz::servernode::core;
    FakeCentral central;
    JobExecutionServiceTest test;
    RestoreJobLimits restore;
    LendAll lend_all;
    const auto node = central.RegisteredNode();
    test.service->SetNodeClient(node);
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("owner_leaves", 500, files)) == "");
    EngineStream engine(test, "owner_leaves");
    REQUIRE(engine.Until(files, Progress));
    REQUIRE(ListedState("owner_leaves") == "training");
    const int epoch = engine.update.progress().current_epoch();

    SECTION("offline") { cyxwiz::servernode::JobLimits().offline_since = static_cast<std::int64_t>(std::time(nullptr)); }
    SECTION("its device is not lent any more") {
        const auto route = cyxwiz::servernode::NodeJobRoute();
        REQUIRE(route);
        const bool cpu = route->type == cyxwiz::DeviceType::CPU;
        core::SetLentPaths({{cpu ? cyxwiz::DeviceType::OPENCL : cyxwiz::DeviceType::CPU, 0, cpu}});
    }
    SECTION("nothing is lent any more") { node->Disconnect(); }
    SECTION("signed out") { node->SignOut(); }

    REQUIRE(engine.Until(files, [&](const TrainingUpdate& update) {
        return Ended(update) || (Progress(update) && update.progress().current_epoch() > epoch + 5);
    }));
    INFO(engine.update.error().error_message());
    REQUIRE(Progress(engine.update));
    CHECK(ListedState("owner_leaves") == "training");
    // It is its sender's to end
    REQUIRE(engine.Stop());
    REQUIRE(engine.Until(files, Ended));
    CHECK(ListedState("owner_leaves") == "stopped: Its Engine stopped it.");
    CloseStream(engine.stream.get());
    while (engine.stream->Read(&engine.update)) {
    }
}

TEST_CASE("Whoever has the machine can extend after its owner went offline too", "[p2p][resume]") {
    JobExecutionServiceTest test;
    RestoreJobLimits restore;
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("extends", 500, files)) == "");
    EngineStream engine(test, "extends");
    REQUIRE(engine.Until(files, Progress));
    const auto until = test.service->ReservedUntil(true);
    REQUIRE(until > 0);
    cyxwiz::servernode::JobLimits().offline_since = static_cast<std::int64_t>(std::time(nullptr));

    const auto extend = [&](const std::string& reservation, int seconds) {
        TrainingCommand command;
        command.set_reservation_extension_token(GenerateTestJwt(reservation, TEST_NODE_ID, seconds));
        return engine.stream->Write(command);
    };
    REQUIRE(extend("another_one", 20000));  // is not this machine's time
    REQUIRE(extend("extends", 10000));
    REQUIRE(engine.Until(files, [&](const TrainingUpdate& update) {
        return Ended(update) || test.service->ReservedUntil(true) > until;
    }));
    REQUIRE_FALSE(Ended(engine.update));
    const auto left = test.service->ReservedUntil(true) - static_cast<std::int64_t>(std::time(nullptr));
    CHECK(left > 9000);
    CHECK(left <= 10000);
    REQUIRE(engine.Stop());
    REQUIRE(engine.Until(files, Ended));
    CloseStream(engine.stream.get());
    while (engine.stream->Read(&engine.update)) {
    }
}

TEST_CASE("Every job counts from the moment it is accepted", "[p2p][job]") {
    namespace core = cyxwiz::servernode::core;
    JobExecutionServiceTest test;
    RestoreJobLimits restore;
    LendAll lend_all;
    constexpr std::int64_t kGigabyte = 1024ll * 1024 * 1024;
    const auto route = cyxwiz::servernode::NodeJobRoute();
    REQUIRE(route);
    core::SetNodeDeviceMemory({{route->type, route->device_id, 8ull * kGigabyte}});
    const auto job = [](const char* id, std::int64_t gigabytes) {
        JobConfig config;
        config.set_job_id(id);
        config.set_job_type(JOB_TYPE_TRAINING);
        config.set_epochs(1);
        config.set_batch_size(4);
        config.set_dataset_uri("remote://engine");
        config.set_estimated_memory(gigabytes * kGigabyte);
        return config;
    };
    // Accepted, and nothing trains yet
    REQUIRE(SendJobAs(test, job("counts_1", 5)) == "");
    SECTION("its memory") {
        CHECK(SendJobAs(test, job("counts_2", 5)).find("beside the ones it has") != std::string::npos);
        CHECK(ListedState("counts_2").find("failed: ") == 0);
        CHECK(ListedState("counts_2").find("beside the ones it has") != std::string::npos);
        CHECK(SendJobAs(test, job("counts_2", 1)) == "");
        CHECK(ListedState("counts_2") == "waiting");
    }
    SECTION("its place") {
        cyxwiz::servernode::SetJobLimits(true, 1);
        CHECK(SendJobAs(test, job("counts_2", 1)).find("Node at capacity") != std::string::npos);
        // Its own reservation takes it over
        CHECK(SendJobAs(test, job("counts_1b", 5), "counts_1") == "");
        CHECK(ListedState("counts_1") == "stopped: Its Engine sent it again, or another one in its place.");
    }
    SECTION("its id") {
        CHECK(SendJobAs(test, job("counts_1", 1), "someone_else").find("in another reservation") != std::string::npos);
        CHECK(ListedState("counts_1") == "waiting");
    }
}

TEST_CASE("Jobs get what the owner's models leave free", "[p2p][job][models]") {
    namespace core = cyxwiz::servernode::core;
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    LendAll lend_all;
    constexpr std::uint64_t kGigabyte = 1024ull * 1024 * 1024;
    const auto route = cyxwiz::servernode::NodeJobRoute();
    REQUIRE(route);
    core::SetNodeDeviceMemory({{route->type, route->device_id, 8 * kGigabyte}});
    core::SetMemoryForModels(8192);
    core::SetHoldJobs([&](bool wait, const auto& look) { test.service->HoldJobs(wait, look); });
    struct Restore {
        ~Restore() {
            core::GiveBackOfModel("flowers");
            core::SetHoldJobs({});
            core::SetMemoryForModels(0);
        }
    } restore;
    const auto job = [](const char* id, std::uint64_t gigabytes) {
        JobConfig config;
        config.set_job_id(id);
        config.set_job_type(JOB_TYPE_TRAINING);
        config.set_epochs(1);
        config.set_batch_size(4);
        config.set_dataset_uri("remote://engine");
        config.set_estimated_memory(static_cast<std::int64_t>(gigabytes * kGigabyte));
        return config;
    };
    const auto now = std::time(nullptr);
    core::ModelClaim flowers{"flowers", route->type, route->device_id, 3 * kGigabyte};

    SECTION("a model first") {
        REQUIRE(core::TakeForModel(flowers, now) == "");
        const auto why = SendJobAs(test, job("beside_a_model", 6));
        INFO(why);
        CHECK(why.find("5.0 GB free for jobs, beside what its owner uses") != std::string::npos);
        CHECK(why.find("flowers") == std::string::npos);  // whoever rents hears of no model
        CHECK(SendJobAs(test, job("beside_a_model", 3)) == "");
    }
    SECTION("a job first") {
        REQUIRE(SendJobAs(test, job("before_a_model", 4)) == "");
        core::JobsNow jobs;
        test.service->HoldJobs(true, [&](const core::JobsNow& here) { jobs = here; });
        CHECK(jobs.count == 1);
        CHECK(jobs.bytes == 4 * kGigabyte);
        CHECK(jobs.reserved_until > now);
        // What was free when somebody reserved the device is theirs to the end
        CHECK(core::TakeForModel(flowers, now).find("This computer is reserved until ") == 0);
        CHECK(core::TakeForModel(flowers, jobs.reserved_until + 1) == "");
        flowers.bytes = 5 * kGigabyte;
        CHECK(core::TakeForModel(flowers, jobs.reserved_until + 1) ==
              "It needs about 5,120 MB, and 4,096 MB of the 8,192 MB that you lend are free, beside the job that trains.");
    }
    SECTION("a model in the place of a job whose data still arrives") {
        // The reservation does not allow it. If it happens all the same, the node lost the job
        RemoteGraphJob files;
        auto config = FreshRemoteJob("pushed_out", 2, files);
        config.set_estimated_memory(static_cast<std::int64_t>(6 * kGigabyte));
        REQUIRE(SendJobAs(test, config) == "");
        core::TakeForModelAgain(flowers);
        EngineStream engine(test, "pushed_out");
        REQUIRE(engine.Until(files, Ended));
        REQUIRE(engine.update.has_error());
        CHECK(engine.update.error().error_message().find("5.0 GB free for jobs, beside what its owner uses") != std::string::npos);
        CHECK(central.WaitFor("job pushed_out lost by the node"));
    }
}

TEST_CASE("A job counts with what the node finds it needs, not with what it says", "[p2p][job]") {
    namespace core = cyxwiz::servernode::core;
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    LendAll lend_all;
    const auto route = cyxwiz::servernode::NodeJobRoute();
    REQUIRE(route);
    core::SetNodeDeviceMemory({{route->type, route->device_id, 8ull << 30}});

    std::uint64_t needs = 0;
    {
        RemoteGraphJob files;
        auto config = FreshRemoteJob("says_little", 500, files, kLongEpochs);
        config.set_estimated_memory(1);
        REQUIRE(SendJobAs(test, config) == "");
        const auto counted = [&] {
            core::JobsNow jobs;
            test.service->HoldJobs(true, [&](const core::JobsNow& here) { jobs = here; });
            return jobs.bytes;
        };
        CHECK(counted() == 1);  // all the node knows before it has the data
        EngineStream engine(test, "says_little");
        REQUIRE(engine.Until(files, Progress));
        needs = counted();
        CHECK(needs > 1024 * 1024);
        TrainingCommand command;
        command.set_stop(true);
        REQUIRE(engine.stream->Write(command));
        REQUIRE(engine.Until(files, Ended));
        // It counts until its program is gone, which its Engine does not wait for
        for (int i = 0; i < 1000 && counted() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(counted() == 0);
    }

    // There is room for what the next one says, and not for what it needs
    const auto room = static_cast<double>(cyxwiz::kAdmissionRuntimeReserveBytes + needs / 2);
    core::SetNodeDeviceMemory(
        {{route->type, route->device_id, static_cast<std::uint64_t>(room / cyxwiz::kAdmissionMemoryShare)}});
    RemoteGraphJob files;
    auto config = FreshRemoteJob("says_too_little", 2, files);
    config.set_estimated_memory(1);
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream engine(test, "says_too_little");
    REQUIRE(engine.Until(files, Ended));
    REQUIRE(engine.update.has_error());
    INFO(engine.update.error().error_message());
    CHECK(engine.update.error().error_message().find("the job needs about ") != std::string::npos);
    CHECK(engine.update.error().error_code() == "OUT_OF_MEMORY");
    CHECK(central.WaitFor("job says_too_little cannot train"));
}

TEST_CASE("A node whose disk is full takes no job", "[p2p][job]") {
    JobExecutionServiceTest test;
    const auto look = std::exchange(cyxwiz::servernode::LookAtDisk(), [](const std::filesystem::path&, std::error_code&) {
        return std::filesystem::space_info{100ull << 30, 9ull << 30, 9ull << 30};
    });
    RemoteGraphJob files;
    const auto refusal = SendJobAs(test, FreshRemoteJob("no_room", 2, files));
    const auto problem = cyxwiz::servernode::DiskProblem();
    cyxwiz::servernode::LookAtDisk() = look;
    CHECK(problem == "the disk of this node is full, up to what it keeps free for its owner");
    CHECK(refusal.find("This node cannot train now: " + problem) != std::string::npos);
}

TEST_CASE("A full disk keeps nobody out who has the machine", "[p2p][job]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files, others;
    const auto config = FreshRemoteJob("fills_the_disk", 2, files);
    const auto other = FreshRemoteJob("comes_new", 2, others);
    REQUIRE(SendJobAs(test, config) == "");
    const auto look = std::exchange(cyxwiz::servernode::LookAtDisk(), [](const std::filesystem::path&, std::error_code&) {
        return std::filesystem::space_info{100ull << 30, 9ull << 30, 9ull << 30};
    });
    const auto again = SendJobAs(test, config);  // its Engine lost the connection
    const auto new_one = SendJobAs(test, other);
    cyxwiz::servernode::LookAtDisk() = look;
    CHECK(again == "");
    CHECK(new_one.find("the disk of this node is full") != std::string::npos);
}

TEST_CASE("A disk at its limit does not come and go", "[job]") {
    using cyxwiz::servernode::DiskKeepsItOffOffer;
    std::uint64_t room = 1ull << 30;
    bool there = true, root_made = true;
    const auto look = std::exchange(cyxwiz::servernode::LookAtDisk(), [&](const std::filesystem::path& at, std::error_code& ec) {
        ec = {};
        if (!there) ec = std::make_error_code(at == cyxwiz::servernode::NodeDataRoot() ? std::errc::io_error : std::errc{});
        else if (!root_made && at == cyxwiz::servernode::NodeDataRoot()) ec = std::make_error_code(std::errc::no_such_file_or_directory);
        return std::filesystem::space_info{100ull << 30, (10ull << 30) + room, (10ull << 30) + room};
    });
    DiskKeepsItOffOffer();  // whatever it was before, it is not full now
    room = 5ull << 20;
    const auto enough = DiskKeepsItOffOffer();
    room = 0;
    const auto full = DiskKeepsItOffOffer();
    room = 5ull << 20;
    const auto a_little = DiskKeepsItOffOffer();
    const auto for_the_renter = cyxwiz::servernode::DiskProblem();
    room = 1ull << 30;
    const auto spare = DiskKeepsItOffOffer();
    root_made = false;  // the folder comes with the first job
    const auto no_folder = DiskKeepsItOffOffer();
    there = false;  // the disk mounted there fails; the one above it does not answer for it
    const auto gone = DiskKeepsItOffOffer();
    there = root_made = true;
    DiskKeepsItOffOffer();
    cyxwiz::servernode::LookAtDisk() = look;
    CHECK(enough == "");
    CHECK(full == cyxwiz::servernode::kDiskIsFull);
    CHECK(a_little == cyxwiz::servernode::kDiskIsFull);
    CHECK(for_the_renter == "");  // the machine was reserved before
    CHECK(spare == "");
    CHECK(no_folder == "");
    CHECK(gone == "the disk for the data of jobs does not answer");
}

TEST_CASE("A job with a very long id is refused", "[p2p][job]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    auto config = FreshRemoteJob("long_id", 2, files);
    config.set_job_id(std::string(129, 'x'));
    CHECK(SendJobAs(test, config).find("longer than 128 characters") != std::string::npos);
}

TEST_CASE("The node stops while a job trains", "[p2p][service]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("node_stops", 500, files, kLongEpochs)) == "");
    EngineStream engine(test, "node_stops");
    REQUIRE(engine.Until(files, Progress));

    const auto start = std::chrono::steady_clock::now();
    std::thread stop([&] { test.service->StopServer(); });
    REQUIRE(engine.Until(files, Ended));
    stop.join();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
    CHECK(engine.update.error().error_message().find("The node was stopped") == 0);
    CHECK(engine.update.error().error_code() == "CANCELLED");  // the reservation has not ended
    CHECK(KeptACheckpoint("node_stops"));
    CHECK(central.ReportsUntil("job node_stops stopped by the owner").size() == 1);  // its reservation is not over
    CHECK(ListedState("node_stops") == "stopped: The node was stopped.");
}

TEST_CASE("A node's jobs end with it", "[job_executor]") {
    RemoteGraphJob files;
    auto config = FreshRemoteJob("ends_with_it", 500, files, kLongEpochs);
    const auto parquet = DataOfJob("ends_with_it", "tokens.parquet");
    std::filesystem::copy_file(files.work / "tokens.parquet", parquet);
    config.set_dataset_uri("file://" + parquet.generic_string());
    std::atomic<bool> training{false};
    {
        const auto executor = MakeExecutor();
        executor->SetJobCallbacks("ends_with_it", {[&](const std::string&, double, const auto&) { training = true; }, {}, {}});
        REQUIRE(executor->ExecuteJobAsync(config));
        for (int i = 0; i < 1500 && !training; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        REQUIRE(training);
    }  // waits for the job, which must be able to end
    CHECK(KeptACheckpoint("ends_with_it"));
}

TEST_CASE("The next job of a reservation obeys what the owner says now", "[p2p][reservation]") {
    namespace core = cyxwiz::servernode::core;
    JobExecutionServiceTest test;
    RestoreJobLimits restore;
    LendAll lend_all;
    RemoteGraphJob files[2];
    REQUIRE(SendJobAs(test, FreshRemoteJob("next_job_1", 2, files[0])) == "");
    auto next = FreshRemoteJob("next_job_2", 2, files[1]);
    next.set_estimated_memory(3ll * 1024 * 1024 * 1024);

    grpc::ClientContext context;
    SetRpcDeadline(context, kTrainingSeconds);
    SetStreamJobId(context, "next_job_1");
    auto stream = test.stub->StreamTrainingMetrics(&context);
    TrainingUpdate update;
    const auto end_of = [&](const std::string& job_id) {
        while (stream->Read(&update)) {
            if (update.has_dataset_file_request()) {
                files[update.job_id() == "next_job_2"].files.HandleRequest(
                    update.dataset_file_request(), [&](const DatasetFileChunk& chunk) {
                        TrainingCommand command;
                        *command.mutable_dataset_file_chunk() = chunk;
                        return stream->Write(command);
                    });
            }
            if (update.has_complete() || update.has_error()) return update.job_id() == job_id;
        }
        return false;
    };
    const auto send_next = [&] {
        TrainingCommand command;
        *command.mutable_new_job_config() = next;
        return stream->Write(command);
    };
    REQUIRE(end_of("next_job_1"));
    REQUIRE(update.has_complete());

    cyxwiz::servernode::SetJobLimits(false, 2);
    REQUIRE(send_next());
    REQUIRE(end_of("next_job_2"));
    REQUIRE(update.has_error());
    CHECK(update.error().error_code() == "REFUSED");  // a code the Engine has words for
    CHECK(update.error().error_message() == cyxwiz::servernode::kNodeTakesNoJobsRefusal);
    CHECK(update.error().recoverable());

    cyxwiz::servernode::SetJobLimits(true, 2);
    core::SetLentProblem("The card has not passed its check.");
    REQUIRE(send_next());
    REQUIRE(end_of("next_job_2"));
    REQUIRE(update.has_error());
    CHECK(update.error().error_message() == "This node cannot train now: The card has not passed its check.");
    core::SetLentProblem({});
    core::SetJobProgram(std::filesystem::path(CYXWIZ_NODE_JOB).parent_path() / "not-there");
    REQUIRE(send_next());
    REQUIRE(end_of("next_job_2"));
    REQUIRE(update.has_error());
    CHECK(update.error().error_message() ==
          "This node cannot train now: the program that trains jobs, cyxwiz-node-job, is missing.");
    core::SetJobProgram(CYXWIZ_NODE_JOB);
    const auto route = cyxwiz::servernode::NodeJobRoute();
    REQUIRE(route);
    core::SetNodeDeviceMemory({{route->type, route->device_id, 8ull * 1024 * 1024 * 1024}});
    core::SetLentPaths({{route->type, route->device_id, false, 2048}});
    REQUIRE(send_next());
    REQUIRE(end_of("next_job_2"));
    REQUIRE(update.has_error());
    CHECK(update.error().error_message().find("lent by its owner") != std::string::npos);

    // The reservation goes on, and takes the job once the owner allows it.
    // Offline is for others: this Engine has its place.
    cyxwiz::servernode::JobLimits().offline_since = 1;
    core::SetLentPaths({{route->type, route->device_id, false}});
    REQUIRE(send_next());
    REQUIRE(end_of("next_job_2"));
    INFO(update.error().error_message());
    REQUIRE(update.has_complete());
    CHECK(update.complete().success());
    CloseStream(stream.get());
    while (stream->Read(&update)) {
    }
    CHECK(stream->Finish().ok());
}

TEST_CASE("The node stops a job when its reservation ends", "[p2p][reservation]") {
    // TOFIX118 gap 6: the node enforces the token's reservation end while
    // the Engine stays connected; the job stops (keeping its checkpoints),
    // the Engine is told why, and the stream closes.
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    const std::string job_id = "test_job_expiry";
    // A fresh job: the stop keeps the job's checkpoints by design, and a job
    // sent again with the same id resumes them, so a checkpoint an earlier
    // run of this test left could finish the job within the reservation.
    std::error_code cleared;
    std::filesystem::remove_all(cyxwiz::servernode::NodeJobCheckpointDir(job_id), cleared);

    ConnectRequest conn_req;
    conn_req.set_job_id(job_id);
    conn_req.set_auth_token(GenerateTestJwt(job_id, TEST_NODE_ID, 4));  // a 4-second reservation
    conn_req.set_engine_version("1.0.0");
    ConnectResponse conn_resp;
    grpc::ClientContext conn_ctx;
    SetRpcDeadline(conn_ctx);
    REQUIRE(test.stub->ConnectToNode(&conn_ctx, conn_req, &conn_resp).ok());
    REQUIRE(conn_resp.status() == STATUS_SUCCESS);

    SendJobRequest job_req;
    job_req.set_job_id(job_id);
    auto* config = job_req.mutable_config();
    config->set_job_id(job_id);
    config->set_job_type(JOB_TYPE_TRAINING);
    config->set_batch_size(32);
    RemoteGraphJob remote;
    PrepareRemoteGraphJob(remote, *config, 500);  // far longer than the reservation
    SendJobResponse job_resp;
    grpc::ClientContext job_ctx;
    SetRpcDeadline(job_ctx);
    REQUIRE(test.stub->SendJob(&job_ctx, job_req, &job_resp).ok());
    REQUIRE(job_resp.accepted());

    // Its owner sees until when the machine is taken
    const auto reserved_for = test.service->ReservedUntil(true) - static_cast<std::int64_t>(std::time(nullptr));
    CHECK(reserved_for > 0);
    CHECK(reserved_for <= 4);

    const auto start = std::chrono::steady_clock::now();
    grpc::Status status;
    const auto updates = RunAsEngine(test, job_id, remote, status);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    bool reservation_ended = false;
    bool completed = false;
    for (const auto& update : updates) {
        if (update.has_error() && update.error().error_code() == "RESERVATION_ENDED") {
            reservation_ended = true;
            CHECK_FALSE(update.error().recoverable());
        }
        completed = completed || (update.has_complete() && update.complete().success());
    }
    CHECK(reservation_ended);
    CHECK_FALSE(completed);
    CHECK(ListedState(job_id) == "stopped: The reservation ended.");
    CHECK(Listed(job_id).reason_code == "RESERVATION_ENDED");
    CHECK_FALSE(KeptAModel(job_id));
    CHECK(seconds < 30.0);
    CHECK(central.WaitFor("job " + job_id + " out of time"));
    CHECK(central.WaitFor("reservation " + job_id + " over"));  // by then the node has let go of it
    CHECK(test.service->ReservedUntil(true) == 0);
}

TEST_CASE("JobExecutionService - DownloadWeights", "[p2p][download]") {
    std::error_code ec;  // each section trains it anew
    std::filesystem::remove_all(cyxwiz::servernode::NodeJobModelDir("test_job_weights"), ec);
    JobExecutionServiceTest test;

    // Setup: Connect and complete a job first
    ConnectRequest conn_req;
    conn_req.set_job_id("test_job_weights");
    conn_req.set_auth_token(GenerateTestJwt("test_job_weights"));
    conn_req.set_engine_version("1.0.0");

    ConnectResponse conn_resp;
    grpc::ClientContext conn_ctx;
    SetRpcDeadline(conn_ctx);
    test.stub->ConnectToNode(&conn_ctx, conn_req, &conn_resp);

    SendJobRequest job_req;
    job_req.set_job_id("test_job_weights");
    auto* config = job_req.mutable_config();
    config->set_job_id("test_job_weights");
    config->set_job_type(JOB_TYPE_TRAINING);
    RemoteGraphJob remote;
    PrepareRemoteGraphJob(remote, *config, 1);

    SendJobResponse job_resp;
    grpc::ClientContext job_ctx;
    SetRpcDeadline(job_ctx);
    grpc::Status job_status = test.stub->SendJob(&job_ctx, job_req, &job_resp);

    REQUIRE(job_status.ok());
    REQUIRE(job_resp.accepted());
    grpc::Status stream_status;
    const auto updates = RunAsEngine(test, "test_job_weights", remote, stream_status);
    REQUIRE(stream_status.ok());
    bool trained = false;
    for (const auto& update : updates) {
        trained = trained || (update.has_complete() && update.complete().success() &&
                              !update.complete().weights_location().empty());
    }
    REQUIRE(trained);

    SECTION("Download weights in chunks") {
        DownloadRequest request;
        request.set_job_id("test_job_weights");
        request.set_offset(0);
        request.set_chunk_size(1024 * 1024);  // 1MB chunks

        grpc::ClientContext context;
        SetRpcDeadline(context);
        SetTicket(context, GenerateTestJwt("test_job_weights"));
        auto reader = test.stub->DownloadWeights(&context, request);

        size_t total_bytes = 0;
        size_t chunks_received = 0;
        bool got_last_chunk = false;

        WeightsChunk chunk;
        while (reader->Read(&chunk)) {
            chunks_received++;
            total_bytes += chunk.data().size();

            REQUIRE(chunk.offset() >= 0);
            REQUIRE(chunk.total_size() > 0);
            REQUIRE(chunk.data().size() > 0);
            REQUIRE_FALSE(chunk.checksum().empty());

            if (chunk.is_last_chunk()) {
                got_last_chunk = true;
                REQUIRE(chunk.offset() + static_cast<int64_t>(chunk.data().size()) == chunk.total_size());
            }
        }

        grpc::Status status = reader->Finish();

        REQUIRE(status.ok());
        REQUIRE(chunks_received > 0);
        REQUIRE(total_bytes > 0);
        REQUIRE(got_last_chunk);
    }

    SECTION("Resume download from offset") {
        // Download first chunk
        DownloadRequest request1;
        request1.set_job_id("test_job_weights");
        request1.set_offset(0);
        request1.set_chunk_size(1024);  // small: the test model is a few KB

        grpc::ClientContext context1;
        SetRpcDeadline(context1);
        SetTicket(context1, GenerateTestJwt("test_job_weights"));
        auto reader1 = test.stub->DownloadWeights(&context1, request1);

        WeightsChunk first_chunk;
        REQUIRE(reader1->Read(&first_chunk));
        size_t first_chunk_size = first_chunk.data().size();

        WeightsChunk drain_chunk;
        while (reader1->Read(&drain_chunk)) {
        }
        REQUIRE(reader1->Finish().ok());

        // Resume from offset
        DownloadRequest request2;
        request2.set_job_id("test_job_weights");
        request2.set_offset(first_chunk_size);
        request2.set_chunk_size(1024);  // small: the test model is a few KB

        grpc::ClientContext context2;
        SetRpcDeadline(context2);
        SetTicket(context2, GenerateTestJwt("test_job_weights"));
        auto reader2 = test.stub->DownloadWeights(&context2, request2);

        WeightsChunk second_chunk;
        REQUIRE(reader2->Read(&second_chunk));
        REQUIRE(second_chunk.offset() == static_cast<int64_t>(first_chunk_size));

        while (reader2->Read(&drain_chunk)) {
        }
        REQUIRE(reader2->Finish().ok());
    }

    const auto download = [&](const std::string& ticket) {
        DownloadRequest request;
        request.set_job_id("test_job_weights");
        grpc::ClientContext context;
        SetRpcDeadline(context);
        if (!ticket.empty()) SetTicket(context, ticket);
        const auto reader = test.stub->DownloadWeights(&context, request);
        WeightsChunk chunk;
        while (reader->Read(&chunk)) {
        }
        return reader->Finish().error_code();
    };
    SECTION("Only the reservation that trained it gets the model") {
        CHECK(download("") == grpc::StatusCode::UNAUTHENTICATED);
        CHECK(download("no ticket") == grpc::StatusCode::UNAUTHENTICATED);
        CHECK(download(GenerateTestJwt("test_job_weights", "another node")) == grpc::StatusCode::UNAUTHENTICATED);
        CHECK(download(GenerateTestJwt("test_job_weights", TEST_NODE_ID, -60)) == grpc::StatusCode::UNAUTHENTICATED);
        CHECK(download(GenerateTestJwt("someone_else")) == grpc::StatusCode::NOT_FOUND);
        CHECK(download(GenerateTestJwt("test_job_weights")) == grpc::StatusCode::OK);
    }
    SECTION("The model leaves the disk once its ticket has run out") {
        const auto folder = cyxwiz::servernode::NodeJobModelDir("test_job_weights");
        const auto now = static_cast<std::int64_t>(std::time(nullptr));  // the reservation: an hour
        test.service->CleanUp(now + 3600);
        CHECK(std::filesystem::exists(folder));
        CHECK(download(GenerateTestJwt("test_job_weights")) == grpc::StatusCode::OK);
        test.service->CleanUp(now + 3600 + 600);
        CHECK_FALSE(std::filesystem::exists(folder));
        CHECK(download(GenerateTestJwt("test_job_weights")) == grpc::StatusCode::NOT_FOUND);
    }
}

TEST_CASE("Another reservation cannot take a job's stream", "[p2p][streaming]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("its_own_stream", 2, files)) == "");

    // Another computer: its own connection, which the node knows an Engine by
    grpc::ChannelArguments own;
    own.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
    const auto other = JobExecutionService::NewStub(
        grpc::CreateCustomChannel("127.0.0.1:" + std::to_string(test.service->BoundPort()),
                                  grpc::InsecureChannelCredentials(), own));
    const auto open = [&](const std::string& ticket) {
        grpc::ClientContext context;
        SetRpcDeadline(context);
        SetStreamJobId(context, "its_own_stream");
        if (!ticket.empty()) SetTicket(context, ticket);
        const auto stream = other->StreamTrainingMetrics(&context);
        TrainingUpdate update;
        CHECK_FALSE(stream->Read(&update));
        return stream->Finish().error_code();
    };
    CHECK(open("") == grpc::StatusCode::UNAUTHENTICATED);
    CHECK(open(GenerateTestJwt("someone_else")) == grpc::StatusCode::NOT_FOUND);

    // The job still waits for its own Engine, and trains for it
    CHECK(ListedState("its_own_stream") == "waiting");
    grpc::Status status;
    const auto updates = RunAsEngine(test, "its_own_stream", files, status);
    CHECK(status.ok());
    CHECK(std::any_of(updates.begin(), updates.end(),
                      [](const auto& update) { return update.has_complete() && update.complete().success(); }));
}

TEST_CASE("What jobs leave on the node's disk", "[job][data]") {
    namespace fs = std::filesystem;
    using namespace cyxwiz::servernode;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_leftovers_" + std::to_string(std::time(nullptr)));

    // The folder that is cleaned is the node's own, wherever its owner puts it
    {
        const DataDir owners(work / "owner");
        const auto theirs = work / "owner" / "models" / "mine.bin";
        fs::create_directories(theirs.parent_path());
        std::ofstream(theirs) << "years of work";
        fs::create_directories(NodeJobModelDir("a"));
        CHECK(NodeDataRoot() == work / "owner" / "cyxwiz-node");
        DeleteLeftoversOfJobs(NodeDataRoot(), true);
        CHECK_FALSE(fs::exists(NodeJobModelDir("a")));
        CHECK(fs::file_size(theirs) > 0);
    }
#ifndef _WIN32
    // Without a choice: where a restart of the computer leaves it alone
    {
        const DataDir none("");
        CHECK(NodeDataRoot() != fs::temp_directory_path() / "cyxwiz-node");
    }
#endif

    // A job's name never leads out of the node's folders
    for (const char* name : {"../../evil", "..\\..\\evil", "C:/evil", "/evil", ".."}) {
        CHECK(NodeJobModelDir(name).parent_path() == NodeDataRoot() / "models");
        CHECK(NodeJobModelDir(name).filename() != "..");
    }
    // Each name has a folder of its own
    std::set<std::string> folders;
    const std::vector<std::string> names{"a-job", "a_job", "a.job", "A-job", "a job", "nul", "NUL", "", std::string(128, 'x'),
                                         std::string(127, 'x')};
    for (const auto& name : names) {
        auto folder = cyxwiz::servernode::NodeJobFolder(name);
        CHECK(folder.size() <= 48);
        CHECK(folder != "nul");
        std::transform(folder.begin(), folder.end(), folder.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        folders.insert(folder);
    }
    CHECK(folders.size() == names.size());
    CHECK(folders.count("a-job") == 1);  // what the Engine calls a job stays as it is

    const fs::path root = work / "node";
    const auto now = fs::file_time_type::clock::now();
    for (const char* folder : {"jobs/a", "models/a", "groups/a", "checkpoints/yesterday", "checkpoints/last_month",
                               "checkpoints/next_year"}) {
        fs::create_directories(root / folder / "inside");
    }
    fs::create_directories(root / "logs");
    for (const char* log : {"logs/yesterday.log", "logs/last_month.log"}) std::ofstream(root / log) << "it trained";
    for (const char* kept : {"checkpoints/yesterday", "logs/yesterday.log"}) {
        fs::last_write_time(root / kept, now - std::chrono::hours(24));
    }
    for (const char* old : {"checkpoints/last_month", "logs/last_month.log"}) {
        fs::last_write_time(root / old, now - std::chrono::hours(24 * 30));
    }
    fs::last_write_time(root / "checkpoints/next_year", now + std::chrono::hours(24 * 365));  // as a job can say

    DeleteLeftoversOfJobs(root, false);  // while jobs may run
    CHECK(fs::exists(root / "jobs/a"));
    CHECK(fs::exists(root / "models/a"));
    CHECK(fs::exists(root / "checkpoints/yesterday/inside"));
    CHECK_FALSE(fs::exists(root / "checkpoints/last_month"));
    CHECK(fs::last_write_time(root / "checkpoints/next_year") < fs::file_time_type::clock::now() + std::chrono::hours(1));
    CHECK(fs::exists(root / "logs/yesterday.log"));
    CHECK_FALSE(fs::exists(root / "logs/last_month.log"));

    DeleteLeftoversOfJobs(root, true);
    CHECK_FALSE(fs::exists(root / "jobs"));
    CHECK_FALSE(fs::exists(root / "models"));
    CHECK_FALSE(fs::exists(root / "groups"));
    CHECK(fs::exists(root / "checkpoints/yesterday/inside"));
    CHECK(fs::exists(root / "logs/yesterday.log"));
    fs::remove_all(work);
    DeleteLeftoversOfJobs(root, true);  // no folder yet: nothing to do
}

// A folder that nobody gets into: on Windows by a mark that no program there knows
static void MakeClosedFolder(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
#ifdef _WIN32
    REPARSE_GUID_DATA_BUFFER mark{};
    mark.ReparseTag = 0x100;
    mark.ReparseGuid.Data1 = 1;
    const HANDLE open = CreateFileW(folder.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    DWORD none = 0;
    REQUIRE(DeviceIoControl(open, FSCTL_SET_REPARSE_POINT, &mark, REPARSE_GUID_DATA_BUFFER_HEADER_SIZE, nullptr, 0, &none, nullptr));
    CloseHandle(open);
#else
    std::filesystem::permissions(folder, std::filesystem::perms::none);
#endif
}

static void MakeClosedFile(const std::filesystem::path& file) {
    std::ofstream(file) << "1234567";
#ifdef _WIN32
    ACL nobody;
    REQUIRE(InitializeAcl(&nobody, sizeof(nobody), ACL_REVISION));
    REQUIRE(SetNamedSecurityInfoW(file.wstring().data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                                  nullptr, nullptr, &nobody, nullptr) == 0);
#else
    std::filesystem::permissions(file, std::filesystem::perms::none);
#endif
}

// So that a test can delete it: a file or folder that gives no right to anybody stays else
static void OpenAgain([[maybe_unused]] const std::filesystem::path& path) {
#ifdef _WIN32
    CHECK(SetNamedSecurityInfoW(path.wstring().data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, nullptr) == 0);
#endif
}

// What is in `to` shows in `from` too
static void MakeWayOut(const std::filesystem::path& from, const std::filesystem::path& to) {
#ifdef _WIN32
    REQUIRE(std::system(("mklink /J \"" + from.string() + "\" \"" + to.string() + "\" > nul").c_str()) == 0);
#else
    std::filesystem::create_directory_symlink(to, from);
#endif
}

TEST_CASE("What is in the way of counting and deleting a job's files does not save the rest", "[job][data]") {
    namespace fs = std::filesystem;
    using namespace cyxwiz::servernode;
    const fs::path folder = fs::temp_directory_path() / ("cyxwiz_in_the_way_" + std::to_string(std::random_device{}()));
    for (const char* inside : {"b/c/d", "e", "z"}) fs::create_directories(folder / inside);
    for (const char* file : {"a file", "b/one", "b/c/two", "b/c/d/three", "z/four"}) std::ofstream(folder / file) << "1234567";
    bool all = true;
    CHECK(BytesOfJob(folder, all) == 5 * 7);
    CHECK(all);
    CHECK(BytesOfJob(folder / "a file", all) == 7);
    CHECK(BytesOfJob(folder / "not there", all) == 0);
    CHECK(all);

    // It counts. What Windows keeps beside it under the same name cannot be seen.
    MakeClosedFile(folder / "z" / "closed");
    CHECK(BytesOfJob(folder, all) == 6 * 7);
#ifdef _WIN32
    CHECK_FALSE(all);
#endif
    all = true;
    CHECK(BytesOfJob(folder / "z" / "closed", all) == 7);
    OpenAgain(folder / "z" / "closed");
    fs::remove(folder / "z" / "closed");

    all = true;
    MakeClosedFolder(folder / "0");
    MakeClosedFolder(folder / "b" / "c" / "closed");
    std::error_code closed;
    fs::directory_iterator(folder / "0", closed);
    const bool lets_nobody_in = bool(closed);  // an administrator of Linux gets in anywhere
    CHECK(BytesOfJob(folder, all) == 5 * 7);
    CHECK(all == !lets_nobody_in);
    DeleteOfJob(folder);
    CHECK_FALSE(fs::exists(folder));
    DeleteOfJob(folder);
#ifndef _WIN32
    // Folders that let their owner in to write only, and one of a name that the way out of them takes
    for (const char* inside : {"0/1/2", "1"}) fs::create_directories(folder / inside);
    for (const char* file : {"0/1/2/three", "0/1/two", "0/one", "1/one"}) std::ofstream(folder / file) << "1234567";
    for (const char* inside : {"0/1/2", "0/1", "0", "1", ""}) fs::permissions(folder / inside, fs::perms::owner_write);
    DeleteOfJob(folder);
    CHECK_FALSE(fs::exists(folder));
#endif

    // Nothing leads out of there
    const auto owners = fs::path(folder) += "_of_its_owner";
    fs::create_directories(owners);
    fs::create_directories(folder / "in");
    std::ofstream(owners / "file") << "1234567";
    MakeWayOut(folder / "out", owners);
    MakeWayOut(folder / "in" / "out", owners);
    all = true;
    CHECK(BytesOfJob(folder, all) == 0);
    DeleteOfJob(folder);
    CHECK_FALSE(fs::exists(folder));
    MakeWayOut(folder, owners);
    CHECK(BytesOfJob(folder, all) == 0);
    DeleteOfJob(folder);
    CHECK_FALSE(fs::exists(folder));
    CHECK(all);
    CHECK(fs::file_size(owners / "file") == 7);
    fs::remove_all(owners);
}

TEST_CASE("Nodes that share a folder clean it only when they are alone", "[job][data]") {
    namespace fs = std::filesystem;
    using cyxwiz::servernode::core::FolderUse;
    const fs::path folder = fs::temp_directory_path() / ("cyxwiz_folder_use_" + std::to_string(std::time(nullptr)));
    int cleaned = 0;
    const auto clean = [&cleaned] { ++cleaned; };
    {
        auto first = std::make_unique<FolderUse>(folder, clean);
        CHECK(first->Cleaned());
        const FolderUse second(folder, clean);
        CHECK_FALSE(second.Cleaned());
        // The first starts again while the second works on
        first.reset();
        CHECK_FALSE(FolderUse(folder, clean).Cleaned());
        CHECK(cleaned == 1);
    }

    {
        // Who comes while it is cleaned waits, and does not clean what was just made
        std::atomic<bool> second_there{false};
        std::thread second;
        std::unique_ptr<FolderUse> second_use;
        const FolderUse alone(folder, [&] {
            second = std::thread([&] {
                second_use = std::make_unique<FolderUse>(folder, clean);
                second_there = true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            CHECK_FALSE(second_there);
        });
        second.join();
        CHECK(alone.Cleaned());
        CHECK_FALSE(second_use->Cleaned());
    }

    // A folder that cannot be: nothing is cleaned
    std::ofstream(folder / "a file") << "x";
    CHECK_FALSE(FolderUse(folder / "a file" / "below", clean).Cleaned());
    CHECK(cleaned == 1);
    CHECK(fs::remove_all(folder) > 0);
}

TEST_CASE("JobExecutionService - Multiple Concurrent Jobs", "[p2p][concurrent]") {
    JobExecutionServiceTest test;
    RestoreJobLimits restore;

    // Six Engines at the same moment: exactly as many get in as the owner allows
    const int num_jobs = 6;
    const int allowed = GENERATE(6, 2);
    cyxwiz::servernode::SetJobLimits(true, allowed);
    std::vector<std::thread> job_threads;
    std::atomic<int> completed_jobs{0};

    for (int i = 0; i < num_jobs; i++) {
        job_threads.emplace_back([&test, i, &completed_jobs]() {
            std::string job_id = "concurrent_job_" + std::to_string(i);
            // Its own connection: the node knows an Engine by it
            grpc::ChannelArguments own;
            own.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
            const auto engine = JobExecutionService::NewStub(
                grpc::CreateCustomChannel("127.0.0.1:" + std::to_string(test.service->BoundPort()),
                                          grpc::InsecureChannelCredentials(), own));

            // Connect
            ConnectRequest conn_req;
            conn_req.set_job_id(job_id);
            conn_req.set_auth_token(GenerateTestJwt(job_id));
            conn_req.set_engine_version("1.0.0");

            ConnectResponse conn_resp;
            grpc::ClientContext conn_ctx;
            SetRpcDeadline(conn_ctx);
            engine->ConnectToNode(&conn_ctx, conn_req, &conn_resp);

            // Send job
            SendJobRequest job_req;
            job_req.set_job_id(job_id);
            auto* config = job_req.mutable_config();
            config->set_job_id(job_id);
            config->set_job_type(JOB_TYPE_TRAINING);
            config->set_dataset_uri("remote://engine");
            config->set_epochs(2);

            SendJobResponse job_resp;
            grpc::ClientContext job_ctx;
            SetRpcDeadline(job_ctx);
            auto status = engine->SendJob(&job_ctx, job_req, &job_resp);

            if (status.ok() && job_resp.accepted()) {
                completed_jobs++;
            }
        });
    }

    // Wait for all jobs
    for (auto& thread : job_threads) {
        thread.join();
    }

    REQUIRE(completed_jobs == allowed);
}

// ===== JobExecutor: local jobs train through the shared core (TOFIX118 P2) =====

namespace {

struct JobOutcome {
    std::mutex mutex;
    std::condition_variable done;
    bool finished = false;
    bool success = false;
    std::string error;
    int last_epoch = 0;  // of the last report
    cyxwiz::TrainingFailureKind failure = cyxwiz::TrainingFailureKind::None;
};

// Runs one job and waits for its completion callback. `prepare` can change the executor and
// the callbacks before.
template <class Prepare>
void RunJob(cyxwiz::servernode::JobExecutor& executor, const JobConfig& config, JobOutcome& outcome, Prepare prepare,
            const std::string& reservation = {}) {
    cyxwiz::servernode::JobExecutor::JobCallbacks callbacks;
    callbacks.progress = [&outcome](const std::string&, double, const cyxwiz::servernode::TrainingMetrics& metrics) {
        std::lock_guard<std::mutex> lock(outcome.mutex);
        outcome.last_epoch = metrics.current_epoch;
    };
    callbacks.completion = [&outcome, &executor](const std::string& id, bool success, const std::string& error) {
        const auto failure = executor.GetJobFailure(id);
        std::lock_guard<std::mutex> lock(outcome.mutex);
        outcome.finished = true;
        outcome.success = success;
        outcome.error = error;
        outcome.failure = failure;
        outcome.done.notify_all();
    };
    prepare(executor, callbacks);
    executor.SetJobCallbacks(config.job_id(), std::move(callbacks));
    REQUIRE(executor.ExecuteJobAsync(config, reservation));
    {
        std::unique_lock<std::mutex> lock(outcome.mutex);
        REQUIRE(outcome.done.wait_for(lock, std::chrono::minutes(3), [&outcome] { return outcome.finished; }));
    }
    // The worker drops its job state after the callback; wait for that before
    // the executor goes away.
    for (int i = 0; i < 500 && executor.GetActiveJobCount() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(executor.GetActiveJobCount() == 0);
    std::error_code none;
    const auto containers = cyxwiz::servernode::NodeDataRoot() / "containers";
    CHECK(std::filesystem::directory_iterator(containers, none) == std::filesystem::directory_iterator());
}

// On a fresh executor
template <class Prepare>
void RunLocalJob(const JobConfig& config, JobOutcome& outcome, const std::filesystem::path& program, Prepare prepare) {
    RunJob(*MakeExecutor(program), config, outcome, prepare);
}

void RunLocalJob(const JobConfig& config, JobOutcome& outcome, const std::filesystem::path& program = CYXWIZ_NODE_JOB) {
    RunLocalJob(config, outcome, program, [](auto&, auto&) {});
}

}  // namespace

TEST_CASE("JobExecutor - trains a graph job through the shared core", "[job_executor][training]") {
    namespace fs = std::filesystem;
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_node_job_executor_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path parquet = DataOfJob("node_graph_job", "tokens.parquet");
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8));
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    JobConfig config;
    config.set_job_id("node_graph_job");
    config.set_job_type(JOB_TYPE_TRAINING);
    auto graph = cyxwiz::test::LoadTokenWindowGraph(root);
    for (auto& node : graph["nodes"]) {
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataLoader)) {
            node["parameters"]["checkpoint_dir"] = (work / "checkpoints").string();
        }
    }
    config.set_model_definition(graph.dump());
    config.set_dataset_uri("file://" + parquet.generic_string());
    config.set_epochs(2);

    JobOutcome outcome;
    RunLocalJob(config, outcome);
    INFO(outcome.error);
    CHECK(outcome.success);
    CHECK(outcome.last_epoch == 2);
    fs::remove_all(work, ec);
}

TEST_CASE("A job re-sent after an interruption resumes from its checkpoints", "[job_executor][resume]") {
    namespace fs = std::filesystem;
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_node_resume_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    // The node's data root (and so its checkpoints) for this test only.
    const DataDir data_dir(work / "node");
    const fs::path parquet = DataOfJob("node_resume_job", "tokens.parquet");
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8));
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    JobConfig config;
    config.set_job_id("node_resume_job");
    config.set_job_type(JOB_TYPE_TRAINING);
    auto graph = cyxwiz::test::LoadTokenWindowGraph(root);
    for (auto& node : graph["nodes"]) {
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataLoader)) {
            node["parameters"]["checkpoint_dir"] = (work / "best").string();
        }
    }
    config.set_model_definition(graph.dump());
    config.set_dataset_uri("file://" + parquet.generic_string());
    config.set_epochs(3);
    const fs::path checkpoints = cyxwiz::servernode::NodeJobCheckpointDir(config.job_id());

    struct Run {
        std::mutex mutex;
        std::condition_variable done;
        bool finished = false;
        bool success = false;
        int first_running_epoch = 0;
        int checkpoints_reported = 0;
        bool checkpoints_cleaned = false;
    };
    const auto run_job = [&](Run& run, bool cancel_after_epoch_1) {
        const auto one = MakeExecutor();
        auto& executor = *one;
        cyxwiz::servernode::JobExecutor::JobCallbacks callbacks;
        callbacks.progress = [&](const std::string&, double, const cyxwiz::servernode::TrainingMetrics& m) {
            std::lock_guard<std::mutex> lock(run.mutex);
            if (run.first_running_epoch == 0 && m.running_epoch > 0) {
                run.first_running_epoch = m.running_epoch;
                // The hourly clean-up, at the worst moment, and with a date that only the job's program gives it
                std::error_code none_yet;
                fs::last_write_time(checkpoints, fs::file_time_type::clock::now() - std::chrono::hours(24 * 30), none_yet);
                cyxwiz::servernode::DeleteLeftoversOfJobs(cyxwiz::servernode::NodeDataRoot(), false);
                run.checkpoints_cleaned = !fs::exists(checkpoints);
            }
        };
        callbacks.checkpoint = [&](const std::string& id, const std::string&, int, int) {
            {
                std::lock_guard<std::mutex> lock(run.mutex);
                ++run.checkpoints_reported;
            }
            if (cancel_after_epoch_1) {
                executor.CancelJob(id, {cyxwiz::TrainingFailureKind::Cancelled, "the test stopped it"});
                // Hold the run until the cancel lands (200 ms poll), so that it
                // cannot finish epoch 2 and checkpoint it first.
                std::this_thread::sleep_for(std::chrono::milliseconds(600));
            }
        };
        callbacks.completion = [&](const std::string&, bool success, const std::string&) {
            std::lock_guard<std::mutex> lock(run.mutex);
            run.finished = true;
            run.success = success;
            run.done.notify_all();
        };
        executor.SetJobCallbacks(config.job_id(), std::move(callbacks));
        REQUIRE(executor.ExecuteJobAsync(config));
        std::unique_lock<std::mutex> lock(run.mutex);
        REQUIRE(run.done.wait_for(lock, std::chrono::minutes(3), [&run] { return run.finished; }));
        lock.unlock();
        for (int i = 0; i < 500 && executor.GetActiveJobCount() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    };

    Run interrupted;
    run_job(interrupted, true);
    CHECK_FALSE(interrupted.success);
    CHECK(interrupted.checkpoints_reported >= 1);
    CHECK(cyxwiz::FindRunCheckpoint(checkpoints, cyxwiz::RunCheckpoint::LatestResume).has_value());

    // Its Engine comes back almost too late
    fs::last_write_time(checkpoints, fs::file_time_type::clock::now() - cyxwiz::servernode::kNodeCheckpointsKept -
                                         std::chrono::hours(1));
    Run resent;
    run_job(resent, false);
    CHECK_FALSE(resent.checkpoints_cleaned);
    CHECK(resent.success);
    CHECK(resent.first_running_epoch == 2);  // continued after epoch 1, not from the start
    fs::remove_all(work, ec);
}

TEST_CASE("JobExecutor - refuses jobs the shared core cannot train", "[job_executor][refusal]") {
    const std::string graph =
        cyxwiz::test::LoadTokenWindowGraph(std::filesystem::path(CYXWIZ_SOURCE_ROOT)).dump();
    struct Case {
        const char* name;
        std::string model_definition;
        std::string dataset_uri;
        const char* reason;
        cyxwiz::TrainingFailureKind failure;
    };
    const std::vector<Case> cases = {
        {"no graph", "", "", "no model definition", cyxwiz::TrainingFailureKind::Refused},
        {"retired MNIST loader", graph, "file://mnist/./data/mnist", "retired loader",
         cyxwiz::TrainingFailureKind::DataError},
        {"mock data", graph, "mock://random", "mock datasets are not trained", cyxwiz::TrainingFailureKind::DataError},
        {"unknown scheme", graph, "ipfs://QmTest123", "unsupported dataset_uri scheme",
         cyxwiz::TrainingFailureKind::DataError},
    };
    for (const auto& c : cases) {
        SECTION(c.name) {
            JobConfig config;
            config.set_job_id(std::string("refused_") + c.name);
            config.set_job_type(JOB_TYPE_TRAINING);
            config.set_model_definition(c.model_definition);
            config.set_dataset_uri(c.dataset_uri);
            JobOutcome outcome;
            RunLocalJob(config, outcome);
            INFO(outcome.error);
            CHECK_FALSE(outcome.success);
            CHECK(outcome.error.find(c.reason) != std::string::npos);
            CHECK(outcome.failure == c.failure);
            CHECK(outcome.last_epoch == 0);
        }
    }
}

// ===== Each job trains in a program of its own =====

namespace {

// A program of this test, or of one it started, has ended
bool Gone(std::uint32_t id) {
#ifdef _WIN32
    const HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, id);
    if (!process) return true;
    const bool gone = WaitForSingleObject(process, 0) == WAIT_OBJECT_0;
    CloseHandle(process);
    return gone;
#else
    return waitpid(static_cast<pid_t>(id), nullptr, WNOHANG) > 0 || (kill(static_cast<pid_t>(id), 0) != 0 && errno == ESRCH);
#endif
}

bool GoneSoon(std::uint32_t id) {
    for (int i = 0; i < 1000 && !Gone(id); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return Gone(id);
}

// As a fault in it would
void BreakOff(std::uint32_t id) {
#ifdef _WIN32
    const HANDLE process = OpenProcess(PROCESS_TERMINATE, FALSE, id);
    REQUIRE(process);
    TerminateProcess(process, 0xC0000005);
    CloseHandle(process);
#else
    kill(static_cast<pid_t>(id), SIGSEGV);
#endif
}

// A job for the program that misbehaves: `does` says how
JobConfig Misbehaving(const std::string& does) {
    JobConfig config;
    config.set_job_id("misbehaves " + does);
    config.set_model_definition(does);
    return config;
}

// The file of a job's model as it was before its program wrote it
std::string ModelFileOf(cyxwiz::IExecutableModel& model) {
    std::ostringstream out;
    const auto number = [&out](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
    const auto parameters = model.GetParameters();
    out.write("CYXW", 4);
    number(static_cast<std::uint32_t>(parameters.size()));
    for (const auto& [name, tensor] : parameters) {
        number(static_cast<std::uint32_t>(name.size()));
        out << name;
        number(static_cast<std::uint32_t>(tensor.Shape().size()));
        for (const std::size_t dim : tensor.Shape()) number(static_cast<std::uint64_t>(dim));
        const std::uint64_t bytes = tensor.NumElements() * sizeof(float);
        number(bytes);
        out.write(static_cast<const char*>(tensor.ReadData()), static_cast<std::streamsize>(bytes));
    }
    return out.str();
}

std::string FileBytes(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST_CASE("A job whose program breaks off or makes no sense ends, and nothing else does", "[job_program]") {
    using Kind = cyxwiz::TrainingFailureKind;
    struct Case {
        const char* does;
        Kind failure;
        const char* reason;
    };
#ifdef _WIN32
    constexpr const char* kFault = "broke off (code 0xC0000005)";
#else
    constexpr const char* kFault = "broke off (signal 11)";
#endif
    const auto c = GENERATE_REF(values<Case>({
        {"ends before it has its device", Kind::Internal, "before it had begun (code 9)"},
        {"no memory before it has its device", Kind::Internal, "no memory left"},
        {"says no memory before it has its device", Kind::Internal, "no room"},
        {"crash", Kind::Crashed, kFault},
        {"no memory", Kind::OutOfMemory, "no memory left"},
        {"a batch before the start", Kind::Crashed, "out of its turn"},
        {"finished without a start", Kind::Crashed, "had not started"},
        {"text", Kind::Crashed, "a message too long"},
        {"a long message", Kind::Crashed, "a message too long"},
        {"no message", Kind::Crashed, "no message"},
        {"nothing said", Kind::Crashed, "the node does not know"},
        {"a batch again", Kind::Crashed, "a batch that cannot be"},
        {"an epoch too many", Kind::Crashed, "a batch that cannot be"},
        {"no number", Kind::Crashed, "not a number"},
        {"no end", Kind::Crashed, "not a number"},
        {"a checkpoint without a hash", Kind::Crashed, "a checkpoint that cannot be"},
        {"a model nobody asked for", Kind::Crashed, "nobody asked it"},
        {"stopped by nobody", Kind::Crashed, "without being told"},
        {"an unknown failure", Kind::Crashed, "no reason the node knows"},
        {"a reason without a failure", Kind::Crashed, "did not fail"},
        {"more tokens than there are numbers", Kind::Crashed, "something that cannot be"},
        {"says no more", Kind::Crashed, "stopped talking"},
    }));
    INFO(c.does);
    JobOutcome outcome;
    RunLocalJob(Misbehaving(c.does), outcome, CYXWIZ_MISBEHAVING_NODE_JOB);
    INFO(outcome.error);
    CHECK_FALSE(outcome.success);
    CHECK(outcome.failure == c.failure);
    CHECK(outcome.error.find(c.reason) != std::string::npos);
    CHECK(outcome.error.find(cyxwiz::PathText(cyxwiz::servernode::NodeDataRoot())) == std::string::npos);
    CHECK(Listed(Misbehaving(c.does).job_id()).phase == cyxwiz::servernode::core::JobPhase::Failed);
    CHECK(cyxwiz::servernode::core::OwnPrograms().empty());
}

TEST_CASE("A program that cannot be started is the node's fault", "[job_program]") {
    JobOutcome outcome;
    RunLocalJob(Misbehaving("crash"), outcome, cyxwiz::servernode::NodeDataRoot() / "no_such_program");
    INFO(outcome.error);
    CHECK_FALSE(outcome.success);
    CHECK(outcome.failure == cyxwiz::TrainingFailureKind::Internal);
    CHECK(outcome.error.find("this node could not start the program that trains jobs: ") == 0);
    CHECK(outcome.error.find("no_such_program") == std::string::npos);
}

TEST_CASE("A program that does not stop is ended in its time", "[job_program]") {
    const bool with_checkpoint = GENERATE(false, true);
    const auto config = Misbehaving("hang");
    std::uint32_t id = 0;
    JobOutcome outcome;
    const auto start = std::chrono::steady_clock::now();
    RunLocalJob(config, outcome, CYXWIZ_MISBEHAVING_NODE_JOB, [&](auto& executor, auto& callbacks) {
        executor.SetStopLimits({std::chrono::milliseconds(300), std::chrono::milliseconds(600)});
        callbacks.progress = [&](const std::string& job, double, const auto&) {
            id = cyxwiz::servernode::core::OwnPrograms().at(0);
            const cyxwiz::servernode::StopReason why{cyxwiz::TrainingFailureKind::Cancelled, "the test stopped it"};
            with_checkpoint ? executor.StopJobWithCheckpoint(job, why) : executor.CancelJob(job, why);
        };
    });
    const auto took = std::chrono::steady_clock::now() - start;
    CHECK_FALSE(outcome.success);
    CHECK(outcome.error == (with_checkpoint ? "Training failed" : "Job cancelled by user"));
    CHECK(outcome.failure == cyxwiz::TrainingFailureKind::None);
    CHECK(ListedState(config.job_id()) == "stopped: the test stopped it");
    CHECK(took > std::chrono::milliseconds(with_checkpoint ? 600 : 300));
    CHECK(took < std::chrono::seconds(20));
    REQUIRE(id != 0);
    CHECK(Gone(id));
}

TEST_CASE("A stopped job stays a stopped one, whatever its model comes to", "[job_program]") {
    const auto config = Misbehaving("stops, and breaks off with its model");
    std::string problem;
    JobOutcome outcome;
    RunLocalJob(config, outcome, CYXWIZ_MISBEHAVING_NODE_JOB, [&](auto& executor, auto& callbacks) {
        callbacks.progress = [&](const std::string& job, double, const auto&) {
            executor.CancelJob(job, {cyxwiz::TrainingFailureKind::Cancelled, "the test stopped it"});
        };
        callbacks.save = [&](const std::string& job, bool finished, std::string& why) {
            CHECK_FALSE(finished);
            CHECK_FALSE(executor.SaveModel(job, cyxwiz::servernode::NodeJobModelDir(job) / "model.weights", why));
            problem = why;
        };
    });
    CHECK(problem.find("broke off (code 9)") != std::string::npos);
    CHECK_FALSE(outcome.success);
    CHECK(outcome.error == "Job cancelled by user");
    CHECK(outcome.failure == cyxwiz::TrainingFailureKind::None);
    CHECK(ListedState(config.job_id()) == "stopped: the test stopped it");
}

TEST_CASE("A stop is waited for as long as it may take", "[job_program]") {
    cyxwiz::servernode::JobExecutor executor("test_node", CYXWIZ_MISBEHAVING_NODE_JOB);
    CHECK(executor.LongestStop() > cyxwiz::servernode::JobStopLimits{}.save);
    executor.SetStopLimits({std::chrono::minutes(20), std::chrono::minutes(30)});
    CHECK(executor.LongestStop() > std::chrono::hours(1));
}

TEST_CASE("A model is a file of the job's own", "[job_program]") {
    namespace fs = std::filesystem;
    struct Case {
        const char* does;
        const char* problem;
    };
    const auto c = GENERATE(values<Case>({{"model", ""},
                                          {"model nowhere", "it is not there"},
                                          {"model that is a folder", "it is not a file of its own"},
                                          {"model of somebody else", "it is not a file of its own"},
                                          {"model and no answer", "it took too long"}}));
    INFO(c.does);
    const auto config = Misbehaving(c.does);
    const auto file = cyxwiz::servernode::NodeJobModelDir(config.job_id()) / "model.weights";
    fs::create_directories(file.parent_path());
    std::string problem = "not asked";
    std::thread stop;
    JobOutcome outcome;
    RunLocalJob(config, outcome, CYXWIZ_MISBEHAVING_NODE_JOB, [&](auto& executor, auto& callbacks) {
        executor.SetStopLimits({std::chrono::minutes(1), std::chrono::milliseconds(300)});
        callbacks.save = [&](const std::string& job, bool finished, std::string& why) {
            CHECK(finished);
            if (std::string_view(c.does) == "model and no answer") {
                stop = std::thread([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    executor.CancelJob(job, {cyxwiz::TrainingFailureKind::Cancelled, "the test stopped it"});
                });
            }
            executor.SaveModel(job, file, why);
            CHECK(cyxwiz::servernode::core::OwnPrograms().size() == 1);
            problem = why;
        };
    });
    if (stop.joinable()) stop.join();
    CHECK(problem == c.problem);
    CHECK(outcome.success == problem.empty());
    CHECK(outcome.error == problem);
    fs::remove_all(file.parent_path());
}

TEST_CASE("A model is not taken through a folder that leads elsewhere", "[job_program]") {
    namespace fs = std::filesystem;
    using cyxwiz::servernode::WrongWithModelFile;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_model_file_" + std::to_string(std::random_device{}()));
    fs::create_directories(work / "elsewhere");
    std::ofstream(work / "elsewhere" / "model") << "the owner's";
    CHECK(WrongWithModelFile(work / "elsewhere" / "model") == "");
    CHECK(WrongWithModelFile(work / "nowhere" / "model") != "");
#ifdef _WIN32
    // A junction: every user can make one
    const auto command = L"mklink /J \"" + (work / "link").wstring() + L"\" \"" + (work / "elsewhere").wstring() + L"\" >NUL";
    REQUIRE(_wsystem(command.c_str()) == 0);
#else
    fs::create_directory_symlink(work / "elsewhere", work / "link");
    fs::create_symlink(work / "elsewhere" / "model", work / "named");
    CHECK(WrongWithModelFile(work / "named") == "it is not a file of its own");
#endif
    REQUIRE(fs::exists(work / "link" / "model"));
    CHECK(WrongWithModelFile(work / "link" / "model") == "its folder is not the node's own");
    fs::remove(work / "link");
    fs::remove_all(work);
}

TEST_CASE("The program of a job knows nothing of the node's", "[job_program]") {
    using cyxwiz::servernode::JobMayKnow;
    for (const char* name : {"PATH", "Path", "SystemRoot", "CUDA_PATH", "AF_OPENCL_DEFAULT_DEVICE", "CYXWIZ_RUNTIME_SET_ID",
                             "RUSTICL_ENABLE", "ZES_ENABLE_SYSMAN", "GOMP_CPU_AFFINITY"}) {
        CHECK(JobMayKnow(name));
    }
    for (const char* name : {"CYXWIZ_NODE_DATA_DIR", "USERNAME", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "AF_TOKEN", "=C:", ""}) {
        CHECK_FALSE(JobMayKnow(name));
    }

    // In a data folder that only this test's environment names
    const DataDir own(std::filesystem::temp_directory_path() / ("cyxwiz_knows_" + std::to_string(std::random_device{}())));
    JobOutcome outcome;
    RunLocalJob(Misbehaving("says what it knows"), outcome, CYXWIZ_MISBEHAVING_NODE_JOB);
    INFO(outcome.error);
    CHECK(outcome.error.find("CYXWIZ_DEBUG_RUN_ROOT\n") != std::string::npos);
    CHECK(outcome.error.find("CYXWIZ_NODE_DATA_DIR") == std::string::npos);
    CHECK(outcome.error.find("argument ") == std::string::npos);
    std::filesystem::remove_all(cyxwiz::servernode::NodeDataRoot().parent_path());
}

TEST_CASE("The node answers how much memory a job may take", "[job_program]") {
    std::uint64_t asked = 0;
    JobOutcome outcome;
    RunLocalJob(Misbehaving("much too much memory"), outcome, CYXWIZ_MISBEHAVING_NODE_JOB, [&](auto&, auto& callbacks) {
        callbacks.memory = [&](const std::string&, std::uint64_t bytes, cyxwiz::AdmissionDecision& decision) {
            asked = bytes;
            decision = {false, cyxwiz::TrainingFailureKind::OutOfMemory, "so much is not there"};
        };
    });
    CHECK(asked == std::numeric_limits<std::uint64_t>::max());
    CHECK(outcome.failure == cyxwiz::TrainingFailureKind::OutOfMemory);
    CHECK(outcome.error == "so much is not there");
}

TEST_CASE("A job whose program is gone leaves the others alone, and can go on", "[p2p][job_program]") {
    FakeCentral central;
    JobExecutionServiceTest test;
    test.service->SetNodeClient(central.RegisteredNode());
    RestoreJobLimits restore;
    cyxwiz::servernode::SetJobLimits(true, 2);

    RemoteGraphJob files, other_files;
    const auto config = FreshRemoteJob("breaks_off", 40, files);
    REQUIRE(SendJobAs(test, config) == "");
    EngineStream engine(test, "breaks_off");
    REQUIRE(engine.Until(files, [](const TrainingUpdate& update) { return update.has_checkpoint(); }));
    const auto programs = cyxwiz::servernode::core::OwnPrograms();
    REQUIRE(programs.size() == 1);

    grpc::Status status;
    std::vector<TrainingUpdate> updates;
    REQUIRE(SendJobAs(test, FreshRemoteJob("goes_on", 3, other_files)) == "");
    std::thread other([&] { updates = RunAsEngine(test, "goes_on", other_files, status, GenerateTestJwt("goes_on")); });
    BreakOff(programs[0]);
    const bool ended = engine.Until(files, Ended);
    other.join();

    REQUIRE(ended);
    REQUIRE(engine.update.has_error());
    CHECK(engine.update.error().error_code() == "CRASHED");
    CHECK(engine.update.error().error_message().find("the program that trained this job broke off (") == 0);
    CHECK(engine.update.error().recoverable());
    CHECK(central.WaitFor("job breaks_off cannot train"));
    CHECK(central.WaitFor("job goes_on done"));
    CHECK(std::any_of(updates.begin(), updates.end(),
                      [](const TrainingUpdate& update) { return update.complete().success(); }));

    // Sent again, it goes on from its checkpoint
    REQUIRE(engine.SendNext(config));
    REQUIRE(engine.Until(files, Progress));
    CHECK(engine.update.progress().current_epoch() > 1);
    REQUIRE(engine.Until(files, Ended));
    INFO(engine.update.error().error_message());
    CHECK(engine.update.complete().success());
}

TEST_CASE("The program of a job ends when nobody is left to train for", "[job_program]") {
    cyxwiz::core::ChildProgramStart start;
    start.program = CYXWIZ_NODE_JOB;
    start.pipes = true;
    start.ends_with_parent = false;  // the system does not end it here: it has to hear it
    std::string error;
    auto program = cyxwiz::core::ChildProgram::Start(start, error);
    INFO(error);
    REQUIRE(program);
    char ready[64];
    CHECK(program->Read(ready, sizeof(ready), std::chrono::seconds(20)) > 0);
    const auto id = program->Id();
#ifndef _WIN32
    // A service manager tells every program of the node to end: that is for the node to say
    kill(static_cast<pid_t>(id), SIGTERM);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
#endif
    CHECK(program->Running());
    program.reset();
    CHECK(GoneSoon(id));
}

#ifdef _WIN32
// Whether Windows knows this container: it keeps a list in the registry
bool OnTheList(const std::filesystem::path& container) {
    PSID sid = nullptr;
    wchar_t* text = nullptr;
    REQUIRE(SUCCEEDED(DeriveAppContainerSidFromAppContainerName(container.c_str(), &sid)));
    REQUIRE(ConvertSidToStringSidW(sid, &text));
    const std::wstring entry = L"Software\\Classes\\Local Settings\\Software\\Microsoft\\Windows\\CurrentVersion\\AppContainer\\"
                               L"Mappings\\" + std::wstring(text);
    LocalFree(text);
    FreeSid(sid);
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, entry.c_str(), 0, KEY_READ, &key) != ERROR_SUCCESS) return false;
    RegCloseKey(key);
    return true;
}

int RightsOn(const std::filesystem::path& folder) {
    PACL acl = nullptr;
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    GetNamedSecurityInfoW(folder.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &acl, nullptr, &descriptor);
    const int count = acl ? acl->AceCount : 0;
    LocalFree(descriptor);
    return count;
}
#endif

// Whether nothing is in a folder, or the folder is not there
bool IsEmpty(const std::filesystem::path& folder) {
    std::error_code not_there;
    return !std::filesystem::exists(folder) || std::filesystem::is_empty(folder, not_there);
}

// Not one of the tests: what the next one starts, and ends in the middle of its job
TEST_CASE("A node that is ended", "[.][node_that_is_ended]") {
    const auto said = std::filesystem::path(std::getenv("CYXWIZ_TEST_SAYS_ID"));
    const DataDir own(said.parent_path());  // the next one deletes it
    JobOutcome outcome;
    RunLocalJob(Misbehaving("hang"), outcome, CYXWIZ_MISBEHAVING_NODE_JOB, [&](auto&, auto& callbacks) {
        callbacks.progress = [&](const std::string&, double, const auto&) {
            std::ofstream(said) << cyxwiz::servernode::core::OwnPrograms().at(0) << "\n";
        };
    });
}

TEST_CASE("A node that is ended takes the programs of its jobs along", "[job_program]") {
    const auto folder = std::filesystem::temp_directory_path() / ("cyxwiz_ended_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(folder);
    cyxwiz::core::ChildProgramStart start;
    start.program = CYXWIZ_THIS_TEST;
    start.arguments = {"[node_that_is_ended]"};
    start.environment = {{"CYXWIZ_TEST_SAYS_ID", (folder / "id").string()}};
    start.ends_with_parent = false;  // the job's program belongs to it alone
    std::string error;
    const auto node = cyxwiz::core::ChildProgram::Start(start, error);
    INFO(error);
    REQUIRE(node);
    std::string id;
    for (int i = 0; i < 3000 && (id.empty() || id.back() != '\n'); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        id = FileBytes(folder / "id");
    }
    const auto program = static_cast<std::uint32_t>(std::strtoul(id.c_str(), nullptr, 10));
    const bool ran = program != 0 && !Gone(program);
    node->End();
    REQUIRE(ran);
    CHECK(GoneSoon(program));
#ifdef _WIN32
    // Its container is still on Windows's list, until a node starts in that folder again
    const auto noted = folder / "cyxwiz-node" / "containers";
    REQUIRE_FALSE(std::filesystem::is_empty(noted));
    const auto name = std::filesystem::directory_iterator(noted)->path().filename();
    CHECK(OnTheList(name));
    cyxwiz::servernode::core::DeleteLeftContainers(folder / "cyxwiz-node");
    CHECK_FALSE(OnTheList(name));
    CHECK(std::filesystem::is_empty(noted));
#endif
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);
}

// ===== Closed in =====

TEST_CASE("A job's program is told where to keep what is its own", "[job_program][closed_in]") {
    using cyxwiz::DeviceType;
    const auto values_on = [](DeviceType type) {
        cyxwiz::servernode::core::SetLentPaths({{type, 0, type != DeviceType::CPU, 0}});
        JobOutcome outcome;
        RunLocalJob(Misbehaving("says what it was told"), outcome, CYXWIZ_MISBEHAVING_NODE_JOB);
        return outcome.error;
    };
    LendAll lend_all;
    const Variable of_the_node("CUDA_VISIBLE_DEVICES", "-1,0");  // no card either
    const auto on_processor = values_on(DeviceType::CPU);
    CAPTURE(on_processor);
    CHECK(on_processor.find("CUDA_VISIBLE_DEVICES=-1\nAF_OPENCL_DEVICE_TYPE=GPU\n") == 0);
    CHECK(values_on(DeviceType::CUDA).find("CUDA_VISIBLE_DEVICES=-1,0\n") == 0);
    // Its devices keep their numbers, for the cards come first
    const bool card = cyxwiz::Device(DeviceType::OPENCL, 0).GetInfo().kind == cyxwiz::DeviceKind::GPU;
    const char* nodes_own = std::getenv("AF_OPENCL_DEVICE_TYPE");
    const std::string only = card ? "GPU" : nodes_own ? nodes_own : "(not set)";
    const auto on_opencl = values_on(DeviceType::OPENCL);
    CAPTURE(on_opencl);
    CHECK(on_opencl.find("CUDA_VISIBLE_DEVICES=-1,0\nAF_OPENCL_DEVICE_TYPE=" + only + "\n") == 0);
#ifdef _WIN32
    const auto run = cyxwiz::PathText(
        cyxwiz::servernode::NodeJobDataDir(Misbehaving("says what it was told").job_id()) / "run");
    for (const char* name : {"APPDATA", "USERPROFILE", "HOME"}) {
        CHECK(on_processor.find("\n" + std::string(name) + "=" + run + "\n") != std::string::npos);
    }
    for (const char* name : {"LOCALAPPDATA", "TEMP"}) {  // Windows makes these of our LOCALAPPDATA
        CHECK(on_processor.find("\n" + std::string(name) + "=" + run + "\\Packages\\") != std::string::npos);
    }
    CHECK(on_processor.find("\nAF_JIT_KERNEL_CACHE_DIRECTORY=" + run + "\\kernels\n") != std::string::npos);
#elif defined(__linux__)
    const auto run = cyxwiz::PathText(
        cyxwiz::servernode::NodeJobDataDir(Misbehaving("says what it was told").job_id()) / "run");
    for (const auto& value : {"HOME=" + run, "TMPDIR=" + run + "/tmp", "XDG_CACHE_HOME=" + run + "/cache",
                              "AF_JIT_KERNEL_CACHE_DIRECTORY=" + run + "/kernels"}) {
        CHECK(on_processor.find("\n" + value + "\n") != std::string::npos);
    }
#endif
}

#if defined(_WIN32) || defined(__linux__)

void RunJob(cyxwiz::servernode::JobExecutor& executor, const JobConfig& config, JobOutcome& outcome) {
    RunJob(executor, config, outcome, [](auto&, auto&) {});
}

TEST_CASE("What a job's program can do on this computer", "[job_program][closed_in]") {
    namespace fs = std::filesystem;
    const auto folder = fs::temp_directory_path() / ("cyxwiz_can_" + std::to_string(std::random_device{}()));
    const DataDir own(folder);
    fs::create_directories(folder);
    const fs::path program = CYXWIZ_MISBEHAVING_NODE_JOB;
    // Beside its program, where its owner may keep them
    const auto settings = program.parent_path() / (folder.filename().string() + ".yaml");
    std::ofstream(settings) << "node:\n";
    std::ofstream(folder / "others.txt") << "the owner's";

    httplib::Server listens;
    const int port = listens.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
#ifdef _WIN32
    const auto node = GetCurrentProcessId();
#else
    const auto node = getpid();
#endif

    JobConfig config;
    config.set_job_id("what_it_can_do");
    std::string does = "says what it can do\n";
    for (const auto& path : {program, folder / "others.txt", settings}) does += cyxwiz::PathText(path) + "\n";
    config.set_model_definition(does + std::to_string(port) + "\n" + std::to_string(node) + "\n");
    const auto what = [&](bool closed_in) {
        cyxwiz::servernode::JobExecutor executor("test_node", program);
        if (closed_in) executor.CloseJobsIn(kBounds);
        JobOutcome outcome;
        RunJob(executor, config, outcome);
        return outcome.error;
    };
    std::string expected = "write the job's folder: yes\n"
                        "read the program's folder: yes\n"
                        "write the program's folder: no\n"
                        "read a file beside the job's: no\n"
                        "write a file beside the job's: no\n"
                        "write where the node does not look: no\n"
                        "read the settings: no\n"
                        "write the settings: no\n"
                        "connect to this computer: no\n"
                        "read the node's memory: no\n"
                        "start a program: no\n";
#ifdef _WIN32
    expected += "see a window: no\n";
#endif
    CHECK(what(true) == expected);
    // Open it can all that but for the folder it does not have, so nothing else is in its way. A
    // computer may have no window.
    auto open = what(false);
    INFO(open);
#ifdef _WIN32
    const std::string no_container = "write where the node does not look: no\n";
    REQUIRE(open.find(no_container) != std::string::npos);
    open.erase(open.find(no_container), no_container.size());
#endif
    CHECK(open.substr(0, open.find(": no\n")).find("start a program: yes\n") != std::string::npos);
    fs::remove(program.parent_path() / "written_by_a_job");
    fs::remove(settings);
    fs::remove_all(folder);
}

TEST_CASE("A job that takes more memory than it may ends alone", "[job_program][closed_in]") {
    LendAll lend_all;
    cyxwiz::servernode::JobExecutor executor("test_node", CYXWIZ_MISBEHAVING_NODE_JOB);
    const auto how_it_ends = [&](std::uint64_t memory) {
        executor.CloseJobsIn({memory, kBounds.disk});
        JobOutcome outcome;
        RunJob(executor, Misbehaving("takes 2 GB of memory"), outcome);
        return std::string(cyxwiz::TrainingFailureCode(outcome.failure)) + " " + outcome.error;
    };
    CHECK(how_it_ends(1ull << 30) == "OUT_OF_MEMORY this node had no memory left for the program that trained this job");
    CHECK(how_it_ends(3ull << 30) == "REFUSED it has them");
    {
        // One that is refused some of it, and can do without, goes on
        executor.CloseJobsIn({1ull << 30, kBounds.disk});
        JobOutcome goes_on;
        RunJob(executor, Misbehaving("asks for too much memory and goes on"), goes_on);
        CHECK(cyxwiz::ClassifyTrainingFailure(goes_on.error) == cyxwiz::TrainingFailureKind::OutOfMemory);
#ifdef __linux__
        JobOutcome reads;  // what it may not write any more, Linux does not count
        RunJob(executor, Misbehaving("takes 2 GB of memory that it only reads"), reads);
        CHECK(reads.failure == cyxwiz::TrainingFailureKind::OutOfMemory);
#endif
    }
    // What is lent of the processor's memory is for the job
    cyxwiz::servernode::core::SetLentPaths({{cyxwiz::DeviceType::CPU, 0, false, 0}});
    cyxwiz::servernode::core::SetNodeDeviceMemory({{cyxwiz::DeviceType::CPU, 0, 2ull << 30}});
    CHECK(how_it_ends(1ull << 30) == "REFUSED it has them");
}

TEST_CASE("A job that fills the disk ends, and whose fault that is", "[job_program][closed_in]") {
    namespace fs = std::filesystem;
    cyxwiz::servernode::JobExecutor executor("test_node", CYXWIZ_MISBEHAVING_NODE_JOB);
    executor.CloseJobsIn({kBounds.memory, 1ull << 30});
    const auto writes_to = cyxwiz::servernode::NodeJobCheckpointDir(Misbehaving("writes 2 GB").job_id());
    const auto look = cyxwiz::servernode::LookAtDisk();
    const auto full = [](const fs::path&, std::error_code&) { return fs::space_info{100ull << 30, 10ull << 30, 10ull << 30}; };
    const bool fills_it = GENERATE(false, true);
    if (fills_it) {
        cyxwiz::servernode::LookAtDisk() = [&](const fs::path& folder, std::error_code& ec) {
            return fs::exists(writes_to / "large") ? full(folder, ec) : look(folder, ec);
        };
    }
    JobOutcome writes, writes_log, writes_deep, writes_behind, writes_closed, writes_nothing;
    RunJob(executor, Misbehaving("writes 2 GB"), writes);
    RunJob(executor, Misbehaving("writes 2 GB into its log"), writes_log);
    RunJob(executor, Misbehaving("writes 2 GB where few look"), writes_deep);
#ifdef _WIN32
    RunJob(executor, Misbehaving("writes 2 GB behind a file"), writes_behind);
#endif
    RunJob(executor, Misbehaving("writes 2 GB that nobody may read"), writes_closed);
    cyxwiz::servernode::LookAtDisk() = full;
    RunJob(executor, Misbehaving("hang"), writes_nothing);
    cyxwiz::servernode::LookAtDisk() = look;
    std::vector<const JobOutcome*> all = {&writes, &writes_log, &writes_deep, &writes_closed};
#ifdef _WIN32
    all.push_back(&writes_behind);
#endif
    for (const auto* job : all) {
        CHECK(job->failure == cyxwiz::TrainingFailureKind::Crashed);  // the job's
        CHECK(job->error == "this job wrote more than the 1 GB that a job may write on this node, so the node ended it");
    }
    CHECK_FALSE(fs::exists(writes_to));
    CHECK_FALSE(fs::exists(cyxwiz::servernode::NodeJobCheckpointDir(Misbehaving("writes 2 GB where few look").job_id())));
    const auto closed = cyxwiz::servernode::NodeJobCheckpointDir(Misbehaving("writes 2 GB that nobody may read").job_id());
    if (fs::exists(closed)) OpenAgain(closed / "closed");  // an administrator's program deletes it
    fs::remove_all(closed);
    CHECK(writes_nothing.failure == cyxwiz::TrainingFailureKind::Internal);  // the node's
    CHECK(writes_nothing.error == std::string(cyxwiz::servernode::kDiskIsFull) + ", so the node ended the job");
}

#ifdef _WIN32
// An administrator may look into each folder, and over SSH a program of theirs has that right at once
static void GiveUpToLookIntoEachFolder() {
    HANDLE token = nullptr;
    REQUIRE(OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &token));
    for (const wchar_t* right : {L"SeBackupPrivilege", L"SeRestorePrivilege"}) {
        TOKEN_PRIVILEGES without{1};
        REQUIRE(LookupPrivilegeValueW(nullptr, right, &without.Privileges[0].Luid));
        AdjustTokenPrivileges(token, FALSE, &without, 0, nullptr, nullptr);
    }
    CloseHandle(token);
}
#endif

TEST_CASE("A job that hides what it writes ends, and it is its own fault", "[job_program][closed_in]") {
    namespace fs = std::filesystem;
#ifdef _WIN32
    GiveUpToLookIntoEachFolder();
#endif
    cyxwiz::servernode::JobExecutor executor("test_node", CYXWIZ_MISBEHAVING_NODE_JOB);
    executor.CloseJobsIn({kBounds.memory, 64ull << 20});
    const auto folder_of = [](const char* does) { return cyxwiz::servernode::NodeJobCheckpointDir(Misbehaving(does).job_id()); };
    JobOutcome closed, nameless;
    RunJob(executor, Misbehaving("keeps the node out"), closed);
    CHECK(closed.failure == cyxwiz::TrainingFailureKind::Crashed);
    CHECK(closed.error == "this job kept the node from looking at its files, so the node ended it");
#ifdef _WIN32
    // That one is left, and nothing of what was beside it
    const fs::directory_iterator left(folder_of("keeps the node out"));
    CHECK(std::distance(left, fs::directory_iterator()) == 1);
    OpenAgain(folder_of("keeps the node out") / "closed");
    fs::remove_all(folder_of("keeps the node out"));
#else
    CHECK_FALSE(fs::exists(folder_of("keeps the node out")));
    JobOutcome deep;
    RunJob(executor, Misbehaving("goes too deep"), deep);
    CHECK(deep.error == "this job kept the node from looking at its files, so the node ended it");
    CHECK_FALSE(fs::exists(folder_of("goes too deep")));
#endif

    // No list of files has it while it is open, and the disk is full until the job's end
    const auto look = cyxwiz::servernode::LookAtDisk();
    const auto folder = folder_of("takes the name from a file");
    int looks = 0;
    cyxwiz::servernode::LookAtDisk() = [&](const fs::path& disk, std::error_code& ec) {
        if (!fs::exists(folder / "written")) return look(disk, ec);
        const std::uintmax_t left = 10ull << 30;
        return fs::space_info{100ull << 30, left, ++looks <= 2 ? left : left + (65ull << 20)};
    };
    RunJob(executor, Misbehaving("takes the name from a file"), nameless);
    cyxwiz::servernode::LookAtDisk() = look;
    CHECK(nameless.failure == cyxwiz::TrainingFailureKind::Crashed);
    CHECK(nameless.error == "this job wrote more than the 0 GB that a job may write on this node, so the node ended it");
    CHECK_FALSE(fs::exists(folder));
}

#ifdef __linux__
TEST_CASE("The program and its libraries are opened to jobs, and nothing beside them", "[closed_in]") {
    namespace fs = std::filesystem;
    using cyxwiz::servernode::core::OpenProgramToJobs;
    const auto folder = fs::temp_directory_path() / ("cyxwiz_opened_" + std::to_string(std::random_device{}()));
    const auto program = folder / "program";
    fs::create_directories(folder / "elsewhere");
    for (const char* file : {"program", "library.so", "library.so.3.1", "another", "settings.yaml", "notes.so.txt", "elsewhere/other.so"}) {
        std::ofstream(folder / file) << "x";
    }
    CHECK_THROWS_AS(OpenProgramToJobs(program), std::runtime_error);  // nobody may start it
    fs::permissions(program, fs::perms::owner_all);
    std::set<fs::path> of_it;
    for (const auto& path : OpenProgramToJobs(program)) {
        if (cyxwiz::PathText(path).starts_with(cyxwiz::PathText(folder))) of_it.insert(path);
    }
    CHECK(of_it == std::set<fs::path>{program, folder / "library.so", folder / "library.so.3.1"});
    fs::remove_all(folder);
}
#else
TEST_CASE("The program and its libraries are opened to jobs once", "[closed_in]") {
    namespace fs = std::filesystem;
    using cyxwiz::servernode::core::OpenProgramToJobs;
    const auto folder = fs::temp_directory_path() / ("cyxwiz_opened_" + std::to_string(std::random_device{}()));
    const auto program = folder / "program.exe";
    fs::create_directories(folder / "elsewhere");
    for (const char* file : {"program.exe", "library.DLL", "another.exe", "settings.yaml", "elsewhere/other.dll"}) {
        std::ofstream(folder / file) << "x";
    }
    OpenProgramToJobs(CYXWIZ_NODE_JOB);  // and the libraries of this process
    CHECK(OpenProgramToJobs(program) == std::vector{program, folder / "library.DLL"});
    CHECK(OpenProgramToJobs(program).empty());
    fs::rename(folder / "elsewhere" / "other.dll", folder / "other.dll");  // as an installer moves files in
    CHECK(OpenProgramToJobs(program) == std::vector{folder / "other.dll"});
    CHECK(OpenProgramToJobs(program).empty());

    // Copied there by an administrator: all may change it, and the node's account may not say who else
    PSECURITY_DESCRIPTOR rights = nullptr;
    REQUIRE(ConvertStringSecurityDescriptorToSecurityDescriptorA("D:P(A;;0x1301bf;;;WD)(A;;0x1301bf;;;OW)", SDDL_REVISION_1,
                                                                 &rights, nullptr));
    REQUIRE(SetFileSecurityW(program.c_str(), DACL_SECURITY_INFORMATION, rights));
    LocalFree(rights);
    std::string why;
    try {
        OpenProgramToJobs(program);
    } catch (const std::runtime_error& e) {
        why = e.what();
    }
    CHECK(why == "jobs may not read the node's own files, which have to belong to the account that it runs under");
    fs::remove_all(folder);
}

// NOGDI takes it out of Windows's own headers, for the screen's mode that it can have
extern "C" __declspec(dllimport) HDESK WINAPI CreateDesktopW(LPCWSTR, LPCWSTR, void*, DWORD, ACCESS_MASK, LPSECURITY_ATTRIBUTES);

// The rights on it, as Windows writes them
static std::string RightsOn(HANDLE desktop) {
    PSECURITY_DESCRIPTOR rights = nullptr;
    REQUIRE(GetSecurityInfo(desktop, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, nullptr, &rights) == 0);
    char* text = nullptr;
    REQUIRE(ConvertSecurityDescriptorToStringSecurityDescriptorA(rights, SDDL_REVISION_1, DACL_SECURITY_INFORMATION, &text, nullptr));
    const std::string all = text;
    LocalFree(text);
    LocalFree(rights);
    return all;
}

TEST_CASE("The programs of jobs may start on a desktop without a screen", "[closed_in]") {
    const auto station = GetProcessWindowStation();
    const auto screens = RightsOn(station);
    cyxwiz::servernode::core::OpenProgramToJobs(CYXWIZ_NODE_JOB);
    if (screens.find(";;;AC)") != std::string::npos) CHECK(RightsOn(station) == screens);  // Windows opens it to every container

    // As a node has it that was started over SSH: for everyone, which does not count containers
    SECURITY_ATTRIBUTES everyone{sizeof(everyone)};
    REQUIRE(ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:(A;;GA;;;WD)", SDDL_REVISION_1, &everyone.lpSecurityDescriptor, nullptr));
    const auto without = CreateWindowStationW(nullptr, 0, WINSTA_ALL_ACCESS | READ_CONTROL | WRITE_DAC, &everyone);
    if (without) REQUIRE(SetProcessWindowStation(without));  // else this program was started so itself
    std::string rights, again;  // on a desktop of its own
    std::thread([&] {  // a desktop belongs to a thread
        const auto desktop = CreateDesktopW(L"cyxwiz_test", nullptr, nullptr, 0, GENERIC_ALL, &everyone);
        if (!desktop || !SetThreadDesktop(desktop)) return;
        cyxwiz::servernode::core::OpenProgramToJobs(CYXWIZ_NODE_JOB);
        rights = RightsOn(desktop);
        cyxwiz::servernode::core::OpenProgramToJobs(CYXWIZ_NODE_JOB);
        again = RightsOn(desktop);
    }).join();
    SetProcessWindowStation(station);
    INFO(rights);
    CHECK(rights.find("S-1-15-3-") != std::string::npos);  // a capability
    CHECK(again == rights);
}
#endif

TEST_CASE("The node tries the program of jobs", "[job_program][closed_in]") {
    namespace fs = std::filesystem;
    const DataDir own(fs::temp_directory_path() / ("cyxwiz_tried_" + std::to_string(std::random_device{}())));
    const auto root = cyxwiz::servernode::NodeDataRoot();
    CHECK(MakeExecutor()->TryJobProgram() == "");
    for (const char* folder : {"jobs", "checkpoints", "containers", "logs"}) CHECK(IsEmpty(root / folder));
    // A full disk is another matter, and the node says that by itself
    const auto look = cyxwiz::servernode::LookAtDisk();
    cyxwiz::servernode::LookAtDisk() = [](const fs::path&, std::error_code&) { return fs::space_info{100ull << 30, 0, 0}; };
    CHECK(MakeExecutor()->TryJobProgram() == "");
    cyxwiz::servernode::LookAtDisk() = look;
    CHECK(MakeExecutor()->TryJobProgram([] { return true; }) != "");  // the node stops
    // One that runs and cannot train, as its name says
    const auto cannot = fs::path(CYXWIZ_MISBEHAVING_NODE_JOB).replace_filename("cannot-train-here.exe");
    fs::remove(cannot);
    fs::copy_file(CYXWIZ_MISBEHAVING_NODE_JOB, cannot);
    const auto executor = MakeExecutor(cannot);
    for (int i = 0; i < 2; ++i) {
        CHECK(executor->TryJobProgram() == "the program that trains jobs cannot do it here: it has no desktop");
    }
    CHECK(std::distance(fs::directory_iterator(root / "logs"), fs::directory_iterator()) == 2);  // of the one that gave up, too
    fs::remove(cannot);

    std::ofstream(root / "job.exe") << "no program";
    CHECK(MakeExecutor(root / "job.exe")->TryJobProgram().find("could not start the program that trains jobs: ") != std::string::npos);
    CHECK(IsEmpty(root / "containers"));
    fs::remove_all(root.parent_path());
}

TEST_CASE("The node finds out whether jobs train on a path when they are closed in", "[job_program][closed_in]") {
    namespace fs = std::filesystem;
    const DataDir own(fs::temp_directory_path() / ("cyxwiz_paths_" + std::to_string(std::random_device{}())));
    const auto root = cyxwiz::servernode::NodeDataRoot();
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    SECTION("the program of jobs trains there") {
        std::vector<cyxwiz::ProcessDeviceSelection> paths = {{cyxwiz::DeviceType::CPU, 0}};
        // The device of these tests
        if (const auto* device = cyxwiz::Device::GetCurrentDevice(); device && device->GetType() != cyxwiz::DeviceType::CPU) {
            paths.push_back({device->GetType(), device->GetDeviceId()});
        }
        for (const auto& path : paths) {
            INFO(static_cast<int>(path.type));
            CHECK(MakeExecutor()->TryPath(path) == std::optional<std::string>(""));
        }
        for (const char* folder : {"jobs", "checkpoints", "containers", "logs"}) CHECK(IsEmpty(root / folder));
    }
    SECTION("one that does not, as its name says") {
        struct Case {
            const char* name;
            std::optional<std::string> why;
        };
        const auto c = GENERATE(values<Case>({{"works", ""}, {"fails-closed-in", "the card cannot be opened"},
                                              {"never-trains", std::nullopt}, {"has-no-memory-closed-in", std::nullopt},
                                              {"says-no-memory-closed-in", std::nullopt}, {"works-the-second-time", ""}}));
        INFO(c.name);
        const auto program = fs::path(CYXWIZ_MISBEHAVING_NODE_JOB).replace_filename(std::string(c.name) + ".exe");
        fs::remove(program);
        fs::copy_file(CYXWIZ_MISBEHAVING_NODE_JOB, program);
        CHECK(MakeExecutor(program)->TryPath({cyxwiz::DeviceType::CPU, 0}) == c.why);
        // What failed can be read, and only that
        const auto logs = std::distance(fs::directory_iterator(root / "logs"), fs::directory_iterator());
        CHECK(logs == (std::string(c.name) == "works" ? 0 : 1));
        CHECK(MakeExecutor(program)->TryPath({cyxwiz::DeviceType::CPU, 0}, [] { return true; }) == std::nullopt);  // the node stops
        CHECK(IsEmpty(root / "containers"));
        fs::remove(program);
        fs::remove(fs::path(program).replace_filename("the-card-is-free.dll"));
    }
    SECTION("a full disk says nothing of a device") {
        const auto look = cyxwiz::servernode::LookAtDisk();
        cyxwiz::servernode::LookAtDisk() = [](const fs::path&, std::error_code&) { return fs::space_info{100ull << 30, 0, 0}; };
        CHECK(MakeExecutor()->TryPath({cyxwiz::DeviceType::CPU, 0}) == std::nullopt);
        cyxwiz::servernode::LookAtDisk() = look;
    }
    fs::remove_all(root.parent_path());
}

TEST_CASE("A device that a closed-in job could not use is known", "[job_program][closed_in]") {
    namespace core = cyxwiz::servernode::core;
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    core::SetLentPaths({{cyxwiz::DeviceType::CPU, 0}});
    const auto refused = [](const char* does) {
        const auto executor = MakeExecutor(CYXWIZ_MISBEHAVING_NODE_JOB);
        JobOutcome outcome;
        RunJob(*executor, Misbehaving(does), outcome, [](auto&, auto&) {});
        CHECK_FALSE(outcome.success);
        const auto path = executor->TakeRefusedPath();
        CHECK_FALSE(executor->TakeRefusedPath());  // told once
        return path && path->type == cyxwiz::DeviceType::CPU;
    };
    CHECK(refused("ends before it has its device"));
    CHECK_FALSE(refused("no memory before it has its device"));  // that is not the device's fault
    CHECK_FALSE(refused("says no memory before it has its device"));
    CHECK_FALSE(refused("crash"));  // it had its device
    // By its owner's word it is not closed in, and it says so itself
    core::SetLentPaths({{cyxwiz::DeviceType::CPU, 0, false, 0, 0, true}});
    CHECK_FALSE(refused("ends before it has its device"));
    core::SetLentPaths({});
}

TEST_CASE("The jobs of one reservation share what they compiled", "[job_program][closed_in]") {
    namespace fs = std::filesystem;
    const DataDir own(fs::temp_directory_path() / ("cyxwiz_kernels_" + std::to_string(std::random_device{}())));
    const auto root = cyxwiz::servernode::NodeDataRoot();
    const auto executor = MakeExecutor(CYXWIZ_MISBEHAVING_NODE_JOB);
    const auto run = [&](const char* reservation) {
        JobOutcome outcome;
        RunJob(*executor, Misbehaving("keeps a kernel"), outcome, [](auto&, auto&) {}, reservation);
        return outcome.error;
    };
    CHECK(run("one") == "it had none");
#ifdef _WIN32
    const int rights = RightsOn(cyxwiz::servernode::NodeKernelDir("one"));
#endif
    CHECK(run("one") == "it had one");
#ifdef _WIN32
    CHECK(RightsOn(cyxwiz::servernode::NodeKernelDir("one")) == rights);  // and not more with each job
#endif
    CHECK(run("another") == "it had none");
    CHECK(run("") == "it had none");
    CHECK(run("") == "it had none");
    cyxwiz::servernode::DeleteLeftoversOfJobs(root, true);
    CHECK_FALSE(fs::exists(root / "kernels"));
    fs::remove_all(root.parent_path());
}

TEST_CASE("What a reservation compiled goes with it", "[p2p][closed_in]") {
    JobExecutionServiceTest test;
    RemoteGraphJob files;
    REQUIRE(SendJobAs(test, FreshRemoteJob("its_kernels", 1, files)) == "");
    EngineStream engine(test, "its_kernels");
    REQUIRE(engine.Until(files, Ended));
    const auto kernels = cyxwiz::servernode::NodeKernelDir("its_kernels");  // the tickets of this test name it so
    CHECK(std::filesystem::exists(kernels));  // the reservation goes on
    engine.context.TryCancel();
    for (int i = 0; i < 3000 && std::filesystem::exists(kernels); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK_FALSE(std::filesystem::exists(kernels));
}

#endif


TEST_CASE("The model of a job is the same file as ever", "[job_program][training]") {
    namespace fs = std::filesystem;
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_same_model_" + std::to_string(std::random_device{}()));
    fs::create_directories(work);
    const DataDir data_dir(work);
    const fs::path parquet = DataOfJob("same_model", "tokens.parquet");
    const fs::path models = cyxwiz::servernode::NodeJobModelDir("same_model");
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8));
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    JobConfig config;
    config.set_job_id("same_model");
    config.set_model_definition(cyxwiz::test::LoadTokenWindowGraph(root).dump());
    config.set_dataset_uri("file://" + parquet.generic_string());
    config.set_epochs(2);
    const auto model_of_a_run = [&](const char* name) {
        JobOutcome outcome;
        RunLocalJob(config, outcome, CYXWIZ_NODE_JOB, [&](auto& executor, auto& callbacks) {
            fs::create_directories(models);
            callbacks.save = [&](const std::string& job, bool, std::string& why) { executor.SaveModel(job, models / name, why); };
        });
        INFO(outcome.error);
        CHECK(outcome.success);
        CHECK(outcome.last_epoch == 2);
        return FileBytes(models / name);
    };
    const auto trained = model_of_a_run("trained");
    REQUIRE(trained.size() > 1000);

    // The finished run taken up again has nothing left to train, so its model is that of the last checkpoint:
    // in this process, written as the node did before, and in the job's own
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = config.model_definition();
    request.dataset_files["tiny_causal_lm_tokens"] = parquet.generic_string();  // the same words: it is the same data
    request.epochs_override = 2;
    request.resume_checkpoint_root = work / "here";
    request.resume_from = "latest";
    fs::copy(cyxwiz::servernode::NodeJobCheckpointDir("same_model"), work / "here", fs::copy_options::recursive);
    const auto here = cyxwiz::RunGraphTrainingJob(request);
    INFO(here.error);
    REQUIRE(here.ok);
    CHECK(here.timing.batches_trained == 0);
    const auto expected = ModelFileOf(*here.model);
    CHECK((model_of_a_run("again") == expected));
    CHECK((trained == expected));

    // Each run has its log, and leaves no records of its training
    std::string logs;
    for (const auto& log : fs::directory_iterator(cyxwiz::servernode::NodeDataRoot() / "logs")) logs += FileBytes(log);
    CHECK(logs.find("No checkpoint to continue") != std::string::npos);
    CHECK(logs.find("Resuming from ") != std::string::npos);
    CHECK_FALSE(fs::exists(parquet.parent_path() / "run"));
    std::error_code ec;
    fs::remove_all(work, ec);
}

TEST_CASE("Remote jobs fetch the Engine's dataset files, then train", "[remote_dataset]") {
    namespace fs = std::filesystem;
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_node_remote_dataset_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path parquet = work / "tokens.parquet";
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8));
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    // The Engine: its registry (as the graph dataset catalog) and file server.
    const std::string dataset = "tiny_causal_lm_tokens";
    auto engine_dataset = cyxwiz::ArrowDataset::FromParquet(parquet.string(), dataset);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.arrow_dataset = [&](const std::string& name) -> std::shared_ptr<cyxwiz::ArrowDataset> {
        return name == dataset ? engine_dataset : nullptr;
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
    auto graph = cyxwiz::test::LoadTokenWindowGraph(root);
    for (auto& node : graph["nodes"]) {
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataLoader)) {
            node["parameters"]["checkpoint_dir"] = (work / "checkpoints").string();
        }
    }
    network::DatasetFileServer engine;
    std::string error;
    REQUIRE(engine.RegisterJob("remote_job", graph.dump(), work / "engine_cache", error));

    // The stream: node requests reach the Engine, its chunks come back. The
    // first request stalls after one chunk, so the fetcher must resume.
    std::shared_ptr<RemoteDatasetFetcher> fetcher;
    std::vector<std::thread> engine_replies;
    std::atomic<int> requests{0};
    std::atomic<int64_t> resumed_from{-1};
    auto write = [&](const TrainingUpdate& update) {
        if (!update.has_dataset_file_request()) return true;
        const auto request = update.dataset_file_request();
        const int number = ++requests;
        if (number > 1 && resumed_from < 0) resumed_from = request.offset();
        engine_replies.emplace_back([&, request, number] {
            int sent = 0;
            engine.HandleRequest(
                request,
                [&](const DatasetFileChunk& chunk) {
                    if (number == 1 && sent++ > 0) return true;  // stalled connection
                    fetcher->OnChunk(chunk);
                    return true;
                },
                256);
        });
        return true;
    };
    fetcher = std::make_shared<RemoteDatasetFetcher>(write, "remote_job", DataOfJob("remote_job", "node_cache"),
                                                     /*chunk_timeout_ms=*/300, /*max_resumes=*/3);

    JobConfig config;
    config.set_job_id("remote_job");
    config.set_job_type(JOB_TYPE_TRAINING);
    config.set_model_definition(graph.dump());
    config.set_dataset_uri("remote://engine");
    config.set_epochs(1);
    const bool fetched = FetchRemoteJobDatasets(*fetcher, nullptr, config, error);
    INFO(error);
    REQUIRE(fetched);
    CHECK(requests >= 2);
    CHECK(resumed_from == 256);
    CHECK(config.dataset_uri().empty());
    CHECK(config.model_definition().find("node_cache") != std::string::npos);

    // An Engine refusal reaches the node with its reason.
    {
        fs::path unused;
        std::string refusal;
        CHECK_FALSE(fetcher->Fetch("not_in_the_graph", unused, refusal));
        CHECK(refusal.find("not an input") != std::string::npos);
    }
    // The disk is its owner's: what would fill it does not come in
    {
        const auto look = std::exchange(cyxwiz::servernode::LookAtDisk(), [](const fs::path&, std::error_code&) {
            return fs::space_info{100ull << 30, 11ull << 30, (10ull << 30) + 100};
        });
        fs::path unused;
        std::string refusal;
        CHECK_FALSE(fetcher->Fetch(dataset, unused, refusal));
        cyxwiz::servernode::LookAtDisk() = look;
        CHECK(refusal.find("the disk of this node is full") != std::string::npos);
    }

    for (auto& reply : engine_replies) reply.join();
    engine_replies.clear();
    cyxwiz::SetGraphDatasetCatalog({});  // the node has no Engine registry

    JobOutcome outcome;
    RunLocalJob(config, outcome);
    INFO(outcome.error);
    CHECK(outcome.success);
    CHECK(outcome.last_epoch == 1);
    fs::remove_all(work, ec);
}

TEST_CASE("Data that comes faster than the disk takes it waits with its sender", "[remote_dataset]") {
    const auto work = std::filesystem::temp_directory_path() / "cyxwiz_node_fast_data_test";
    std::promise<void> asked, disk_works;
    RemoteDatasetFetcher fetcher(
        [&](const TrainingUpdate&) {
            asked.set_value();
            disk_works.get_future().wait();
            return true;
        },
        "fast_data", work);
    std::thread job([&] {
        std::filesystem::path file;
        std::string error;
        fetcher.Fetch("data", file, error);
    });
    asked.get_future().wait();
    std::atomic<int> taken{0};
    std::thread sender([&] {
        for (int i = 0; i < 1000; ++i) {
            fetcher.OnChunk(DatasetFileChunk());
            ++taken;
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    CHECK(taken < 200);
    disk_works.set_value();
    const auto all_taken = [&](int count) {
        for (int i = 0; i < 1000 && taken < count; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return taken == count;
    };
    CHECK(all_taken(1000));
    sender.join();

    // Nobody takes the rest of a download that was stopped, and nobody waits for that
    fetcher.Cancel();
    job.join();
    for (int i = 0; i < 1000; ++i) fetcher.OnChunk(DatasetFileChunk());
    std::error_code ec;
    std::filesystem::remove_all(work, ec);
}

TEST_CASE("Remote jobs fetch a CyxCloud dataset the Engine never ships", "[remote_dataset][cloud]") {
    namespace fs = std::filesystem;
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_node_cloud_dataset_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path parquet = work / "tokens.parquet";
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8));
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    cyxwiz::SetGraphDatasetCatalog({});  // nothing is loaded on the node

    // The graph's Data Input names a CyxCloud file (TOFIX164 slice 4a).
    auto graph = cyxwiz::test::LoadTokenWindowGraph(root);
    std::string dataset_name;
    for (auto& node : graph["nodes"]) {
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataLoader)) {
            node["parameters"]["checkpoint_dir"] = (work / "checkpoints").string();
        }
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataInput)) {
            dataset_name = node["parameters"].value("dataset_name", std::string());
            node["parameters"]["cloud_dataset_id"] = "3b9d2c1e-5f60-4a71-8b92-c3d4e5f60718";
            node["parameters"]["cloud_file_id"] = "2f1c7f8e-7d3a-4b4e-9c2d-1a2b3c4d5e6f";
            node["parameters"]["cloud_file_name"] = "tokens.parquet";
        }
    }
    REQUIRE_FALSE(dataset_name.empty());

    // The gateway holds the Parquet file; the Engine is never asked.
    cyxwiz::server_node::test::FakeGateway gateway;
    {
        std::ifstream in(parquet, std::ios::binary);
        gateway.service.content.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    gateway.service.chunk_size = 4096;
    std::atomic<bool> engine_asked{false};
    RemoteDatasetFetcher engine_fetcher(
        [&](const TrainingUpdate&) {
            engine_asked = true;
            return true;
        },
        "cloud_job", DataOfJob("cloud_job", "node_cache"), /*chunk_timeout_ms=*/300, /*max_resumes=*/1);
    CloudDatasetFetcher cloud_fetcher(DataOfJob("cloud_job", "node_cache"), gateway.address());

    JobConfig config;
    config.set_job_id("cloud_job");
    config.set_job_type(JOB_TYPE_TRAINING);
    config.set_model_definition(graph.dump());
    config.set_dataset_uri("remote://engine");
    config.set_epochs(1);

    SECTION("a job without the dataset's access is refused before any fetch") {
        std::string error;
        CHECK_FALSE(FetchRemoteJobDatasets(engine_fetcher, &cloud_fetcher, config, error));
        CHECK(error.find("carries no access") != std::string::npos);
        CHECK(error.find(dataset_name) != std::string::npos);
        CHECK(gateway.service.requests == 0);
        CHECK_FALSE(engine_asked);
    }

    SECTION("the file comes from the gateway, then the node trains") {
        auto* source = config.add_cloud_datasets();
        source->set_dataset_name(dataset_name);
        source->set_gateway_address(gateway.address());
        source->set_file_id("2f1c7f8e-7d3a-4b4e-9c2d-1a2b3c4d5e6f");
        source->set_access_token("good-token");
        source->set_file_name("tokens.parquet");
        source->set_size_bytes(gateway.service.content.size());

        std::string error;
        const bool fetched = FetchRemoteJobDatasets(engine_fetcher, &cloud_fetcher, config, error);
        INFO(error);
        REQUIRE(fetched);
        CHECK_FALSE(engine_asked);
        CHECK(gateway.service.requests == 1);
        CHECK(config.dataset_uri().empty());
        CHECK(config.model_definition().find("node_cache") != std::string::npos);
        CHECK(config.model_definition().find(".parquet") != std::string::npos);

        JobOutcome outcome;
        RunLocalJob(config, outcome);
        INFO(outcome.error);
        CHECK(outcome.success);
        CHECK(outcome.last_epoch == 1);
    }
    fs::remove_all(work, ec);
}

TEST_CASE("Registration reports the measured training capability", "[capability]") {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "cyxwiz_node_capability_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    cyxwiz::ScopedComputeRuntimeRootOverrideForTesting runtime_root(root);

    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = "node-capability-test";
    cyxwiz::RouteQualificationRecord gpu;
    gpu.type = cyxwiz::DeviceType::OPENCL;
    gpu.device_id = 0;
    gpu.physical_fingerprint = "uuid:test-gpu";
    gpu.display_name = "Test GPU";
    gpu.driver_version = "32.0";
    gpu.operation_count = gpu.pass_count = 23;
    gpu.certified = true;
    cyxwiz::RouteQualificationRecord cpu = gpu;
    cpu.type = cyxwiz::DeviceType::CPU;
    cpu.physical_fingerprint.clear();
    cpu.display_name = "Test CPU";
    snapshot.routes = {gpu, cpu};
    cyxwiz::InstallRouteQualificationSnapshot(snapshot);

    cyxwiz::TrainingBenchmarkResult measured;
    measured.ok = true;
    measured.backend = "arrayfire_opencl";
    measured.device_id = 0;
    measured.physical_fingerprint = "uuid:test-gpu";
    measured.build = cyxwiz::GetVersionString();
    measured.tokens_per_second = 6585.0;
    measured.step_ms_median = 311.0;
    std::string error;
    REQUIRE(cyxwiz::SaveTrainingBenchmarkResults(cyxwiz::GetTrainingBenchmarkCachePath(), {measured}, error));

    // The score is the speed of the path jobs take, not of the machine's best
    using cyxwiz::Device;
    using cyxwiz::DeviceType;
    struct RestoreDevice {
        std::optional<cyxwiz::ProcessDeviceSelection> before = Device::GetProcessDevice();
        ~RestoreDevice() {
            cyxwiz::servernode::core::SetLentPaths({});
            if (before) Device::RecordProcessDevice(before->type, before->device_id);
        }
    } restore;
    const auto registered = [] {
        return cyxwiz::servernode::HardwareDetector::DetectHardwareInfo("node-capability-test");
    };
    Device::RecordProcessDevice(DeviceType::CPU, 0);
    CHECK(registered().compute_score() == 0.0);
    // The owner lends the GPU only: jobs go there, and the CPU is not offered
    cyxwiz::servernode::core::SetLentPaths({{DeviceType::OPENCL, 0, true}});
    CHECK(registered().compute_score() == 6585.0);
    CHECK(registered().routes_size() == 1);
    cyxwiz::servernode::core::SetLentPaths({});

    Device::RecordProcessDevice(DeviceType::OPENCL, 0);
    const auto info = registered();
    // What the central server receives: serialize and parse back.
    std::string wire;
    REQUIRE(info.SerializeToString(&wire));
    cyxwiz::protocol::NodeInfo received;
    REQUIRE(received.ParseFromString(wire));

    CHECK(received.compute_score() == 6585.0);
    REQUIRE(received.routes_size() == 2);
    CHECK(received.routes(0).backend() == "arrayfire_opencl");
    CHECK(received.routes(0).device_name() == "Test GPU");
    CHECK(received.routes(0).driver_version() == "32.0");
    CHECK(received.routes(0).certified());
    CHECK(received.routes(0).operations_passed() == 23);
    REQUIRE(received.routes(0).has_benchmark());
    CHECK(received.routes(0).benchmark().ok());
    CHECK(received.routes(0).benchmark().current());
    CHECK(received.routes(0).benchmark().tokens_per_second() == 6585.0);
    CHECK_FALSE(received.routes(1).has_benchmark());
    CHECK(received.environment().fingerprint().size() == 64);
    CHECK(received.environment().route_matrix_id() == "node-capability-test");
    CHECK(received.environment().cyxwiz_build() == cyxwiz::GetVersionString());

    cyxwiz::ClearRouteQualificationSnapshot();
    fs::remove_all(root, ec);
}

namespace {

// Two of Verify's provider checks on a GPU route, in the evidence file's own
// form (an entry of a route's compute_paths)
std::vector<cyxwiz::ComputePathEvidence> FixtureProviderChecks() {
    const char* lines[] = {
        R"({"family":"recurrent","provider_id":"cyxwiz.nvidia-cublas-cell","status":"shipped","result":"verified",)"
        R"("reason":null,"stage":null,"detail":null,"largest_difference":2e-7,"check_ms":140.5,)"
        R"("module_file":"cyxwiz_provider_nvidia.dll","module_version":"0.8.0","module_abi":4,)"
        R"("module_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"})",
        R"({"family":"attention_normalization","provider_id":"cyxwiz.nvidia-cublas-cell",)"
        R"("status":"experimental","result":"failed",)"
        R"("reason":"provider_failed_verification","stage":"parity","detail":"largest difference 0.31",)"
        R"("largest_difference":0.31,"check_ms":88.0,"module_file":"cyxwiz_provider_nvidia.dll",)"
        R"("module_version":"0.8.0","module_abi":4,)"
        R"("module_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"})",
    };
    std::vector<cyxwiz::ComputePathEvidence> checks;
    for (const char* line : lines) {
        cyxwiz::ComputePathEvidence evidence;
        std::string error;
        REQUIRE(cyxwiz::ParseComputePathEvidenceJson(line, evidence, error));
        checks.push_back(evidence);
    }
    return checks;
}

}  // namespace

TEST_CASE("Registration advertises Verify's provider checks per route", "[capability]") {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "cyxwiz_node_provider_checks_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    cyxwiz::ScopedComputeRuntimeRootOverrideForTesting runtime_root(root);

    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = "node-provider-checks-test";
    cyxwiz::RouteQualificationRecord gpu;
    gpu.type = cyxwiz::DeviceType::CUDA;
    gpu.physical_fingerprint = "uuid:test-gpu";
    gpu.operation_count = gpu.pass_count = 23;
    gpu.certified = true;
    gpu.compute_paths = FixtureProviderChecks();
    cyxwiz::RouteQualificationRecord cpu = gpu;
    cpu.type = cyxwiz::DeviceType::CPU;
    cpu.physical_fingerprint.clear();
    cpu.compute_paths.clear();
    snapshot.routes = {gpu, cpu};
    cyxwiz::InstallRouteQualificationSnapshot(snapshot);

    const auto info = cyxwiz::servernode::HardwareDetector::DetectHardwareInfo("node-provider-checks-test");
    std::string wire;
    REQUIRE(info.SerializeToString(&wire));
    cyxwiz::protocol::NodeInfo received;
    REQUIRE(received.ParseFromString(wire));

    REQUIRE(received.routes_size() == 2);
    const auto& route = received.routes(0);
    CHECK(route.backend() == "arrayfire_cuda");
    REQUIRE(route.compute_paths_size() == 2);
    CHECK(route.compute_paths(0).family() == "recurrent");
    CHECK(route.compute_paths(0).provider_id() == "cyxwiz.nvidia-cublas-cell");
    CHECK(route.compute_paths(0).status() == "shipped");
    CHECK(route.compute_paths(0).result() == "verified");
    CHECK(route.compute_paths(0).reason().empty());
    CHECK(route.compute_paths(0).module_version() == "0.8.0");
    CHECK(route.compute_paths(0).module_sha256() == std::string(64, 'a'));
    CHECK(route.compute_paths(1).family() == "attention_normalization");
    CHECK(route.compute_paths(1).status() == "experimental");
    CHECK(route.compute_paths(1).result() == "failed");
    CHECK(route.compute_paths(1).reason() == "provider_failed_verification");
    CHECK(received.routes(1).compute_paths_size() == 0);

    // The environment fingerprint the node reports names the checks too
    auto without = snapshot;
    without.routes[0].compute_paths.clear();
    CHECK(received.environment().fingerprint() ==
          cyxwiz::BuildMachineCapability(snapshot, {}, cyxwiz::GetVersionString()).environment.fingerprint);
    CHECK(received.environment().fingerprint() !=
          cyxwiz::BuildMachineCapability(without, {}, cyxwiz::GetVersionString()).environment.fingerprint);

    cyxwiz::ClearRouteQualificationSnapshot();
    fs::remove_all(root, ec);
}

TEST_CASE("Doctor shows each provider check of a GPU route", "[doctor]") {
    using cyxwiz::servernode::DoctorStatus;
    cyxwiz::RouteQualificationSnapshot snapshot;
    cyxwiz::RouteQualificationRecord gpu;
    gpu.type = cyxwiz::DeviceType::CUDA;
    gpu.physical_fingerprint = "uuid:gpu";
    gpu.certified = true;
    cyxwiz::RouteQualificationRecord cpu;
    cpu.type = cyxwiz::DeviceType::CPU;
    cpu.certified = true;
    snapshot.routes = {gpu, cpu};

    cyxwiz::servernode::DoctorFacts facts;
    facts.build = "1.0.0";
    facts.route_evidence_loaded = true;
    facts.capability = cyxwiz::BuildMachineCapability(snapshot, {}, "1.0.0");
    facts.data_dir = "data";
    facts.data_dir_writable = true;
    facts.data_dir_room = 100ull << 30;
    const auto provider_lines = [](const std::vector<cyxwiz::servernode::DoctorCheck>& checks) {
        std::vector<cyxwiz::servernode::DoctorCheck> lines;
        for (const auto& check : checks) {
            if (check.name == "Provider check") lines.push_back(check);
        }
        return lines;
    };

    SECTION("no provider evidence: no provider line") {
        CHECK(provider_lines(cyxwiz::servernode::EvaluateNodeReadiness(facts)).empty());
    }

    SECTION("one line per check: family, provider, result, and why when not verified") {
        snapshot.routes[0].compute_paths = FixtureProviderChecks();
        auto absent = snapshot.routes[0].compute_paths[0];
        absent.family = "convolution_pooling";
        absent.result = cyxwiz::ComputePathEvidenceResult::Absent;
        absent.reason = "provider_not_installed";
        absent.detail = "the NVIDIA provider is not installed";
        snapshot.routes[0].compute_paths.push_back(absent);
        facts.capability = cyxwiz::BuildMachineCapability(snapshot, {}, "1.0.0");
        const auto checks = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        const auto lines = provider_lines(checks);
        std::string shown;
        for (const auto& line : lines) shown += line.detail + "\n";
        INFO(shown);
        REQUIRE(lines.size() == 3);

        CHECK(lines[0].status == DoctorStatus::Ok);
        CHECK(lines[0].detail == "arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified");

        CHECK(lines[1].status == DoctorStatus::Warn);
        CHECK(lines[1].detail.find("arrayfire_cuda:0 attention_normalization: cyxwiz.nvidia-cublas-cell failed") == 0);
        CHECK(lines[1].detail.find("provider_failed_verification") != std::string::npos);
        CHECK(lines[1].detail.find("parity") != std::string::npos);
        CHECK(lines[1].detail.find("largest difference 0.31") != std::string::npos);

        CHECK(lines[2].status == DoctorStatus::Warn);
        CHECK(lines[2].detail.find("arrayfire_cuda:0 convolution_pooling: cyxwiz.nvidia-cublas-cell absent") == 0);
        CHECK(lines[2].detail.find("provider_not_installed") != std::string::npos);

        // A provider check never blocks jobs: ArrayFire runs what a provider
        // left out would have
        CHECK(cyxwiz::servernode::NodeIsReady(checks));
    }

    SECTION("a check made with another module than the node loads never reads as verified") {
        snapshot.routes[0].compute_paths = FixtureProviderChecks();
        facts.capability = cyxwiz::BuildMachineCapability(snapshot, {}, "1.0.0");
        const auto& route = snapshot.routes[0];
        cyxwiz::ComputePathEvidenceApplied other;
        other.type = route.type;
        other.device_id = route.device_id;
        other.family = "recurrent";
        other.provider_id = "cyxwiz.nvidia-cublas-cell";
        other.result = cyxwiz::ComputePathEvidenceResult::Verified;
        other.use = cyxwiz::ComputePathEvidenceUse::OtherModule;
        other.why = "the module's SHA-256 differs from the one checked";
        cyxwiz::ComputePathEvidenceApplied stale = other;
        stale.family = "attention_normalization";
        stale.result = cyxwiz::ComputePathEvidenceResult::Failed;
        stale.use = cyxwiz::ComputePathEvidenceUse::StaleRoute;
        stale.why = "the driver changed";
        facts.provider_checks = {other, stale};
        const auto checks = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        const auto lines = provider_lines(checks);
        REQUIRE(lines.size() == 2);
        CHECK(lines[0].status == DoctorStatus::Warn);
        CHECK(lines[0].detail ==
              "arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified with another provider module than this "
              "node loads (the module's SHA-256 differs from the one checked); not verified for this node's module");
        CHECK(lines[1].status == DoctorStatus::Warn);
        CHECK(lines[1].detail == "arrayfire_cuda:0 attention_normalization: cyxwiz.nvidia-cublas-cell failed, but the "
                                 "route's evidence is not current (the driver changed)");
        CHECK(cyxwiz::servernode::NodeIsReady(checks));

        // The same check, judged for the module loaded: verified reads verified
        facts.provider_checks[0].use = cyxwiz::ComputePathEvidenceUse::Verified;
        facts.provider_checks[0].why.clear();
        const auto judged = provider_lines(cyxwiz::servernode::EvaluateNodeReadiness(facts));
        REQUIRE(judged.size() == 2);
        CHECK(judged[0].status == DoctorStatus::Ok);
        CHECK(judged[0].detail == "arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified");
    }
}

TEST_CASE("Doctor judges whether the node can take training jobs", "[doctor]") {
    using cyxwiz::servernode::DoctorStatus;
    const auto status_of = [](const std::vector<cyxwiz::servernode::DoctorCheck>& checks, const std::string& name) {
        for (const auto& check : checks) {
            if (check.name == name) return check.status;
        }
        FAIL("no check named " << name);
        return DoctorStatus::Fail;
    };

    cyxwiz::RouteQualificationSnapshot snapshot;
    cyxwiz::RouteQualificationRecord gpu;
    gpu.type = cyxwiz::DeviceType::OPENCL;
    gpu.physical_fingerprint = "uuid:gpu";
    gpu.certified = true;
    snapshot.routes = {gpu};
    cyxwiz::TrainingBenchmarkResult measured;
    measured.ok = true;
    measured.backend = "arrayfire_opencl";
    measured.physical_fingerprint = "uuid:gpu";
    measured.build = "1.0.0";
    measured.tokens_per_second = 6000.0;

    cyxwiz::servernode::DoctorFacts ready;
    ready.build = "1.0.0";
    ready.route_evidence_loaded = true;
    ready.capability = cyxwiz::BuildMachineCapability(snapshot, {measured}, "1.0.0");
    ready.preference_file_loaded = true;
    ready.preferred_route = std::make_pair(std::string("arrayfire_opencl"), 0);
    ready.data_dir = "D:/data";
    ready.data_dir_writable = true;
    ready.data_dir_room = 100ull << 30;
    ready.central_server = "localhost:50051";
    ready.central_server_reachable = true;

    auto checks = cyxwiz::servernode::EvaluateNodeReadiness(ready);
    CHECK(cyxwiz::servernode::NodeIsReady(checks));
    for (const auto& check : checks) {
        INFO(check.name << ": " << check.detail);
        CHECK(check.status == DoctorStatus::Ok);
    }

    SECTION("no route evidence refuses jobs") {
        auto facts = ready;
        facts.route_evidence_loaded = false;
        facts.capability = cyxwiz::BuildMachineCapability({}, {}, "1.0.0");
        const auto result = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        CHECK(status_of(result, "Verified routes") == DoctorStatus::Fail);
        CHECK_FALSE(cyxwiz::servernode::NodeIsReady(result));
    }
    SECTION("a route verified with another driver fails, and so does preferring it") {
        auto facts = ready;
        facts.outdated_routes["arrayfire_opencl:0"] = "the driver changed";
        const auto result = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        CHECK(status_of(result, "Verified routes") == DoctorStatus::Fail);
        CHECK(status_of(result, "Compute preference") == DoctorStatus::Fail);
        CHECK_FALSE(cyxwiz::servernode::NodeIsReady(result));
    }
    SECTION("an outdated route beside a current one is a warning") {
        auto facts = ready;
        auto both = snapshot;
        both.routes.emplace_back();
        both.routes.back().type = cyxwiz::DeviceType::CPU;
        both.routes.back().certified = true;
        facts.capability = cyxwiz::BuildMachineCapability(both, {measured}, "1.0.0");
        facts.outdated_routes["arrayfire_cpu:0"] = "the runtime changed";
        const auto result = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        CHECK(status_of(result, "Verified routes") == DoctorStatus::Warn);
        CHECK(cyxwiz::servernode::NodeIsReady(result));
    }
    SECTION("a benchmark from another build is a warning, not a failure") {
        auto facts = ready;
        facts.capability = cyxwiz::BuildMachineCapability(snapshot, {measured}, "1.0.1");
        const auto result = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        CHECK(status_of(result, "Training benchmark") == DoctorStatus::Warn);
        CHECK(cyxwiz::servernode::NodeIsReady(result));
    }
    SECTION("a preferred route that is not verified fails") {
        auto facts = ready;
        facts.preferred_route = std::make_pair(std::string("arrayfire_cuda"), 0);
        CHECK(status_of(cyxwiz::servernode::EvaluateNodeReadiness(facts), "Compute preference") == DoctorStatus::Fail);
    }
    SECTION("an unwritable data folder fails, and so does a full one; little room warns") {
        auto facts = ready;
        facts.data_dir_writable = false;
        CHECK(status_of(cyxwiz::servernode::EvaluateNodeReadiness(facts), "Job data folder") == DoctorStatus::Fail);
        facts.data_dir_writable = true;
        for (const auto& [room, status] : {std::pair{std::optional<std::uint64_t>(1ull << 30), DoctorStatus::Warn},
                                           {std::optional<std::uint64_t>(0), DoctorStatus::Fail},
                                           {std::optional<std::uint64_t>(), DoctorStatus::Warn}}) {
            facts.data_dir_room = room;
            CHECK(status_of(cyxwiz::servernode::EvaluateNodeReadiness(facts), "Job data folder") == status);
        }
    }
    SECTION("an unreachable central server warns: it can come back by itself") {
        auto facts = ready;
        facts.central_server_reachable = false;
        const auto result = cyxwiz::servernode::EvaluateNodeReadiness(facts);
        CHECK(status_of(result, "Central server") == DoctorStatus::Warn);
        CHECK(cyxwiz::servernode::NodeIsReady(result));
    }
}

TEST_CASE("Job timing splits a job's wall time", "[timing]") {
    cyxwiz::servernode::NodeJobPhases phases;
    phases.wall_seconds = 10.0;
    phases.transfer_seconds = 1.0;
    phases.save_seconds = 0.5;
    phases.run.prepare_seconds = 1.5;
    phases.run.train_seconds = 5.0;
    phases.run.samples_trained = 400;
    phases.run.tokens_per_sample = 256;
    auto timing = cyxwiz::servernode::MakeJobTiming(phases);
    CHECK(timing.queue_seconds() == 2.0);  // the unaccounted remainder
    CHECK(timing.goodput() == 0.5);
    CHECK(timing.tokens_trained() == 400 * 256);
    CHECK(timing.samples_per_second() == 80.0);
    CHECK(timing.tokens_per_second() == 80.0 * 256);

    // Phases measured on different clocks never make the queue negative.
    phases.wall_seconds = 7.0;
    timing = cyxwiz::servernode::MakeJobTiming(phases);
    CHECK(timing.queue_seconds() == 0.0);
    CHECK(timing.wall_seconds() == 8.0);

    // A tabular job: no tokens; a job that never trained: no rates.
    phases.run.tokens_per_sample = 0;
    CHECK(cyxwiz::servernode::MakeJobTiming(phases).tokens_trained() == 0);
    phases.run = {};
    timing = cyxwiz::servernode::MakeJobTiming(phases);
    CHECK(timing.samples_per_second() == 0.0);
    CHECK(timing.goodput() == 0.0);
}

// Against a running central server (CYXWIZ_TEST_CENTRAL_SERVER=host:port,
// CYXWIZ_TEST_CENTRAL_JWT_SECRET = its [jwt] secret):
// registration stores the measured capability, discovery reports useful
// throughput, and a reported job's time split moves it (TOFIX118 P3 S5).
TEST_CASE("Central server ranks a registered node by measured throughput", "[.][central_live]") {
    namespace fs = std::filesystem;
    const char* address = std::getenv("CYXWIZ_TEST_CENTRAL_SERVER");
    if (address == nullptr || *address == '\0') SKIP("set CYXWIZ_TEST_CENTRAL_SERVER");

    const fs::path root = fs::temp_directory_path() / "cyxwiz_central_live_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    cyxwiz::ScopedComputeRuntimeRootOverrideForTesting runtime_root(root);
    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = "central-live-test";
    cyxwiz::RouteQualificationRecord gpu;
    gpu.type = cyxwiz::DeviceType::OPENCL;
    gpu.physical_fingerprint = "uuid:live-gpu";
    gpu.display_name = "Live Test GPU";
    gpu.operation_count = gpu.pass_count = 23;
    gpu.certified = true;
    snapshot.routes = {gpu};
    cyxwiz::InstallRouteQualificationSnapshot(snapshot);
    cyxwiz::TrainingBenchmarkResult measured;
    measured.ok = true;
    measured.backend = "arrayfire_opencl";
    measured.physical_fingerprint = "uuid:live-gpu";
    measured.build = cyxwiz::GetVersionString();
    measured.tokens_per_second = 6000.0;
    std::string error;
    REQUIRE(cyxwiz::SaveTrainingBenchmarkResults(cyxwiz::GetTrainingBenchmarkCachePath(), {measured}, error));

    using jwt_traits = jwt::traits::nlohmann_json;
    const char* secret = std::getenv("CYXWIZ_TEST_CENTRAL_JWT_SECRET");
    REQUIRE(secret != nullptr);
    const auto now = std::chrono::system_clock::now();
    const std::string token = jwt::create<jwt_traits>()
                                  .set_subject("central-live-test-user")
                                  .set_issued_at(now)
                                  .set_expires_at(now + std::chrono::hours(1))
                                  .sign(jwt::algorithm::hs256{secret});
    const auto authorize = [&](grpc::ClientContext& context) {
        context.AddMetadata("authorization", "Bearer " + token);
    };

    cyxwiz::servernode::NodeClient client(address, "central-live-test-node");
    client.SetAuthToken(token);
    REQUIRE(client.TakePart({}));
    const std::string node_id = client.GetNodeId();
    REQUIRE_FALSE(node_id.empty());

    auto channel = grpc::CreateChannel(address, grpc::InsecureChannelCredentials());
    auto discovery = cyxwiz::protocol::NodeDiscoveryService::NewStub(channel);
    const auto read_node = [&] {
        cyxwiz::protocol::GetNodeInfoRequest request;
        request.set_node_id(node_id);
        cyxwiz::protocol::GetNodeInfoResponse response;
        grpc::ClientContext context;
        authorize(context);
        const auto status = discovery->GetNodeInfo(&context, request, &response);
        INFO(status.error_message());
        REQUIRE(status.ok());
        return response.info();
    };

    // No job history yet: the benchmark times the goodput prior (0.5).
    auto info = read_node();
    CHECK(info.compute_score() == Catch::Approx(3000.0));
    REQUIRE(info.routes_size() == 1);
    CHECK(info.routes(0).device_name() == "Live Test GPU");
    CHECK(info.routes(0).benchmark().tokens_per_second() == Catch::Approx(6000.0));
    CHECK(info.environment().fingerprint().size() == 64);

    // Reserve the node (the P2P flow), then report a job whose training ran
    // at 5000 tokens/s for 80% of its wall time, as the node does at the end
    // of a job.
    auto reservations = cyxwiz::protocol::JobReservationService::NewStub(channel);
    cyxwiz::protocol::ReserveNodeRequest reserve;
    reserve.set_node_id(node_id);
    // The reserving user is the signed-in account (the token's subject).
    reserve.set_duration_minutes(10);
    cyxwiz::protocol::ReserveNodeResponse reserved;
    {
        grpc::ClientContext context;
        authorize(context);
        const auto status = reservations->ReserveNode(&context, reserve, &reserved);
        INFO(status.error_message() << " / " << reserved.error().message());
        REQUIRE(status.ok());
    }
    REQUIRE_FALSE(reserved.reservation_id().empty());
    cyxwiz::protocol::JobTiming timing;
    timing.set_train_seconds(8.0);
    timing.set_wall_seconds(10.0);
    timing.set_goodput(0.8);
    timing.set_tokens_trained(40000);
    timing.set_tokens_per_second(5000.0);
    cyxwiz::protocol::EnvironmentFingerprint environment;
    environment.set_cyxwiz_build(cyxwiz::GetVersionString());
    environment.set_fingerprint(std::string(64, 'e'));
    cyxwiz::protocol::ReportJobCompleteFromNodeRequest report;
    report.set_reservation_id(reserved.reservation_id());
    report.set_job_id(reserved.job_id());
    report.set_success(true);
    report.set_end(cyxwiz::protocol::JOB_END_FINISHED);
    (*report.mutable_final_metrics())["loss"] = 2.9;
    report.set_training_time_seconds(10);
    report.set_epochs_completed(1);
    *report.mutable_timing() = timing;
    *report.mutable_environment() = environment;
    client.StartHeartbeat(1);
    client.ReportJobEnd(report, static_cast<int64_t>(std::time(nullptr)) + 600);

    // Job history replaces the benchmark: 5000 x 0.8.
    for (int i = 0; i < 100; ++i) {
        info = read_node();
        if (info.compute_score() == Catch::Approx(4000.0)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    CHECK(info.compute_score() == Catch::Approx(4000.0));

    client.Disconnect();
    cyxwiz::ClearRouteQualificationSnapshot();
    fs::remove_all(root, ec);
}

// TOFIX136 E2: one sign-in across the ecosystem. Needs the local stack
// (deploy/local in the website repo) and a website account:
//   CYXWIZ_TEST_API=http://127.0.0.1:3002/api  CYXWIZ_TEST_EMAIL  CYXWIZ_TEST_PASSWORD
//   CYXWIZ_TEST_CENTRAL_SERVER=localhost:50051  CYXWIZ_TEST_CENTRAL_JWT_SECRET (mints
//   the "other account" and the expired token)
TEST_CASE("A website account signs in, registers a node and owns its reservation", "[.][e2e_signin]") {
    const char* api = std::getenv("CYXWIZ_TEST_API");
    const char* email = std::getenv("CYXWIZ_TEST_EMAIL");
    const char* password = std::getenv("CYXWIZ_TEST_PASSWORD");
    const char* address = std::getenv("CYXWIZ_TEST_CENTRAL_SERVER");
    const char* secret = std::getenv("CYXWIZ_TEST_CENTRAL_JWT_SECRET");
    if (!api || !email || !password || !address || !secret) {
        SKIP("set CYXWIZ_TEST_API, _EMAIL, _PASSWORD, _CENTRAL_SERVER, _CENTRAL_JWT_SECRET");
    }

    // 1. Sign in through the web API, as the Engine and the node GUI do.
    std::string server = api;
    std::string base_path;
    if (const auto scheme = server.find("://"); scheme != std::string::npos) {
        const auto slash = server.find('/', scheme + 3);
        if (slash != std::string::npos) {
            base_path = server.substr(slash);
            server = server.substr(0, slash);
        }
    }
    httplib::Client http(server);
    const nlohmann::json body = {{"email", email}, {"password", password}};
    auto login = http.Post(base_path + "/auth/login", body.dump(), "application/json");
    REQUIRE(login);
    REQUIRE(login->status == 200);
    const auto signed_in = nlohmann::json::parse(login->body);
    const std::string token = signed_in["token"].get<std::string>();
    const std::string user_id = signed_in["user"]["id"].get<std::string>();
    CHECK_FALSE(signed_in["user"].contains("cyxWallet"));
    auto me = http.Get(base_path + "/users/me", {{"Authorization", "Bearer " + token}});
    REQUIRE(me);
    CHECK(me->status == 200);
    CHECK(nlohmann::json::parse(me->body)["id"] == user_id);
    CHECK(cyxwiz::JwtExpiry(token) > 0);

    // 2. A node registers under that account; without a token it is refused.
    cyxwiz::servernode::NodeClient anonymous(address, "e2e-signin-anonymous-node");
    CHECK_FALSE(anonymous.TakePart({}));
    cyxwiz::servernode::NodeClient node(address, "e2e-signin-node");
    node.SetAuthToken(token);
    REQUIRE(node.TakePart({}));
    const std::string node_id = node.GetNodeId();
    REQUIRE_FALSE(node_id.empty());

    using jwt_traits = jwt::traits::nlohmann_json;
    const auto now = std::chrono::system_clock::now();
    const std::string other = jwt::create<jwt_traits>()
                                  .set_subject("e2e-other-account")
                                  .set_issued_at(now)
                                  .set_expires_at(now + std::chrono::hours(1))
                                  .sign(jwt::algorithm::hs256{secret});
    const std::string expired = jwt::create<jwt_traits>()
                                    .set_subject(user_id)
                                    .set_issued_at(now - std::chrono::hours(2))
                                    .set_expires_at(now - std::chrono::hours(1))
                                    .sign(jwt::algorithm::hs256{secret});
    auto channel = grpc::CreateChannel(address, grpc::InsecureChannelCredentials());
    auto reservations = cyxwiz::protocol::JobReservationService::NewStub(channel);
    const auto as = [](grpc::ClientContext& context, const std::string& bearer) {
        context.AddMetadata("authorization", "Bearer " + bearer);
    };

    // 3. An expired token is refused; the signed-in account reserves.
    cyxwiz::protocol::ReserveNodeRequest reserve;
    reserve.set_node_id(node_id);
    reserve.set_duration_minutes(10);
    {
        cyxwiz::protocol::ReserveNodeResponse refused;
        grpc::ClientContext context;
        as(context, expired);
        CHECK(reservations->ReserveNode(&context, reserve, &refused).error_code() ==
              grpc::StatusCode::UNAUTHENTICATED);
    }
    cyxwiz::protocol::ReserveNodeResponse reserved;
    {
        grpc::ClientContext context;
        as(context, token);
        const auto status = reservations->ReserveNode(&context, reserve, &reserved);
        INFO(status.error_message() << " / " << reserved.error().message());
        REQUIRE(status.ok());
    }
    const std::string reservation_id = reserved.reservation_id();
    REQUIRE_FALSE(reservation_id.empty());

    // 4. It is the account's own: listed for it, not for another account.
    const auto active_for = [&](const std::string& bearer) {
        cyxwiz::protocol::GetActiveReservationsRequest request;
        cyxwiz::protocol::GetActiveReservationsResponse response;
        grpc::ClientContext context;
        as(context, bearer);
        REQUIRE(reservations->GetActiveReservations(&context, request, &response).ok());
        for (const auto& r : response.reservations()) {
            if (r.reservation_id() == reservation_id) return true;
        }
        return false;
    };
    CHECK(active_for(token));
    CHECK_FALSE(active_for(other));

    // 5. Another account cannot extend it, reconnect to it or end it.
    {
        cyxwiz::protocol::ExtendReservationRequest request;
        request.set_reservation_id(reservation_id);
        request.set_additional_minutes(5);
        cyxwiz::protocol::ExtendReservationResponse response;
        grpc::ClientContext context;
        as(context, other);
        CHECK(reservations->ExtendReservation(&context, request, &response).error_code() ==
              grpc::StatusCode::PERMISSION_DENIED);
    }
    {
        cyxwiz::protocol::GetReconnectionTokenRequest request;
        request.set_reservation_id(reservation_id);
        cyxwiz::protocol::GetReconnectionTokenResponse response;
        grpc::ClientContext context;
        as(context, other);
        const auto status = reservations->GetReconnectionToken(&context, request, &response);
        CHECK((!status.ok() || response.p2p_auth_token().empty()));
    }
    {
        cyxwiz::protocol::ReleaseReservationRequest request;
        request.set_reservation_id(reservation_id);
        cyxwiz::protocol::ReleaseReservationResponse response;
        grpc::ClientContext context;
        as(context, other);
        CHECK(reservations->ReleaseReservation(&context, request, &response).error_code() ==
              grpc::StatusCode::PERMISSION_DENIED);
    }

    // 6. The owner extends it (a fresh P2P token naming the new end) and ends it.
    {
        cyxwiz::protocol::ExtendReservationRequest request;
        request.set_reservation_id(reservation_id);
        request.set_additional_minutes(5);
        cyxwiz::protocol::ExtendReservationResponse response;
        grpc::ClientContext context;
        as(context, token);
        REQUIRE(reservations->ExtendReservation(&context, request, &response).ok());
        CHECK(response.status() == cyxwiz::protocol::STATUS_SUCCESS);
        CHECK_FALSE(response.p2p_auth_token().empty());
    }
    {
        cyxwiz::protocol::ReleaseReservationRequest request;
        request.set_reservation_id(reservation_id);
        cyxwiz::protocol::ReleaseReservationResponse response;
        grpc::ClientContext context;
        as(context, token);
        REQUIRE(reservations->ReleaseReservation(&context, request, &response).ok());
        CHECK(response.status() == cyxwiz::protocol::STATUS_SUCCESS);
    }
    CHECK_FALSE(active_for(token));
    node.Disconnect();
}

TEST_CASE("Admission refuses jobs the node cannot run", "[admission]") {
    using cyxwiz::TrainingFailureKind;
    using cyxwiz::AdmissionFacts;
    using cyxwiz::EvaluateJobAdmission;
    constexpr std::uint64_t GB = 1024ull * 1024 * 1024;

    AdmissionFacts fits{"arrayfire_cuda:0", true, 4 * GB, 2 * GB};
    CHECK(EvaluateJobAdmission(fits).accepted);

    AdmissionFacts unverified = fits;
    unverified.route_verified = false;
    auto decision = EvaluateJobAdmission(unverified);
    CHECK_FALSE(decision.accepted);
    CHECK(decision.failure == TrainingFailureKind::DeviceError);

    // 3.5 GB of training + the runtime reserve exceeds 95% of a 4 GB device.
    AdmissionFacts too_big{"arrayfire_cuda:0", true, 4 * GB, 3 * GB + GB / 2};
    decision = EvaluateJobAdmission(too_big);
    CHECK_FALSE(decision.accepted);
    CHECK(decision.failure == TrainingFailureKind::OutOfMemory);
    INFO(decision.reason);
    CHECK(decision.reason.find("4.0 GB") != std::string::npos);
    // Berean T0 (564 MB measured) fits the 4 GB GTX 1050 Ti.
    CHECK(EvaluateJobAdmission({"arrayfire_cuda:0", true, 4 * GB, 564ull * 1024 * 1024}).accepted);

    // Unknown device memory or no measurement: accepted (a real out-of-memory
    // still reports as such once training starts).
    AdmissionFacts unknown_device{"arrayfire_cuda:0", true, 0, 64 * GB};
    CHECK(EvaluateJobAdmission(unknown_device).accepted);
    AdmissionFacts unmeasured{"arrayfire_cuda:0", true, 4 * GB, 0};
    CHECK(EvaluateJobAdmission(unmeasured).accepted);
}

// Main function to run tests
int main(int argc, char* argv[]) {
    // Not in the folder of a node that runs on this computer
    const auto folder = std::filesystem::temp_directory_path() / ("cyxwiz_test_jobs_" + std::to_string(std::random_device{}()));
    int result = 0;
    {
        const DataDir data_dir(folder);
        // Nor among the runs of the Engine
        const cyxwiz::ScopedDebugRunRootOverrideForTesting runs(folder / "runs");
        result = Catch::Session().run(argc, argv);
    }
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);
    return result;
}
