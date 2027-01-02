// The daemon's own answers to the window, the terminal and the commands: how it is
// doing, its jobs, a stop, a restart, its settings.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "cli/node_commands.h"
#include "core/backend_manager.h"
#include "core/closed_in.h"
#include "core/config_manager.h"
#include "core/lent_devices.h"
#include "core/metrics_collector.h"
#include "core/node_jobs.h"
#include "core/node_log.h"
#include "core/node_memory.h"
#include "core/processor.h"
#include "core/route_qualification_snapshot.h"
#include "ipc/daemon_client.h"
#include "ipc/daemon_service.h"
#include "ipc/job_messages.h"
#include "core/lent_memory.h"
#include "deployment_manager.h"
#include "device_check.h"
#include "job_limits.h"
#include "machine_account.h"
#include "node_client.h"
#include "node_group_state.h"
#include "node_job_route.h"

#include <daemon.grpc.pb.h>
#include <grpcpp/grpcpp.h>
#include <httplib.h>
#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>
#include <node.grpc.pb.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

using namespace cyxwiz::servernode;
namespace wire = cyxwiz::daemon;
using core::JobPhase;
using Calls = wire::DaemonService::Stub;

namespace {

struct TempDir {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("cyxwiz-daemon-service-" + std::to_string(std::random_device{}()));
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

core::NodeJob Job(const std::string& id) {
    core::NodeJob job;
    job.id = id;
    job.name = "graph of " + id;
    return job;
}

void Trains(const std::string& id, int epochs) {
    auto& jobs = core::JobsOfThisNode();
    jobs.Add(Job(id));
    jobs.RunStarted(id, "", epochs + 1);
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        core::JobEpoch done;
        done.epoch = epoch;
        done.loss = 1.0 / epoch;
        jobs.EpochDone(id, done);
    }
}

// A daemon without a central server, models or settings, and who asks it.
struct Daemon {
    core::NodeMemoryFile& memory;
    NodeClient server;  // the central server, as the daemon knows it
    std::int64_t reserved_until = 0;
    std::vector<std::string> stopped;
    int ended = 0, again = 0;
    ipc::DaemonServiceImpl service;
    std::string address;
    std::unique_ptr<Calls> calls;

    explicit Daemon(const std::string& central = "127.0.0.1:1", core::NodeMemoryFile& remembers = Nothing(),
                    core::ConfigManager* settings = nullptr, std::vector<std::string> arguments = {},
                    DeploymentManager* models = nullptr, core::MetricsCollector* metrics = nullptr)
        : memory(remembers), server(central, "node"), service("node", [this](const std::string& id) {
              const auto job = core::JobsOfThisNode().Find(id);
              if (!job || core::HasEnded(job->phase)) return false;
              stopped.push_back(id);
              core::JobsOfThisNode().RunEnded(id, JobPhase::Stopped, "CANCELLED", "It was stopped on this node.");
              return true;
          }, [this](bool) { return reserved_until; }, models, &server, remembers, metrics, settings) {
        memory.Load(central, "");
        server.RememberIn(memory);
        service.SetStarted({{}, {}, std::move(arguments), {}});
        service.SetEndDaemon([this](bool start_again) { ++(start_again ? again : ended); });
        for (int port = 47150; port < 47200; ++port) {
            address = "127.0.0.1:" + std::to_string(port);
            if (service.Start(address)) break;
        }
        calls = wire::DaemonService::NewStub(grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
    }

    template <typename Request, typename Response>
    Response Ask(grpc::Status (Calls::*question)(grpc::ClientContext*, const Request&, Response*),
                 const std::type_identity_t<Request>& request = {}) {
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(60));
        Response response;
        const auto status = ((*calls).*question)(&context, request, &response);
        INFO(status.error_message());
        REQUIRE(status.ok());
        return response;
    }
    // Beside the test, which goes on: its checks stay in one thread
    template <typename Request, typename Response>
    std::future<Response> AskBeside(grpc::Status (Calls::*question)(grpc::ClientContext*, const Request&, Response*),
                                    const std::type_identity_t<Request>& request = {}) {
        return std::async(std::launch::async, [this, question, request] {
            grpc::ClientContext context;
            Response response;
            ((*calls).*question)(&context, request, &response);
            return response;
        });
    }
    wire::GetStatusResponse Status() { return Ask(&Calls::GetStatus); }
    bool Connected() { return Status().central_server_status() == wire::CONNECTION_STATUS_CONNECTED; }
    // Its owner lends it, whatever the server says of that
    bool TakesPart() {
        const auto link = Status().central_server_status();
        return link == wire::CONNECTION_STATUS_CONNECTED || link == wire::CONNECTION_STATUS_CONNECTING ||
               link == wire::CONNECTION_STATUS_REFUSED;
    }
    static wire::SetAllocationsRequest Choice(const std::vector<wire::DeviceAllocation>& devices, const std::string& sign_in = "") {
        wire::SetAllocationsRequest request;
        for (const auto& device : devices) *request.add_allocations() = device;
        request.set_jwt_token(sign_in);
        return request;
    }
    wire::SetAllocationsResponse Lend(const std::vector<wire::DeviceAllocation>& devices, const std::string& sign_in = "") {
        return Ask(&Calls::SetAllocations, Choice(devices, sign_in));
    }
    wire::SignInResponse SignIn(const std::string& sign_in) {
        wire::SignInRequest request;
        request.set_jwt_token(sign_in);
        return Ask(&Calls::SignIn, request);
    }
    // Why not; empty: it did
    std::string SetOffline(bool offline) {
        wire::SetOfflineRequest request;
        request.set_offline(offline);
        return Ask(&Calls::SetOffline, request).error_message();
    }
    std::string CheckDevices(bool stop = false) {
        wire::CheckDevicesRequest request;
        request.set_stop(stop);
        return Ask(&Calls::CheckDevices, request).error_message();
    }
    std::string AskServer() { return Ask(&Calls::AskServer).error_message(); }
    static core::NodeMemoryFile& Nothing() {
        static core::NodeMemoryFile none;
        none.Load("nowhere", "");
        return none;
    }
    ~Daemon() {
        service.Stop();
        core::JobsOfThisNode().NodeStops();  // the list is the process's: the next case starts without a running job
        JobLimits().offline_since = 0;        // and so are these
        JobLimits().own_work_since = 0;
        JobLimits().offered_while_in_use = false;
    }
};

std::string Token(const std::string& owner = "ada") {
    static int serial = 0;
    const auto now = std::chrono::system_clock::now();
    return jwt::create<jwt::traits::nlohmann_json>()
        .set_subject(owner)
        .set_id(std::to_string(++serial))
        .set_issued_at(now)
        .set_expires_at(now + std::chrono::hours(24))
        .sign(jwt::algorithm::hs256{"a test secret"});
}

// A central server that takes every node
struct Central final : cyxwiz::protocol::NodeService::Service {
    int port = 0;
    std::unique_ptr<grpc::Server> server;
    explicit Central(int at = 0) {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:" + std::to_string(at), grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
    }
    std::atomic<int> registered{0};
    std::atomic<bool> offered{false};  // what the node said last: others can have it
    std::atomic<int> not_offered{0};   // and why not
    std::atomic<std::int64_t> reserved_until{0};  // somebody has the node
    std::atomic<std::int64_t> card_mb{0};  // what the node lends of its last device
    std::string refuses;  // set before anybody asks
    std::atomic<int> asked{0};       // to register a node
    std::atomic<bool> hangs{false};  // and it does not answer yet
    grpc::Status RegisterNode(grpc::ServerContext*, const cyxwiz::protocol::RegisterNodeRequest* request,
                              cyxwiz::protocol::RegisterNodeResponse* response) override {
        ++asked;
        while (hangs) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!refuses.empty()) return {grpc::StatusCode::PERMISSION_DENIED, refuses};
        ++registered;
        not_offered = request->info().not_offered();
        offered = request->info().is_online();
        for (const auto& device : request->info().devices()) card_mb = device.vram_available() >> 20;
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_node_id("node");
        response->add_ticket_keys("the key");
        return grpc::Status::OK;
    }
    grpc::Status Heartbeat(grpc::ServerContext*, const cyxwiz::protocol::HeartbeatRequest* request,
                           cyxwiz::protocol::HeartbeatResponse* response) override {
        not_offered = request->current_status().not_offered();
        offered = request->current_status().is_online();
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_keep_alive(true);
        response->set_reserved_until(reserved_until);
        response->add_ticket_keys("the key");
        return grpc::Status::OK;
    }
    std::string Address() const { return "127.0.0.1:" + std::to_string(port); }
};

// What this process logs, while this lives
struct Log {
    Log() : before(spdlog::default_logger()) {
        auto both = std::make_shared<spdlog::logger>("both", before->sinks().begin(), before->sinks().end());
        both->sinks().push_back(std::make_shared<spdlog::sinks::ostream_sink_mt>(text));
        both->set_level(spdlog::level::trace);
        spdlog::set_default_logger(both);
    }
    ~Log() { spdlog::set_default_logger(before); }
    std::ostringstream text;
    std::shared_ptr<spdlog::logger> before;
};

// A machine whose processor passed its check, and its card if `card` says so
struct Checked {
    explicit Checked(bool card, const std::string& name = "Card") {
        // The daemon tells what the machine has; here nothing measures it
        core::SetNodeDeviceMemory({{cyxwiz::DeviceType::OPENCL, 0, std::uint64_t{8000} << 20, name, true}});
        cyxwiz::RouteQualificationSnapshot snapshot;
        snapshot.matrix_id = "daemon-service-test";
        cyxwiz::RouteQualificationRecord processor;
        processor.type = cyxwiz::DeviceType::CPU;
        processor.display_name = "Processor";
        processor.certified = true;
        snapshot.routes = {processor};
        auto gpu = processor;
        gpu.type = cyxwiz::DeviceType::OPENCL;
        gpu.display_name = name;
        gpu.physical_fingerprint = "uuid:test-card";
        gpu.certified = card;
        snapshot.routes.push_back(gpu);
        cyxwiz::InstallRouteQualificationSnapshot(snapshot);
    }
    ~Checked() {
        cyxwiz::ClearRouteQualificationSnapshot();
        core::SetLentPaths({});
        core::SetNodeDeviceMemory({});
    }
};

bool Within(std::chrono::seconds limit, const std::function<bool()>& done) {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (!done()) {
        if (std::chrono::steady_clock::now() > until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

}  // namespace

TEST_CASE("The window reads how the node is doing", "[daemon_service]") {
    Daemon daemon;
    auto status = daemon.Status();
    CHECK(status.node().state() == wire::NODE_STATE_SIGNED_OUT);
    CHECK(status.node().title() == "Signed out");
    CHECK(status.node().next_step() == "Sign in with your CyxWiz account.");
    CHECK_FALSE(daemon.Connected());

    daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
    status = daemon.Status();
    CHECK(status.node().state() == wire::NODE_STATE_TRAINING);
    CHECK(status.node().text().find("reserved until") != std::string::npos);

    CHECK_FALSE(status.has_icon());
    daemon.service.SetHasIcon(true);
    CHECK(daemon.Status().has_icon());
}

TEST_CASE("The node hears of a reservation before its first job", "[daemon_service]") {
    Central central;
    Daemon daemon(central.Address());
    daemon.server.SetAuthToken(Token());
    REQUIRE(daemon.server.TakePart({}));
    const auto now = static_cast<std::int64_t>(std::time(nullptr));
    const auto says = [&](std::int64_t central_until, std::int64_t job_until) {
        central.reserved_until = central_until;
        daemon.reserved_until = job_until;
        REQUIRE(daemon.server.SendHeartbeat());
        auto status = daemon.Status();
        return status.node().state() == wire::NODE_STATE_TRAINING ? status.node().text() : std::string();
    };
    const auto at = [&](std::int64_t until) { return "This machine is reserved until " + core::ClockTime(until, now); };
    CHECK(says(now + 3600, 0).find(at(now + 3600)) == 0);
    // The central server hears of an extension first, or the job's own sign-in does
    CHECK(says(now + 7200, now + 3600).find(at(now + 7200)) == 0);
    CHECK(says(now + 3600, now + 7200).find(at(now + 7200)) == 0);
    CHECK(says(0, 0).empty());
    CHECK_FALSE(says(now + 3600, 0).empty());
    daemon.server.Disconnect();
    CHECK(daemon.server.ReservedUntil() == 0);
}

TEST_CASE("A node takes part also while its server is away", "[daemon_service]") {
    Central central;
    Daemon daemon("127.0.0.1:" + std::to_string(central.port));
    CHECK_FALSE(daemon.TakesPart());

    daemon.server.SetAuthToken(Token());
    REQUIRE(daemon.server.TakePart({}));
    CHECK(daemon.Connected());
    CHECK(daemon.TakesPart());

    central.server->Shutdown(std::chrono::system_clock::now());
    CHECK_FALSE(daemon.server.SendHeartbeat());
    CHECK_FALSE(daemon.Connected());
    CHECK(daemon.TakesPart());  // its owner can still take it out
    daemon.server.Disconnect();
    CHECK_FALSE(daemon.TakesPart());
}

namespace {

// The card and half its memory, not the processor
std::vector<wire::DeviceAllocation> TheCard() {
    wire::DeviceAllocation card, processor;
    card.set_device_type(wire::DEVICE_TYPE_GPU);
    card.set_device_name("Card");
    card.set_is_enabled(true);
    card.set_vram_total_mb(8000);
    card.set_vram_allocated_mb(4000);
    card.set_priority(wire::ALLOCATION_PRIORITY_HIGH);
    processor.set_device_type(wire::DEVICE_TYPE_CPU);
    processor.set_device_name("Processor");
    processor.set_cores_allocated(6);
    return {card, processor};
}

}  // namespace

TEST_CASE("What the owner lends survives a restart, and so does the node's place", "[daemon_service]") {
    Checked machine(true);
    Central central;
    TempDir dir;
    const auto file = dir.path / "node.json";
    const auto token = Token();
    const auto on_disk = [&] {
        std::ifstream in(file, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    {
        core::NodeMemoryFile memory(file);
        Daemon daemon(central.Address(), memory);
        const auto known = daemon.Ask(&Calls::GetDevices).devices();
        CHECK(std::none_of(known.begin(), known.end(), [](const auto& device) { return device.choice().is_enabled(); }));
        CHECK(daemon.Lend(TheCard()).error_message() == "Sign in before you lend this machine.");
        CHECK(memory.Get().devices.empty());
        const auto applied = daemon.Lend(TheCard(), token);
        INFO(applied.error_message());
        REQUIRE(applied.success());
        CHECK(applied.connected_to_central());
        CHECK(applied.node_id() == "node");
        core::SetLentPaths({});
    }
    REQUIRE(central.registered == 1);
    CHECK(on_disk().find(token) != std::string::npos);

    core::NodeMemoryFile memory(file);
    Daemon daemon(central.Address(), memory);
    wire::GetStatusResponse status;
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(60), [&] { return daemon.Connected(); }));
    CHECK(central.registered == 2);
    REQUIRE(core::GetLentPaths());
    CHECK(core::GetLentPaths()->front().type == cyxwiz::DeviceType::OPENCL);
    CHECK(core::GetLentPaths()->front().memory_mb == 4000);

    const auto lent = daemon.Ask(&Calls::GetDevices).devices();
    REQUIRE(lent.size() == 2);
    const auto &card = lent[0].choice(), &processor = lent[1].choice();
    CHECK(card.device_name() == "Card");
    CHECK(card.is_enabled());
    CHECK(card.vram_allocated_mb() == 4000);
    CHECK(card.priority() == wire::ALLOCATION_PRIORITY_HIGH);
    CHECK(processor.device_type() == wire::DEVICE_TYPE_CPU);
    CHECK_FALSE(processor.is_enabled());
    CHECK(processor.cores_allocated() == 6);
    CHECK(processor.device_name() == core::ProcessorName());
    CHECK(processor.cores_total() == core::ProcessorThreads());

    // The sign-in is the node's now: the next choice comes without one
    CHECK(daemon.Lend(TheCard()).success());
    CHECK(daemon.Ask(&Calls::SignOut).problem().empty());
    status = daemon.Status();
    CHECK(status.node().state() == wire::NODE_STATE_SIGNED_OUT);
    CHECK_FALSE(daemon.TakesPart());
    CHECK(memory.Get().sign_in.empty());
    CHECK(memory.Get().devices.size() == 2);  // still chosen for the next sign-in
    REQUIRE(memory.Saved(std::chrono::minutes(2)));
    CHECK(on_disk().find(token) == std::string::npos);
    CHECK(on_disk().find("Card") != std::string::npos);
}

TEST_CASE("Everybody hears the same number of the memory that is lent", "[daemon_service]") {
    Checked machine(true);  // its path has 8000 MB; the driver counts more
    Central central;
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    daemon.server.SetAuthToken(Token());
    const auto lend = [&](int memory_mb) {
        auto choice = TheCard();
        choice[0].set_vram_total_mb(9000);
        choice[0].set_vram_allocated_mb(memory_mb);
        REQUIRE(daemon.Lend(choice).success());
        CHECK(memory.Get().devices.front().memory_lent_mb == static_cast<std::uint64_t>(memory_mb));
        const auto devices = daemon.Ask(&Calls::GetDevices);
        const auto shown = static_cast<std::int64_t>(devices.devices(0).memory_for_jobs_mb());
        CHECK(core::LentDeviceBytes(cyxwiz::DeviceType::OPENCL, 0) >> 20 == static_cast<std::uint64_t>(shown));
        CHECK(Within(std::chrono::seconds(60), [&] { return central.card_mb == shown; }));
        return shown;
    };
    CHECK(lend(4000) == 4000);
    CHECK(lend(8600) == 8000);
}

TEST_CASE("The server hears what models leave free for jobs", "[daemon_service][models]") {
    Checked machine(true);
    Central central;
    core::NodeMemoryFile memory;
    memory.Load("nowhere", "");
    Daemon daemon(central.Address(), memory);
    daemon.server.SetAuthToken(Token());
    REQUIRE(daemon.Lend(TheCard()).success());
    REQUIRE(Within(std::chrono::seconds(60), [&] { return central.card_mb == 4000; }));
    daemon.server.StartHeartbeat(60);
    const int before = central.registered;

    // As the manager does it: the model takes its part, and what follows is asked again
    const core::ModelClaim card{"on-the-card", cyxwiz::DeviceType::OPENCL, 0, 1000 * core::kMegabyte};
    REQUIRE(core::TakeForModel(card, std::time(nullptr)).empty());
    daemon.service.GoOn();
    CHECK(Within(std::chrono::seconds(60), [&] { return central.card_mb == 3000; }));
    CHECK(core::LentDeviceBytes(cyxwiz::DeviceType::OPENCL, 0) == 4000 * core::kMegabyte);  // it lends as much as before
    CHECK(memory.Get().devices.front().memory_lent_mb == 4000);
    CHECK(daemon.Ask(&Calls::GetDevices).devices(0).memory_for_jobs_mb() == 4000);  // what its owner lends

    // The server has nothing to hear of a model beside the jobs' device
    const int then = central.registered;
    CHECK(then > before);
    core::TakeForModelAgain({"on-the-processor", cyxwiz::DeviceType::CPU, 0, 500 * core::kMegabyte});
    daemon.service.GoOn();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    CHECK(central.registered == then);

    core::GiveBackOfModel("on-the-card");
    core::GiveBackOfModel("on-the-processor");
    daemon.service.GoOn();
    CHECK(Within(std::chrono::seconds(60), [&] { return central.card_mb == 4000; }));
}

TEST_CASE("The window reads the models, stops one and has one tried again", "[daemon_service][models]") {
    Checked machine(true);
    TempDir dir;
    std::filesystem::create_directories(dir.path);
    core::NodeMemoryFile memory(dir.path / "node.json");
    memory.Load("nowhere", "");
    DeploymentManager models(memory);
    Daemon daemon("127.0.0.1:1", memory, nullptr, {}, &models);
    std::string port_problem = "A port for the models is not free.";
    daemon.service.SetServeModels([&](bool, bool) { return port_problem; }, "http://localhost:8082/v1/predict", true);

    CHECK_FALSE(daemon.Ask(&Calls::ListModels).serving());
    CHECK(daemon.Ask(&Calls::ListModels).problem().empty());  // nobody asked for it
    CHECK(daemon.service.Serve(true) == port_problem);
    CHECK(daemon.Ask(&Calls::ListModels).problem() == port_problem);
    port_problem.clear();
    CHECK(daemon.service.Serve(true).empty());
    CHECK(daemon.Ask(&Calls::ListModels).problem().empty());
    models.SetServing(true);
    auto list = daemon.Ask(&Calls::ListModels);
    CHECK(list.serving());
    CHECK(list.address() == "http://localhost:8082/v1/predict");
    CHECK(list.only_this_machine());
    CHECK(list.rooms().empty());  // nothing is lent

    std::ofstream(dir.path / "flowers.cyxmodel") << "no model";
    core::ServedModel flowers;
    flowers.name = "Flowers";
    flowers.path = (dir.path / "flowers.cyxmodel").string();
    REQUIRE_FALSE(models.Serve(flowers).id.empty());
    REQUIRE(Within(std::chrono::seconds(60), [&] {
        list = daemon.Ask(&Calls::ListModels);
        return list.models(0).state() == wire::MODEL_STATE_FAILED;
    }));
    CHECK(list.models(0).name() == "Flowers");
    CHECK(list.models(0).format() == "cyxmodel");
    CHECK_FALSE(list.models(0).problem().empty());
    CHECK(daemon.Status().active_deployments() == 0);  // none answers

    // The memory that models and jobs share
    core::SetLentPaths({{cyxwiz::DeviceType::OPENCL, 0, true, 0, 0}});
    core::TakeForModelAgain({"other", cyxwiz::DeviceType::OPENCL, 0, 412 * core::kMegabyte});
    core::SetHoldJobs([](bool, const auto& look) { look({2900 * core::kMegabyte, 1, 0}); });
    list = daemon.Ask(&Calls::ListModels);
    core::SetHoldJobs({});
    core::GiveBackOfModel("other");
    REQUIRE(list.rooms_size() == 1);
    CHECK(list.rooms(0).device() == "Card");
    CHECK(list.rooms(0).lent_bytes() == 8000 * core::kMegabyte);
    CHECK(list.rooms(0).models_bytes() == 412 * core::kMegabyte);
    CHECK(list.rooms(0).jobs_bytes() == 2900 * core::kMegabyte);
    CHECK(list.rooms(0).jobs() == 1);

    wire::TryModelAgainRequest again;
    again.set_model("Flowers");
    CHECK(daemon.Ask(&Calls::TryModelAgain, again).success());
    again.set_model("Trees");
    CHECK_FALSE(daemon.Ask(&Calls::TryModelAgain, again).error_message().empty());

    wire::StopModelRequest stop;
    stop.set_model("Trees");
    CHECK(daemon.Ask(&Calls::StopModel, stop).error_message() == "No model \"Trees\" is served here.");
    stop.set_model("Flowers");
    const auto stopped = daemon.Ask(&Calls::StopModel, stop);
    CHECK(stopped.success());
    CHECK(stopped.name() == "Flowers");
    CHECK(daemon.Ask(&Calls::ListModels).models().empty());

    // A file of another system, whose name is no UTF-8 here: the other models are shown all the same
    models.SetServing(false);
    memory.Change([](core::NodeMemory& now) { now.models = {{"id", "Caf\xE9", "/there/caf\xE9.onnx", "onnx"}}; });
    models.SetServing(true);
    REQUIRE(Within(std::chrono::seconds(60), [&] {
        list = daemon.Ask(&Calls::ListModels);
        return list.models(0).state() == wire::MODEL_STATE_FAILED;
    }));
    CHECK(list.models(0).name() == "Caf?");
    CHECK(list.models(0).path() == "/there/caf?.onnx");
}

TEST_CASE("A node that its owner took offline is offered to nobody, also after a restart", "[daemon_service]") {
    Checked machine(true);
    Central central;
    TempDir dir;
    const auto file = dir.path / "node.json";
    {
        core::NodeMemoryFile memory(file);
        Daemon daemon(central.Address(), memory);
        CHECK(daemon.SetOffline(true) == "This node is not lent to others, so nobody can reserve it as it is.");
        REQUIRE(daemon.Lend(TheCard(), Token()).success());
        daemon.server.StartHeartbeat(60);  // only the choice itself makes it speak before that
        CHECK(Within(std::chrono::seconds(60), [&] { return central.offered.load(); }));
        CHECK(daemon.SetOffline(true) == "");
        CHECK(Within(std::chrono::seconds(60), [&] { return !central.offered; }));
        const auto since = memory.Get().offline_since;
        CHECK(since > 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(daemon.SetOffline(true) == "");
        CHECK(memory.Get().offline_since == since);  // who came after the first word stays out
        auto status = daemon.Status();
        CHECK(status.node().state() == wire::NODE_STATE_OFFLINE);
        CHECK(daemon.TakesPart());
        CHECK(status.uptime_seconds() >= 1);  // the second above
        CHECK(status.uptime_seconds() < 120);
    }
    core::SetLentPaths({});
    CHECK(JobLimits().offline_since == 0);

    core::NodeMemoryFile memory(file);
    Daemon daemon(central.Address(), memory);
    central.registered = 0;
    central.offered = true;
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(60), [&] { return central.registered == 1 && !central.offered; }));
    CHECK(daemon.SetOffline(false) == "");
    CHECK(Within(std::chrono::seconds(60), [&] { return central.offered.load(); }));
    CHECK(memory.Get().offline_since == 0);

    CHECK(daemon.SetOffline(true) == "");
    daemon.Ask(&Calls::DisconnectFromCentral);  // taken out: the next time it is lent it is online
    CHECK(memory.Get().offline_since == 0);
    CHECK(JobLimits().offline_since == 0);
}

TEST_CASE("A node without the program that trains jobs is offered to nobody", "[daemon_service]") {
    Checked machine(true);
    Central central;
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    daemon.server.StartHeartbeat(1);
    REQUIRE(Within(std::chrono::seconds(60), [&] { return central.offered.load(); }));

    TempDir dir;
    std::filesystem::create_directories(dir.path);
    const auto program = dir.path / "cyxwiz-node-job";
    core::SetJobProgram(program);  // as when a virus scanner took it away
    CHECK(Within(std::chrono::seconds(60), [&] { return !central.offered; }));
    const auto status = daemon.Status().node();
    CHECK(status.state() == wire::NODE_STATE_NEEDS_ATTENTION);
    CHECK(status.text().find("cyxwiz-node-job, is missing") != std::string::npos);
    CHECK(status.next_step().find("Install the node again.") == 0);

    std::ofstream(program) << "it is back";
    CHECK(Within(std::chrono::seconds(60), [&] { return central.offered.load(); }));

    core::SetJobProgram(program, "there is no desktop");  // as the node found at its start
    CHECK(Within(std::chrono::seconds(60), [&] { return !central.offered; }));
    const auto closed_in = daemon.Status().node();
    CHECK(closed_in.state() == wire::NODE_STATE_NEEDS_ATTENTION);
    CHECK(closed_in.text().find("jobs cannot be closed in on this computer: there is no desktop") != std::string::npos);
    CHECK(closed_in.next_step().find("jobs.closed_in: false") != std::string::npos);
    core::SetJobProgram({});
}

TEST_CASE("A card that its owner keeps busy is offered to nobody", "[daemon_service][own_work]") {
    Log log;
    Checked machine(true);
    Central central;
    TempDir dir;
    std::filesystem::create_directories(dir.path);
    const auto file = (dir.path / "server_config.yaml").string();
    std::ofstream(file) << "node:\n  name: Laptop\n";
    core::ConfigManager settings;
    REQUIRE(settings.Load(file));
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory, &settings);
    daemon.service.SeeOwnWork();  // nothing is lent
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    daemon.server.StartHeartbeat(60);  // only a change makes it speak before that
    const auto offered = [&](bool so) { return Within(std::chrono::seconds(60), [&] { return central.offered == so; }); };
    REQUIRE(offered(true));

    // As the main loop sees it, every ten seconds
    std::int64_t now = std::time(nullptr);
    const auto uses = [&](float others, int seconds) {
        core::CardUse use;
        use.others = others;
        for (const auto end = now + seconds; now < end; now += 10) daemon.service.SeeOwnWork("luid_1_", use, "Blender", now);
    };
    const auto state = [&] { return daemon.Status().node().state(); };
    uses(0.9f, 170);
    CHECK(state() == wire::NODE_STATE_ONLINE);
    uses(0.9f, 40);
    CHECK(offered(false));
    CHECK(central.not_offered == cyxwiz::protocol::NOT_OFFERED_OWNER_USES_IT);
    const auto node = daemon.Status().node();
    CHECK(node.state() == wire::NODE_STATE_OWN_WORK);
    CHECK(node.text().find("Blender uses the graphics card that you lend.") == 0);
    CHECK(node.since() > 0);
    CHECK(daemon.TakesPart());

    // Who has the machine stays, and hears of it
    central.reserved_until = std::time(nullptr) + 600;
    Trains("beside", 1);
    CHECK(state() == wire::NODE_STATE_TRAINING);
    CHECK(daemon.Status().node().notice().find("Blender uses 90% of the graphics card") == 0);
    core::JobsOfThisNode().RunEnded("beside", JobPhase::Finished, "", "");
    central.reserved_until = 0;

    // The owner's word
    const auto offer_always = [&](bool always) {
        const auto has = daemon.Ask(&Calls::GetConfig);
        wire::SetConfigRequest request;
        request.set_node_name(has.node_name());
        request.set_central_server_address(has.central_server_address());
        request.set_max_concurrent_jobs(has.max_concurrent_jobs());
        request.set_log_level(has.log_level());
        request.set_offered_while_in_use(always);
        const auto answer = daemon.Ask(&Calls::SetConfig, request);
        CHECK(answer.success());
        CHECK(answer.problem().empty() == (always || has.sees_own_use()));
        CHECK(daemon.Ask(&Calls::GetConfig).offered_while_in_use() == always);
        core::NodeConfig saved;
        REQUIRE(core::ConfigManager::LoadConfig(file, saved));
        CHECK(saved.offered_while_in_use == always);
    };
    offer_always(true);
    CHECK(offered(true));
    CHECK(central.not_offered == cyxwiz::protocol::NOT_OFFERED_UNSPECIFIED);
    CHECK(state() == wire::NODE_STATE_ONLINE);
    offer_always(false);
    CHECK(offered(false));
    // Offline is the owner's word: others do not hear what the owner does meanwhile
    CHECK(daemon.SetOffline(true) == "");
    CHECK(Within(std::chrono::seconds(60), [&] { return central.not_offered == cyxwiz::protocol::NOT_OFFERED_UNSPECIFIED; }));
    CHECK(daemon.SetOffline(false) == "");
    CHECK(Within(std::chrono::seconds(60), [&] { return central.not_offered == cyxwiz::protocol::NOT_OFFERED_OWNER_USES_IT; }));

    // The check of the devices runs in programs of its own: no rest and no work of the owner
    JobLimits().checking_devices = true;
    uses(0.0f, 600);
    JobLimits().checking_devices = false;
    CHECK(JobLimits().BusyWithOwnWork());
    daemon.service.SeeOwnWork("luid_1_", std::nullopt, "", now);  // the counters did not answer
    CHECK(JobLimits().BusyWithOwnWork());
    uses(0.02f, 340);
    CHECK(offered(true));
    CHECK(state() == wire::NODE_STATE_ONLINE);

    // Another card is lent, or none
    uses(0.9f, 220);
    CHECK(offered(false));
    daemon.service.SeeOwnWork("luid_2_", std::nullopt, "", now);
    CHECK(offered(true));

    // A log is shown to others: it says that the owner works, and not with what
    daemon.server.StopHeartbeat();
    CHECK(log.text.str().find("The owner's own programs keep the lent card busy") != std::string::npos);
    CHECK(log.text.str().find("Blender") == std::string::npos);
}

#ifdef _WIN32
TEST_CASE("The node looks by itself at the card that it lends", "[daemon_service][own_work]") {
    core::MetricsCollector metrics;
    const auto cards = metrics.Cards();
    if (cards.empty()) SKIP("this machine has no graphics card");
    metrics.StartCollection();
    Checked machine(true, cards.back().name);
    Central central;
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory, nullptr, {}, nullptr, &metrics);
    const auto lent = [&] {
        std::string names;
        const auto status = daemon.Status();
        for (const auto& card : status.metrics().gpus()) {
            CHECK(card.others_known());
            CHECK(card.usage_others() <= card.usage_3d());
            if (card.jobs_train_on_it()) names += card.name();
        }
        return names;
    };
    CHECK(lent().empty());
    auto choice = TheCard();
    choice[0].set_device_name(cards.back().name);
    REQUIRE(daemon.Lend(choice, Token()).success());
    CHECK(Within(std::chrono::seconds(60), [&] { return lent() == cards.back().name; }));
    daemon.Ask(&Calls::DisconnectFromCentral);
    CHECK(Within(std::chrono::seconds(60), [&] { return lent().empty(); }));
    daemon.service.Stop();  // before what measures for it
    metrics.StopCollection();
}
#endif

TEST_CASE("Going offline does not wait for a server that does not answer", "[daemon_service]") {
    Checked machine(true);
    Central central;
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    central.hangs = true;
    auto lends = daemon.AskBeside(&Calls::SetAllocations, Daemon::Choice(TheCard(), Token()));
    REQUIRE(Within(std::chrono::seconds(60), [&] { return central.asked == 1; }));

    const auto start = std::chrono::steady_clock::now();
    CHECK(daemon.SetOffline(true) == "");
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(8));
    central.hangs = false;
    CHECK(lends.get().success());
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(60), [&] { return !central.offered; }));  // it was offered when it registered
    CHECK(memory.Get().takes_part);
    CHECK(memory.Get().offline_since > 0);
    CHECK(daemon.Status().node().state() == wire::NODE_STATE_OFFLINE);
}

TEST_CASE("What the owner does last counts, also while the server is asked", "[daemon_service]") {
    Checked machine(true);
    Central central;
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    central.hangs = true;
    auto lends = daemon.AskBeside(&Calls::SetAllocations, Daemon::Choice(TheCard(), Token()));
    REQUIRE(Within(std::chrono::seconds(60), [&] { return central.asked == 1; }));
    const auto let_it_answer = [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the second question is at the node by now
        central.hangs = false;
    };
    SECTION("another choice of devices") {
        auto less = TheCard();
        less[0].set_vram_allocated_mb(2000);
        auto again = daemon.AskBeside(&Calls::SetAllocations, Daemon::Choice(less));
        let_it_answer();
        CHECK(lends.get().success());
        CHECK(again.get().success());
        CHECK(memory.Get().devices.front().memory_lent_mb == 2000);
        CHECK(core::GetLentPaths()->front().memory_mb == 2000);
        CHECK(central.card_mb == 2000);
        CHECK(daemon.TakesPart());
    }
    SECTION("the machine is taken out, after it went offline") {
        CHECK(daemon.SetOffline(true) == "");
        auto leaves = daemon.AskBeside(&Calls::DisconnectFromCentral);
        let_it_answer();
        lends.get();
        CHECK(leaves.get().success());
        CHECK_FALSE(daemon.TakesPart());
        CHECK_FALSE(memory.Get().takes_part);
        CHECK_FALSE(central.offered);
        CHECK(daemon.SetOffline(true) == "This node is not lent to others, so nobody can reserve it as it is.");
        REQUIRE(daemon.Lend(TheCard()).success());  // lent anew it is online
        CHECK(JobLimits().offline_since == 0);
        CHECK(memory.Get().offline_since == 0);
        CHECK(central.offered);
    }
    SECTION("the owner signs out") {
        auto leaves = daemon.AskBeside(&Calls::SignOut);
        let_it_answer();
        lends.get();
        CHECK(leaves.get().problem().empty());
        CHECK_FALSE(daemon.TakesPart());
        CHECK_FALSE(memory.Get().takes_part);
        CHECK(memory.Get().sign_in.empty());
        CHECK_FALSE(central.offered);
        daemon.server.StartHeartbeat(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));
        CHECK(central.registered == 1);  // and it does not come back by itself
    }
}

TEST_CASE("A machine taken out keeps its choice, unless its last device was switched off", "[daemon_service]") {
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    const auto lent = memory.Get().devices;
    REQUIRE(lent.size() == 2);
    daemon.Ask(&Calls::DisconnectFromCentral);
    CHECK(memory.Get().devices == lent);
    CHECK_FALSE(memory.Get().takes_part);

    wire::DisconnectFromCentralRequest off;
    auto* card = off.add_allocations();
    card->set_device_type(wire::DEVICE_TYPE_GPU);
    card->set_device_name("Card");
    card->set_vram_allocated_mb(4000);
    CHECK(daemon.Ask(&Calls::DisconnectFromCentral, off).success());
    REQUIRE(memory.Get().devices.size() == 1);
    CHECK_FALSE(memory.Get().devices[0].lent);  // so the next one lent does not bring it along
    CHECK(memory.Get().devices[0].memory_lent_mb == 4000);
    daemon.service.GoOn();  // nothing to go on with, and nothing wrong either
    CHECK(core::LentProblem().empty());
}

TEST_CASE("A node that ends says goodbye, so that nobody reserves it", "[daemon_service]") {
    Checked machine(true);
    Central central;
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(60), [&] { return central.offered.load(); }));
    daemon.server.StopHeartbeat();
    CHECK_FALSE(central.offered);
    CHECK(memory.Get().takes_part);  // it goes online again at its next start
}

TEST_CASE("The devices are checked when nobody has the machine", "[daemon_service]") {
    Checked machine(true);
    Central central;
    core::NodeMemoryFile memory;
    TempDir dir;
    int results = 0;
    Daemon daemon(central.Address(), memory);
    CHECK(daemon.CheckDevices() == "This node cannot check its devices.");
#ifdef _WIN32
    DeviceCheck check(std::getenv("ComSpec"), dir.path, [&](bool) { ++results; });
    check.SetSteps({{"/d", "/c", "echo Card: 7 of 23 checks&& ping -n 60 127.0.0.1 >nul"}});
#else
    DeviceCheck check("/bin/sh", dir.path, [&](bool) { ++results; });
    check.SetSteps({{"-c", "echo Card: 7 of 23 checks&& sleep 60"}});
#endif
    daemon.service.SetDeviceCheck(check);
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(60), [&] { return central.offered.load(); }));

    daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
    CHECK(daemon.CheckDevices().find("This machine is reserved until ") == 0);
    daemon.reserved_until = 0;
    core::JobsOfThisNode().Add(Job("one"));
    CHECK(daemon.CheckDevices() == "A job is on this machine. Check the devices when it has ended.");
    core::JobsOfThisNode().EndedBeforeRun("one", JobPhase::Stopped, "CANCELLED", "");
    CHECK_FALSE(JobLimits().checking_devices);
    CHECK(daemon.CheckDevices(true) == "No device check runs.");

    CHECK(daemon.CheckDevices() == "");
    CHECK(Within(std::chrono::seconds(60), [&] { return !central.offered; }));
    wire::GetStatusResponse status;
    CHECK(Within(std::chrono::seconds(60), [&] {
        return (status = daemon.Status(), true) && status.node().text().find("Now: Card: 7 of 23 checks") != std::string::npos;
    }));
    CHECK(status.node().state() == wire::NODE_STATE_CHECKING);
    CHECK(daemon.CheckDevices(true) == "");
    CHECK(Within(std::chrono::seconds(60), [&] { return !check.Now().running; }));
    CHECK(results == 0);
}

TEST_CASE("The threads of the processor that are lent are a limit", "[daemon_service]") {
    if (!core::CanLimitThreads() || core::ProcessorThreads() < 2) return;
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    auto lent = TheCard();
    lent[1].set_is_enabled(true);
    lent[1].set_cores_allocated(1);
    REQUIRE(daemon.Lend(lent, Token()).success());
    CHECK(core::UsedThreads() == 1);
    lent[1].set_is_enabled(false);  // the card only: the machine helps it with all it has
    REQUIRE(daemon.Lend(lent).success());
    CHECK(core::UsedThreads() == core::ProcessorThreads());
}

TEST_CASE("The window hears whether the threads of a program can be limited", "[daemon_service]") {
    Daemon daemon;
    CHECK(daemon.Ask(&Calls::GetDevices).uses_all_threads() == !core::CanLimitThreads());
}

TEST_CASE("Apply says why a device cannot be lent, and what to do", "[daemon_service]") {
    Checked machine(false);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    CHECK(daemon.Lend(TheCard(), Token()).error_message() ==
          "Card has not passed this machine's checks, so no job can train on it. "
          "Check the devices, or do not lend it.");
}

TEST_CASE("A node that ends answers, and changes nothing any more", "[daemon_service]") {
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    const auto before = memory.Get();
    daemon.service.NodeEnds();
    daemon.Status();  // it still says how it is doing
    CHECK(daemon.Lend(TheCard(), Token()).error_message() == "This node is stopping.");
    CHECK(daemon.Ask(&Calls::DisconnectFromCentral).error_message() == "This node is stopping.");
    CHECK(daemon.SetOffline(true) == "This node is stopping.");
    CHECK(memory.Get() == before);
}

TEST_CASE("The node signs in itself with an email and a password", "[daemon_service]") {
    Checked machine(true);
    httplib::Server accounts;
    const auto token = Token();
    accounts.Post("/api/auth/login", [&](const httplib::Request& request, httplib::Response& response) {
        const auto body = nlohmann::json::parse(request.body);
        if (body["email"] == "ada@example.test" && body["password"] == "a secret") {
            response.set_content(nlohmann::json({{"token", token}}).dump(), "application/json");
        } else {
            response.status = 401;
            response.set_content(R"({"error":"Invalid email or password"})", "application/json");
        }
    });
    const int port = accounts.bind_to_any_port("127.0.0.1");
    std::thread serves([&] { accounts.listen_after_bind(); });
    {
        core::NodeMemoryFile memory;
        Daemon daemon("127.0.0.1:1", memory);
        daemon.server.SetAuthApiUrl("http://127.0.0.1:" + std::to_string(port) + "/api");
        const auto sign_in = [&](const std::string& email, const std::string& password) {
            wire::SignInRequest request;
            request.set_email(email);
            request.set_password(password);
            const auto response = daemon.Ask(&Calls::SignIn, request);
            CHECK(response.success() == response.error_message().empty());
            return response.error_message();
        };
        CHECK(sign_in("ada@example.test", "") == "No sign-in was given");
        const auto wrong = sign_in("ada@example.test", "another");
        INFO(wrong);
        CHECK(wrong.find("password") != std::string::npos);
        CHECK(memory.Get().sign_in.empty());
        CHECK(sign_in("ada@example.test", "a secret") == "");
        CHECK(memory.Get().sign_in == token);
        auto status = daemon.Status();
        CHECK(status.node().state() == wire::NODE_STATE_NOT_SET_UP);
        daemon.server.SetAuthApiUrl("http://127.0.0.1:1/api");
        CHECK_FALSE(sign_in("ada@example.test", "a secret").empty());  // the service is away
    }
    accounts.stop();
    serves.join();
}

TEST_CASE("The window reads whether the account lists the machine", "[daemon_service]") {
    Checked machine(true);
    httplib::Server accounts;
    std::atomic<bool> takes{false};
    accounts.Post("/api/machines/register", [&](const httplib::Request& request, httplib::Response& response) {
        if (!takes) {
            response.status = 400;
            response.set_content(R"({"error":"Too many machines"})", "application/json");
            return;
        }
        const nlohmann::json known = {{"machine_id", nlohmann::json::parse(request.body).at("node_id")}};
        response.set_content(nlohmann::json({{"machine", known}, {"api_key", "a key"}}).dump(), "application/json");
    });
    const int port = accounts.bind_to_any_port("127.0.0.1");
    std::thread serves([&] { accounts.listen_after_bind(); });
    {
        core::NodeMemoryFile memory;
        Daemon daemon("127.0.0.1:1", memory);
        daemon.server.SetAuthApiUrl("http://127.0.0.1:" + std::to_string(port) + "/api");
        MachineAccount account(daemon.server, memory, "Desk", [&] { return daemon.service.FindDevices(); },
                               std::chrono::milliseconds(50));
        daemon.service.SetMachineAccount(account);
        account.Start();
        auto status = daemon.Status();
        CHECK_FALSE(status.machine_known());
        CHECK(status.machine_problem().empty());  // nobody signed in, so nobody was asked
        CHECK(status.machine_name() == "Desk");
        CHECK(status.accounts_address() == "http://127.0.0.1:" + std::to_string(port) + "/api");
        REQUIRE(daemon.SignIn(Token()).success());
        CHECK(Within(std::chrono::seconds(60), [&] {
            return (status = daemon.Status(), true) &&
                   status.machine_problem() == "The CyxWiz service didn't accept it: Too many machines.";
        }));
        CHECK_FALSE(status.machine_known());
        takes = true;
        CHECK(Within(std::chrono::seconds(60),
                     [&] { return (status = daemon.Status(), true) && status.machine_known(); }));
        CHECK(status.machine_problem().empty());
    }
    accounts.stop();
    serves.join();
}

TEST_CASE("A choice made while the server is away counts when it is back", "[daemon_service]") {
    Checked machine(true);
    int port = 0;
    { port = Central().port; }
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:" + std::to_string(port), memory);
    const auto applied = daemon.Lend(TheCard(), Token());
    CHECK(applied.success());
    CHECK_FALSE(applied.connected_to_central());
    CHECK(daemon.TakesPart());
    CHECK(memory.Get().takes_part);

    Central central(port);
    REQUIRE(central.server);
    daemon.server.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(60), [&] { return daemon.Connected(); }));
    CHECK(central.registered == 1);
}

TEST_CASE("The owner has the server asked at once", "[daemon_service]") {
    Checked machine(true);
    int port = 0;
    { port = Central().port; }
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:" + std::to_string(port), memory);
    CHECK(daemon.AskServer() == "This node is not lent to others, so there is nothing to ask the server.");
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    daemon.server.StartHeartbeat(600);

    Central central(port);
    REQUIRE(central.server);
    CHECK(daemon.AskServer() == "");
    CHECK(daemon.Connected());  // as soon as the question is answered, not some rounds later
    daemon.service.NodeEnds();
    CHECK(daemon.AskServer() == "This node is stopping.");
}

TEST_CASE("The server's no reaches the owner", "[daemon_service]") {
    Checked machine(true);
    Central central;
    central.refuses = "This node is registered to another account";
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    const auto applied = daemon.Lend(TheCard(), Token());
    CHECK_FALSE(applied.success());
    CHECK(applied.error_message() == "The central server refused this node: This node is registered to another account");
}

TEST_CASE("A device that no longer passes its check keeps the node from going online", "[daemon_service]") {
    Central central;
    core::NodeMemoryFile memory;
    {
        Checked machine(true);
        Daemon daemon(central.Address(), memory);
        REQUIRE(daemon.Lend(TheCard(), Token()).success());
    }
    {
        Checked machine(false);  // a new driver, say
        Daemon daemon(central.Address(), memory);
        daemon.service.GoOn();
        daemon.server.StartHeartbeat(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));
        CHECK(central.registered == 1);  // it is not offered with another device instead
        CHECK_FALSE(core::GetLentPaths());
        auto status = daemon.Status();
        CHECK(status.node().state() == wire::NODE_STATE_NEEDS_ATTENTION);
        const auto newer = Token();
        REQUIRE(daemon.SignIn(newer).success());
        CHECK(memory.Get().sign_in == newer);
        CHECK(memory.Get().takes_part);  // its owner never took it out
        CHECK_FALSE(core::LentProblem().empty());  // and no job gets in
        CHECK(daemon.TakesPart());  // so that the window offers to take it out
    }
    Checked machine(true);  // checked again: it goes on by itself
    Daemon daemon(central.Address(), memory);
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(60), [&] { return central.registered == 2; }));
}

// A node whose trials say what the test wants, run as the daemon runs them
struct Trials {
    explicit Trials(Daemon& daemon) : daemon(daemon) { daemon.service.SetDeviceCheck(check); }

    // What it tries when it is asked now
    std::vector<std::string> Due(const std::optional<cyxwiz::ProcessDeviceSelection>& refused = {},
                                 std::chrono::minutes later = {}) {
        tried.clear();
        daemon.service.TryPathsWhenDue(refused, std::chrono::steady_clock::now() + later);
        REQUIRE(Within(std::chrono::seconds(60), [&] { return !check.Now().running; }));
        return tried;
    }
    // As after a check of the devices
    std::vector<std::string> All() {
        tried.clear();
        Try(true);
        return tried;
    }
    void Try(bool all) {
        daemon.service.TryPaths(all, [this](const cyxwiz::RouteQualificationRecord& path) -> std::optional<std::string> {
            tried.push_back(path.display_name);
            if (!known) return std::nullopt;
            return path.display_name == "Card" ? card_fails : processor_fails;
        });
    }

    Daemon& daemon;
    std::string card_fails = "no card", processor_fails;
    bool known = true;
    std::vector<std::string> tried;
    TempDir dir;
    DeviceCheck check{{}, dir.path, [this](bool measured) { Try(measured); }};
};
using Names = std::vector<std::string>;
constexpr cyxwiz::ProcessDeviceSelection kCardPath{cyxwiz::DeviceType::OPENCL, 0};

TEST_CASE("What jobs take is tried closed in once, while nobody has the machine", "[daemon_service][closed_in]") {
    if (!core::kClosesJobsIn) return;
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    Trials trials(daemon);
    const auto card = [&] { return daemon.Ask(&Calls::GetDevices).devices(0); };
    CHECK(trials.Due().empty());  // nothing is lent
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    CHECK(card().closed_in_path() == "OpenCL");
    CHECK_FALSE(card().closed_in_tried());

    core::JobsOfThisNode().Add(Job("one"));
    CHECK(trials.Due().empty());
    core::JobsOfThisNode().EndedBeforeRun("one", JobPhase::Stopped, "CANCELLED", "");
    NodeInGroup() = true;
    CHECK(trials.Due().empty());
    NodeInGroup() = false;
    daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
    CHECK(trials.Due().empty());
    CHECK_FALSE(JobLimits().checking_devices);

    trials.known = false;  // another program has the card now
    CHECK(trials.Due(kCardPath) == Names{"Card"});  // a job could not begin: the next one could not either
    CHECK(card().choice().is_enabled());
    daemon.reserved_until = 0;
    // Not at once again, and then less and less often
    std::chrono::minutes at{0};
    for (const int wait : {10, 20, 40, 80, 120, 120}) {
        INFO(wait);
        CHECK(trials.Due({}, at + std::chrono::minutes(wait - 1)).empty());
        at += std::chrono::minutes(wait + 1);
        CHECK(trials.Due({}, at) == Names{"Card"});
    }
    CHECK(daemon.Status().node().state() != wire::NODE_STATE_CHECKING);

    trials.known = true;
    trials.card_fails.clear();
    CHECK(trials.Due(kCardPath) == Names{"Card"});
    CHECK(card().closed_in_tried());
    CHECK(trials.Due().empty());  // it is known from here on
    CHECK(memory.Get().trials.size() == 1);

    JobLimits().jobs_are_open = true;  // jobs.closed_in: false
    CHECK(trials.Due(kCardPath).empty());
    CHECK(trials.All().empty());
    JobLimits().jobs_are_open = false;
}

TEST_CASE("Who has the machine waits only for what their next job takes", "[daemon_service][closed_in]") {
    if (!core::kClosesJobsIn) return;
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    Trials trials(daemon);
    auto lent = TheCard();
    lent[1].set_is_enabled(true);
    REQUIRE(daemon.Lend(lent, Token()).success());
    daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
    trials.card_fails.clear();
    const auto next = NodeJobRoute();  // jobs take the processor here, as these tests do
    REQUIRE(next);
    REQUIRE(next->type == cyxwiz::DeviceType::CPU);
    SECTION("it works, and the card's turn comes when nobody has the machine") {
        CHECK(trials.Due(next) == Names{"Processor"});
        CHECK(trials.Due({}, std::chrono::minutes(11)).empty());
        daemon.reserved_until = 0;
        CHECK(trials.Due({}, std::chrono::minutes(11)) == Names{"Card"});
    }
    SECTION("it does not, so that their next job takes the card") {
        trials.processor_fails = "no processor";
        CHECK(trials.Due(next) == Names{"Processor", "Card"});
    }
}

TEST_CASE("What does not work closed in is lent by its owner's word only", "[daemon_service][closed_in]") {
    if (!core::kClosesJobsIn) return;
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    Trials trials(daemon);
    const auto card = [&] { return daemon.Ask(&Calls::GetDevices).devices(0); };
    REQUIRE(daemon.Lend(TheCard(), Token()).success());
    CHECK(trials.Due() == Names{"Card"});
    CHECK(core::LentProblem() == "Card passed its check, but does not work closed in.");
    CHECK_FALSE(card().choice().is_enabled());
    CHECK(card().path().empty());
    CHECK(card().open_path() == "OpenCL");
    CHECK(card().open_because() == "no card");
    CHECK(daemon.Lend(TheCard()).error_message().find("Card passed its check, but does not work closed in. Do not lend it.") == 0);

    auto lent = TheCard();
    lent[0].set_not_closed_in(true);
    REQUIRE(daemon.Lend(lent).success());
    CHECK(core::LentOpen(cyxwiz::DeviceType::OPENCL, 0));
    CHECK(card().choice().is_enabled());
    CHECK(card().choice().not_closed_in());
    CHECK(daemon.Status().node().text().find("Jobs on Card are not closed in") != std::string::npos);
    CHECK(trials.Due().empty());

    SECTION("without it the card is left out, and the processor goes on") {
        lent[0].set_not_closed_in(false);
        lent[1].set_is_enabled(true);
        CHECK_FALSE(daemon.Lend(lent).success());  // not while its owner looks on
        memory.Change([](core::NodeMemory& kept) {
            kept.devices[0].not_closed_in = false;
            kept.devices[1].lent = true;
        });
        daemon.service.GoOn();
        CHECK(core::LentProblem().empty());
        REQUIRE(core::GetLentPaths());
        CHECK(core::GetLentPaths()->front().type == cyxwiz::DeviceType::CPU);
        CHECK(daemon.Status().node().text().find("Card is not lent") != std::string::npos);
        CHECK(memory.Get().devices[0].lent);  // its owner's choice stays for the day when it works
    }
    SECTION("it goes with its reason, for good") {
        trials.card_fails.clear();  // a new driver, say
        CHECK(trials.All() == Names{"Processor", "Card"});
        CHECK_FALSE(core::LentOpen(cyxwiz::DeviceType::OPENCL, 0));
        CHECK_FALSE(memory.Get().devices[0].not_closed_in);
        trials.card_fails = "no card any more";
        trials.All();
        CHECK_FALSE(card().choice().is_enabled());
        CHECK_FALSE(core::LentOpen(cyxwiz::DeviceType::OPENCL, 0));
    }
    SECTION("it goes with the node's place") {
        // At once, also for who has the machine still
        daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
        if (GENERATE(true, false)) daemon.Ask(&Calls::SignOut);
        else daemon.Ask(&Calls::DisconnectFromCentral);
        CHECK(memory.Get().devices[0].lent);
        CHECK_FALSE(memory.Get().devices[0].not_closed_in);
        REQUIRE(core::GetLentPaths());
        CHECK_FALSE(core::LentOpen(cyxwiz::DeviceType::OPENCL, 0));
    }
}

TEST_CASE("What one account lent is not offered for the next one", "[daemon_service]") {
    Central central;
    core::NodeMemoryFile memory;
    {
        Checked machine(true);
        Daemon daemon(central.Address(), memory);
        REQUIRE(daemon.Lend(TheCard(), Token("ada")).success());
    }
    const int ada = central.registered;
    {
        Checked machine(false);
        Daemon daemon(central.Address(), memory);
        daemon.service.GoOn();  // it cannot lend, so ada's node is not in service
        REQUIRE(daemon.SignIn(Token("bob")).success());
        CHECK_FALSE(memory.Get().takes_part);
        CHECK_FALSE(daemon.TakesPart());
    }
    Checked machine(true);
    Daemon daemon(central.Address(), memory);
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    CHECK(central.registered == ada);  // bob never lent anything
}

TEST_CASE("Devices that were checked anew show the new result", "[daemon_service]") {
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    const auto card = [&] { return daemon.Ask(&Calls::GetDevices).devices(0).check(); };
    CHECK(card() == wire::DEVICE_CHECK_PASSED);
    Checked again(false);
    daemon.service.GoOn();  // as after each check
    CHECK(card() == wire::DEVICE_CHECK_FAILED);
}

TEST_CASE("Every line of the log reaches its readers, also one that is no UTF-8", "[daemon_service][log]") {
    core::KeepLogOfStart();  // from here on its lines are kept
    Daemon daemon;
    spdlog::warn("{}", "the first line");
    spdlog::warn("{}", "Config loaded from: caf\xE9.yaml");  // as Windows writes the name of a file

    wire::GetLogsRequest request;
    request.set_limit(2);
    auto lines = daemon.Ask(&Calls::GetLogs, request).entries();
    REQUIRE(lines.size() == 2);
    CHECK(lines[0].message() == "the first line");
    CHECK(lines[1].message() == "Config loaded from: caf?.yaml");
    CHECK(lines[0].number() > 0);
    CHECK(lines[1].number() == lines[0].number() + 1);

    // Who has some of them asks for the others only
    request.set_after(lines[0].number());
    request.set_limit(100);
    CHECK(daemon.Ask(&Calls::GetLogs, request).entries_size() == 1);
    request.set_after(lines[1].number());
    CHECK(daemon.Ask(&Calls::GetLogs, request).entries().empty());

    std::ostringstream out, err;
    CHECK(cli::Run({"logs", "--last", "1", "--node", daemon.address}, {out, err, {}}) == cli::kDone);
    INFO(err.str());
    CHECK(out.str().find("Config loaded from: caf?.yaml\n") != std::string::npos);

    std::mutex mutex;
    std::vector<wire::LogEntry> heard;
    grpc::ClientContext context;
    const auto stream = daemon.calls->StreamLogs(&context, {});
    std::thread listens([&] {
        for (wire::LogEntry line; stream->Read(&line);) {
            std::lock_guard<std::mutex> lock(mutex);
            heard.push_back(line);
        }
    });
    CHECK(Within(std::chrono::seconds(60), [&] {
        spdlog::warn("{}", "live: caf\xE9");
        std::lock_guard<std::mutex> lock(mutex);
        return heard.size() > 1 && heard[1].message() == "live: caf?" && heard[1].number() > heard[0].number();
    }));
    context.TryCancel();
    listens.join();
}

TEST_CASE("The window reads the node's jobs", "[daemon_service]") {
    Daemon daemon;
    Trains("lists_ended", 3);
    core::JobsOfThisNode().RunEnded("lists_ended", JobPhase::Failed, "DATA_ERROR", "no such column");
    Trains("lists_running", 2);
    core::JobsOfThisNode().AddRefused(Job("lists_refused"), "REFUSED", "This node takes no jobs.");

    // The list is the process's: the other cases' jobs are in it too
    std::vector<core::NodeJob> jobs;
    const auto ours = [&] { std::erase_if(jobs, [](const core::NodeJob& job) { return job.id.rfind("lists_", 0) != 0; }); };
    ipc::DaemonClient terminal;  // it asks for those that have not ended
    REQUIRE(terminal.Connect(daemon.address));
    REQUIRE(terminal.ListJobs(jobs));
    ours();
    REQUIRE(jobs.size() == 1);
    CHECK(jobs[0].id == "lists_running");
    CHECK(jobs[0].phase == JobPhase::Training);
    CHECK(jobs[0].losses.size() == 2);

    wire::ListJobsRequest all;
    all.set_include_completed(true);
    const auto listed = daemon.Ask(&Calls::ListJobs, all);
    jobs.clear();
    for (const auto& job : listed.jobs()) jobs.push_back(ipc::ReadJobInfo(job));
    ours();
    REQUIRE(jobs.size() == 3);
    CHECK(jobs[0].id == "lists_refused");  // the newest first
    CHECK(jobs[0].reason == "This node takes no jobs.");
    CHECK(jobs[2].reason_code == "DATA_ERROR");
    CHECK(jobs[2].name == "graph of lists_ended");
    CHECK(jobs[2].reason == "no such column");
    CHECK(jobs[2].losses.empty());  // the list stays small
    all.set_limit(2);
    CHECK(daemon.Ask(&Calls::ListJobs, all).jobs_size() == 2);
    CHECK(daemon.Ask(&Calls::ListJobs, all).jobs(0).id() == "lists_refused");
}

TEST_CASE("The terminal reads the node and stops a job", "[daemon_service]") {
    Daemon daemon;
    ipc::DaemonClient terminal;
    REQUIRE(terminal.Connect(daemon.address));
    ipc::DaemonStatus status;
    REQUIRE(terminal.GetStatus(status));
    CHECK(status.node_id == "node");
    CHECK(status.node.state == core::NodeState::SignedOut);
    CHECK_FALSE(status.connected_to_central);

    Trains("stops", 1);
    std::string error;
    CHECK(terminal.CancelJob("stops", error));
    CHECK(daemon.stopped == std::vector<std::string>{"stops"});
    CHECK(core::JobsOfThisNode().Find("stops")->phase == JobPhase::Stopped);
    CHECK_FALSE(terminal.CancelJob("stops", error));
    CHECK(error.find("does not run on this node") != std::string::npos);
    CHECK_FALSE(terminal.CancelJob("nobody", error));
    CHECK(daemon.stopped.size() == 1);
}

TEST_CASE("The window ends the node, or starts it again", "[daemon_service]") {
    Daemon daemon;
    CHECK(daemon.Ask(&Calls::Restart).success());
    CHECK(daemon.again == 1);
    CHECK(daemon.ended == 0);
    wire::ShutdownRequest end;
    end.set_graceful(true);
    CHECK(daemon.Ask(&Calls::Shutdown, end).success());
    CHECK(daemon.ended == 1);

    // A connection that asks nothing does not hold it up
    const auto start = std::chrono::steady_clock::now();
    daemon.service.Stop();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(4));
}

namespace {

// A daemon with this settings file, and who changes it
struct Settings {
    TempDir dir;
    std::string file = (dir.path / "server_config.yaml").string();
    core::ConfigManager settings;
    std::optional<Daemon> daemon;
    wire::SetConfigRequest request;  // what it has, until a test says otherwise

    explicit Settings(const std::string& text, const std::vector<std::string>& arguments = {}) {
        std::filesystem::create_directories(dir.path);
        std::ofstream(file) << text;
        REQUIRE(settings.Load(file));
        Runs(core::WithOptions(settings.GetConfig(), core::OptionsOf(arguments)));
        daemon.emplace("127.0.0.1:1", Daemon::Nothing(), &settings, arguments);
        const auto now = Now();
        request.set_node_name(now.node_name());
        request.set_central_server_address(now.central_server_address());
        request.set_max_concurrent_jobs(now.max_concurrent_jobs());
        request.set_log_level(now.log_level());
    }
    ~Settings() { Runs({}); }
    // What the daemon started with is the process's
    static void Runs(const core::NodeConfig& config) {
        core::BackendManager::Instance().Initialize(config);
        core::BackendManager::Instance().Shutdown();
    }
    wire::GetConfigResponse Now() { return daemon->Ask(&Calls::GetConfig); }
    wire::SetConfigResponse Change() {
        const auto response = daemon->Ask(&Calls::SetConfig, request);
        CHECK(response.success() == response.error_message().empty());
        return response;
    }
    core::NodeConfig Saved() const {
        core::NodeConfig config;
        REQUIRE(core::ConfigManager::LoadConfig(file, config));
        return config;
    }
};

}  // namespace

TEST_CASE("The window changes the node's settings through the node", "[daemon_service][settings]") {
    Settings node("network:\n  p2p_address: 127.0.0.1:1234\n");
    auto& request = node.request;
    request.set_max_concurrent_jobs(3);
    request.set_offered_while_in_use(true);
    CHECK_FALSE(node.Now().restart_required());
    CHECK(node.Change().success());
    CHECK_FALSE(node.Now().restart_required());  // these two count at once
    request.clear_offered_while_in_use();
    CHECK(node.Saved().max_concurrent_jobs == 3);
    CHECK(node.Saved().offered_while_in_use);
    CHECK(node.Saved().p2p_address == "127.0.0.1:1234");  // what the window does not show stays

    // A server that cannot be never gets into the file
    request.set_cyxwiz_server("10.0.0.1:8000");
    CHECK(node.Change().error_message().find("can't be used") != std::string::npos);
    request.set_cyxwiz_server("https://cloud.example.com");
    request.set_server_ca_file((node.dir.path / "no.crt").string());
    CHECK(node.Change().error_message().find("The certificate authority cannot be used: ") == 0);
    std::ofstream(node.dir.path / "no.crt") << "no certificate";
    CHECK(node.Change().error_message().find("holds no PEM certificate") != std::string::npos);
    request.clear_server_ca_file();
    request.set_http_api_port(70000);
    CHECK(node.Change().error_message() == "A port is a number from 1 to 65535");
    CHECK(node.Saved().cyxwiz_server.empty());

    request.set_http_api_port(8181);
    CHECK(node.Change().restart_required());
    CHECK(node.Saved().cyxwiz_server == "https://cloud.example.com");
    CHECK(node.Now().cyxwiz_server() == "https://cloud.example.com");
    CHECK(node.Now().http_api_port() == 8181);
    CHECK(node.Now().restart_required());  // also for a window that opens later

    // A program from before these settings leaves them as they are
    request.clear_cyxwiz_server();
    request.clear_http_api_port();
    CHECK(node.Change().success());
    CHECK(node.Saved().cyxwiz_server == "https://cloud.example.com");
    CHECK(node.Saved().http_api_port == 8181);
}

TEST_CASE("The settings of the models count at once", "[daemon_service][settings][models]") {
    Settings node("deployment:\n  enabled: false\n");
    std::vector<bool> served;
    std::string failure;
    node.daemon->service.SetServeModels([&](bool on, bool) { served.push_back(on); return failure; }, "", true);
    auto now = node.Now();
    CHECK_FALSE(now.serve_models());
    CHECK(now.serve_models_again());
    CHECK(now.memory_for_models_mb() == 0);  // a quarter of what is lent

    // A window that does not know them leaves them alone
    CHECK(node.Change().success());
    CHECK_FALSE(node.Saved().deployment_enabled);

    node.request.set_serve_models(true);
    node.request.set_memory_for_models_mb(1800);
    node.request.set_serve_models_again(false);
    const auto answer = node.Change();
    CHECK(answer.success());
    CHECK_FALSE(answer.restart_required());
    REQUIRE_FALSE(served.empty());
    CHECK(served.back());
    CHECK(core::MemoryForModels() == 1800 * core::kMegabyte);
    now = node.Now();
    CHECK(now.serve_models());
    CHECK(now.memory_for_models_mb() == 1800);
    CHECK_FALSE(now.serve_models_again());
    CHECK(node.Saved().memory_for_models_mb == 1800);
    CHECK_FALSE(node.Saved().serve_models_again);

    // Saved is saved: what does not work with it yet is another thing
    failure = "A port for the models is not free: 8082 (network.http_api_port).";
    node.request.set_http_api_port(8183);
    const auto taken = node.Change();
    CHECK(taken.success());
    CHECK(taken.problem() == failure + " The node tries again at its next start.");
    CHECK(taken.restart_required());  // the new port counts from then on
    CHECK(node.Saved().http_api_port == 8183);
    CHECK(node.daemon->Status().node().text().find("Nobody can reserve this machine. It serves no models: " + failure) == 0);
    failure.clear();
    CHECK(node.Change().problem().empty());
    CHECK(node.daemon->Status().node().text() == "Nobody can reserve this machine.");
    core::SetMemoryForModels(0);
}

TEST_CASE("The accounts service is judged like the server: the sign-in goes there", "[daemon_service][settings]") {
    Settings node("network:\n  auth_api_url: http://127.0.0.1:3002/api\n");
    for (const char* address : {"accounts.example.com/api", "ftp://accounts.example.com/api", "file:///C:/accounts",
                                "http://203.0.113.7/api", "https://"}) {
        INFO(address);
        node.request.set_auth_api_url(address);
        CHECK_FALSE(node.Change().success());
        CHECK(node.Saved().auth_api_url == "http://127.0.0.1:3002/api");
    }
    node.request.set_auth_api_url("https://accounts.example.com/api");
    CHECK(node.Change().restart_required());
    CHECK(node.Saved().auth_api_url == "https://accounts.example.com/api");
}

TEST_CASE("A server that an option decides is not changed in the settings", "[daemon_service][settings]") {
    const std::string file = "network:\n  cyxwiz_server: https://one.example.com\n";
    Settings node(file, {"--config=x", "--server=https://two.example.com", "--http-port=9000"});
    CHECK_FALSE(node.Now().restart_required());  // another one in the file does nothing, now and later

    node.request.set_cyxwiz_server("https://three.example.com");
    auto answer = node.Change();
    CHECK_FALSE(answer.success());
    CHECK(answer.error_message().find("This node was started with --server=, and that decides its server.") == 0);
    CHECK(node.Saved().cyxwiz_server == "https://one.example.com");
    node.request.clear_cyxwiz_server();
    node.request.set_auth_api_url("https://three.example.com/api");
    CHECK_FALSE(node.Change().success());
    node.request.clear_auth_api_url();
    node.request.set_http_api_port(9001);
    CHECK(node.Change().error_message().find("--http-port=") != std::string::npos);

    // The rest counts as ever
    node.request.clear_http_api_port();
    node.request.set_max_concurrent_jobs(5);
    answer = node.Change();
    CHECK(answer.success());
    CHECK_FALSE(answer.restart_required());
    node.request.set_node_name("Workshop");
    CHECK(node.Change().restart_required());
    CHECK(node.Saved().max_concurrent_jobs == 5);
    CHECK(node.Saved().cyxwiz_server == "https://one.example.com");
}
