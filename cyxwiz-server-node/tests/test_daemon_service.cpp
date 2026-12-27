// The daemon's own answers to the window, the terminal and the commands, asked
// through the client they use: how it is doing, its jobs, a stop, a restart.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/config_manager.h"
#include "core/lent_devices.h"
#include "core/node_jobs.h"
#include "core/node_memory.h"
#include "core/processor.h"
#include "core/route_qualification_snapshot.h"
#include "ipc/daemon_client.h"
#include "ipc/daemon_service.h"
#include "device_check.h"
#include "job_limits.h"
#include "machine_account.h"
#include "node_client.h"

#include <daemon.grpc.pb.h>
#include <grpcpp/grpcpp.h>
#include <httplib.h>
#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>
#include <node.grpc.pb.h>

using namespace cyxwiz::servernode;
using core::JobPhase;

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

// A daemon without a central server, models or settings, and its client.
struct Daemon {
    core::NodeMemoryFile& memory;
    NodeClient server;  // the central server, as the daemon knows it
    std::int64_t reserved_until = 0;
    std::vector<std::string> stopped;
    int ended = 0, again = 0;
    ipc::DaemonServiceImpl service;
    ipc::DaemonClient client;
    std::unique_ptr<cyxwiz::daemon::DaemonService::Stub> calls;  // what only the commands ask

    explicit Daemon(const std::string& central = "127.0.0.1:1", core::NodeMemoryFile& remembers = Nothing(),
                    core::ConfigManager* settings = nullptr)
        : memory(remembers), server(central, "node"), service("node", [this](const std::string& id) {
              const auto job = core::JobsOfThisNode().Find(id);
              if (!job || core::HasEnded(job->phase)) return false;
              stopped.push_back(id);
              core::JobsOfThisNode().RunEnded(id, JobPhase::Stopped, "CANCELLED", "It was stopped on this node.");
              return true;
          }, [this](bool) { return reserved_until; }, nullptr, &server, remembers, nullptr, settings) {
        memory.Load(central);
        server.RememberIn(memory);
        service.SetEndDaemon([this](bool start_again) { ++(start_again ? again : ended); });
        std::string address;
        for (int port = 47150; port < 47200; ++port) {
            address = "127.0.0.1:" + std::to_string(port);
            if (service.Start(address)) break;
        }
        REQUIRE(client.Connect(address));
        calls = cyxwiz::daemon::DaemonService::NewStub(
            grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
    }
    // Why not; empty: it did
    std::string Pause(bool paused) {
        grpc::ClientContext context;
        cyxwiz::daemon::PauseRequest request;
        cyxwiz::daemon::PauseResponse response;
        request.set_paused(paused);
        REQUIRE(calls->Pause(&context, request, &response).ok());
        return response.error_message();
    }
    std::string CheckDevices(bool stop = false) {
        grpc::ClientContext context;
        cyxwiz::daemon::CheckDevicesRequest request;
        cyxwiz::daemon::CheckDevicesResponse response;
        request.set_stop(stop);
        REQUIRE(calls->CheckDevices(&context, request, &response).ok());
        return response.error_message();
    }
    std::string AskServer() {
        grpc::ClientContext context;
        cyxwiz::daemon::AskServerResponse response;
        REQUIRE(calls->AskServer(&context, {}, &response).ok());
        return response.error_message();
    }
    static core::NodeMemoryFile& Nothing() {
        static core::NodeMemoryFile none;
        none.Load("nowhere");
        return none;
    }
    ~Daemon() {
        client.Disconnect();
        service.Stop();
        core::JobsOfThisNode().NodeStops();  // the list is the process's: the next case starts without a running job
        JobLimits().paused_since = 0;        // and so is this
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
    std::atomic<std::int64_t> reserved_until{0};  // somebody has the node
    std::atomic<std::int64_t> card_mb{0};  // what the node lends of its last device
    std::string refuses;  // set before anybody asks
    grpc::Status RegisterNode(grpc::ServerContext*, const cyxwiz::protocol::RegisterNodeRequest* request,
                              cyxwiz::protocol::RegisterNodeResponse* response) override {
        if (!refuses.empty()) return {grpc::StatusCode::PERMISSION_DENIED, refuses};
        ++registered;
        offered = request->info().is_online();
        for (const auto& device : request->info().devices()) card_mb = device.vram_available() >> 20;
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_node_id("node");
        return grpc::Status::OK;
    }
    grpc::Status Heartbeat(grpc::ServerContext*, const cyxwiz::protocol::HeartbeatRequest* request,
                           cyxwiz::protocol::HeartbeatResponse* response) override {
        offered = request->current_status().is_online();
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_keep_alive(true);
        response->set_reserved_until(reserved_until);
        return grpc::Status::OK;
    }
    std::string Address() const { return "127.0.0.1:" + std::to_string(port); }
};

// A machine whose processor passed its check, and its card if `card` says so
struct Checked {
    explicit Checked(bool card) {
        // The daemon tells what the machine has; here nothing measures it
        core::SetNodeDeviceMemory({{cyxwiz::DeviceType::OPENCL, 0, std::uint64_t{8000} << 20, "Card", true}});
        cyxwiz::RouteQualificationSnapshot snapshot;
        snapshot.matrix_id = "daemon-service-test";
        cyxwiz::RouteQualificationRecord processor;
        processor.type = cyxwiz::DeviceType::CPU;
        processor.display_name = "Processor";
        processor.certified = true;
        snapshot.routes = {processor};
        auto gpu = processor;
        gpu.type = cyxwiz::DeviceType::OPENCL;
        gpu.display_name = "Card";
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
    ipc::DaemonStatus status;
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.node.state == core::NodeState::SignedOut);
    CHECK(status.node.title == "Signed out");
    CHECK(status.node.next_step == "Sign in with your CyxWiz account.");
    CHECK_FALSE(status.connected_to_central);

    daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.node.state == core::NodeState::Training);
    CHECK(status.node.text.find("reserved until") != std::string::npos);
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
        ipc::DaemonStatus status;
        REQUIRE(daemon.client.GetStatus(status));
        return status.node.state == core::NodeState::Training ? status.node.text : std::string();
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
    ipc::DaemonStatus status;
    REQUIRE(daemon.client.GetStatus(status));
    CHECK_FALSE(status.takes_part);

    daemon.server.SetAuthToken(Token());
    REQUIRE(daemon.server.TakePart({}));
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.connected_to_central);
    CHECK(status.takes_part);

    central.server->Shutdown(std::chrono::system_clock::now());
    CHECK_FALSE(daemon.server.SendHeartbeat());
    REQUIRE(daemon.client.GetStatus(status));
    CHECK_FALSE(status.connected_to_central);
    CHECK(status.takes_part);  // its owner can still take it out
    daemon.server.Disconnect();
    REQUIRE(daemon.client.GetStatus(status));
    CHECK_FALSE(status.takes_part);
}

namespace {

// The card and half its memory, not the processor
std::vector<ipc::DeviceAllocationInfo> TheCard() {
    ipc::DeviceAllocationInfo card, processor;
    card.device_name = "Card";
    card.vram_total_mb = 8000;
    card.vram_allocation_mb = 4000;
    card.priority = ipc::AllocPriority::High;
    processor.device_type = ipc::AllocDeviceType::Cpu;
    processor.device_name = "Processor";
    processor.is_enabled = false;
    processor.cpu_cores_allocation = 6;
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
        std::vector<ipc::DeviceAllocationInfo> devices;
        REQUIRE(daemon.client.GetDevices(devices));
        CHECK(std::none_of(devices.begin(), devices.end(), [](const auto& device) { return device.is_enabled; }));
        CHECK(daemon.client.SetAllocations(TheCard(), "").message == "Sign in before you lend this machine.");
        CHECK(memory.Get().devices.empty());
        const auto applied = daemon.client.SetAllocations(TheCard(), token);
        INFO(applied.message);
        REQUIRE(applied.success);
        CHECK(applied.connected_to_central);
        CHECK(applied.node_id == "node");
        core::SetLentPaths({});
    }
    REQUIRE(central.registered == 1);
    CHECK(on_disk().find(token) != std::string::npos);

    core::NodeMemoryFile memory(file);
    Daemon daemon(central.Address(), memory);
    ipc::DaemonStatus status;
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(10), [&] { return daemon.client.GetStatus(status) && status.connected_to_central; }));
    CHECK(central.registered == 2);
    REQUIRE(core::GetLentPaths());
    CHECK(core::GetLentPaths()->front().type == cyxwiz::DeviceType::OPENCL);
    CHECK(core::GetLentPaths()->front().memory_mb == 4000);

    std::vector<ipc::DeviceAllocationInfo> lent;
    REQUIRE(daemon.client.GetDevices(lent));
    REQUIRE(lent.size() == 2);
    CHECK(lent[0].device_name == "Card");
    CHECK(lent[0].is_enabled);
    CHECK(lent[0].vram_allocation_mb == 4000);
    CHECK(lent[0].priority == ipc::AllocPriority::High);
    CHECK(lent[1].device_type == ipc::AllocDeviceType::Cpu);
    CHECK_FALSE(lent[1].is_enabled);
    CHECK(lent[1].cpu_cores_allocation == 6);
    CHECK(lent[1].device_name == core::ProcessorName());
    CHECK(lent[1].cpu_cores_total == core::ProcessorThreads());

    // The sign-in is the node's now: the next choice comes without one
    CHECK(daemon.client.SetAllocations(TheCard(), "").success);
    CHECK(daemon.client.SignOut());
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.node.state == core::NodeState::SignedOut);
    CHECK_FALSE(status.takes_part);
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
        choice[0].vram_total_mb = 9000;
        choice[0].vram_allocation_mb = memory_mb;
        REQUIRE(daemon.client.SetAllocations(choice, "").success);
        CHECK(memory.Get().devices.front().memory_lent_mb == static_cast<std::uint64_t>(memory_mb));
        grpc::ClientContext context;
        cyxwiz::daemon::GetDevicesResponse devices;
        REQUIRE(daemon.calls->GetDevices(&context, cyxwiz::daemon::GetDevicesRequest(), &devices).ok());
        const auto shown = static_cast<std::int64_t>(devices.devices(0).memory_for_jobs_mb());
        CHECK(core::LentDeviceBytes(cyxwiz::DeviceType::OPENCL, 0) >> 20 == static_cast<std::uint64_t>(shown));
        CHECK(Within(std::chrono::seconds(10), [&] { return central.card_mb == shown; }));
        return shown;
    };
    CHECK(lend(4000) == 4000);
    CHECK(lend(8600) == 8000);
}

TEST_CASE("A paused node is offered to nobody, also after a restart", "[daemon_service]") {
    Checked machine(true);
    Central central;
    TempDir dir;
    const auto file = dir.path / "node.json";
    {
        core::NodeMemoryFile memory(file);
        Daemon daemon(central.Address(), memory);
        CHECK(daemon.Pause(true) == "This node is not lent to others, so there is nothing to pause.");
        REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
        daemon.server.StartHeartbeat(60);  // only a pause itself makes it speak before that
        CHECK(Within(std::chrono::seconds(10), [&] { return central.offered.load(); }));
        CHECK(daemon.Pause(true) == "");
        CHECK(Within(std::chrono::seconds(10), [&] { return !central.offered; }));
        const auto since = memory.Get().paused_since;
        CHECK(since > 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(daemon.Pause(true) == "");
        CHECK(memory.Get().paused_since == since);  // who came after the first word stays out
        ipc::DaemonStatus status;
        REQUIRE(daemon.client.GetStatus(status));
        CHECK(status.node.state == core::NodeState::Paused);
        CHECK(status.takes_part);
        CHECK(status.uptime_seconds >= 1);  // the second above
        CHECK(status.uptime_seconds < 120);
    }
    core::SetLentPaths({});
    CHECK(JobLimits().paused_since == 0);

    core::NodeMemoryFile memory(file);
    Daemon daemon(central.Address(), memory);
    central.registered = 0;
    central.offered = true;
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(10), [&] { return central.registered == 1 && !central.offered; }));
    CHECK(daemon.Pause(false) == "");
    CHECK(Within(std::chrono::seconds(10), [&] { return central.offered.load(); }));
    CHECK(memory.Get().paused_since == 0);

    CHECK(daemon.Pause(true) == "");
    daemon.client.DisconnectFromCentral();  // taken out: the next time it is lent it is not paused
    CHECK(memory.Get().paused_since == 0);
    CHECK(JobLimits().paused_since == 0);
}

TEST_CASE("A machine taken out keeps its choice, unless its last device was switched off", "[daemon_service]") {
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
    const auto lent = memory.Get().devices;
    REQUIRE(lent.size() == 2);
    daemon.client.DisconnectFromCentral();
    CHECK(memory.Get().devices == lent);
    CHECK_FALSE(memory.Get().takes_part);

    grpc::ClientContext context;
    cyxwiz::daemon::DisconnectFromCentralRequest off;
    cyxwiz::daemon::DisconnectFromCentralResponse response;
    auto* card = off.add_allocations();
    card->set_device_type(cyxwiz::daemon::DEVICE_TYPE_GPU);
    card->set_device_name("Card");
    card->set_vram_allocated_mb(4000);
    REQUIRE(daemon.calls->DisconnectFromCentral(&context, off, &response).ok());
    CHECK(response.success());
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
    REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(10), [&] { return central.offered.load(); }));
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
    DeviceCheck check(std::getenv("ComSpec"), dir.path, [&] { ++results; });
    check.SetSteps({{"/d", "/c", "echo Card: 7 of 23 checks&& ping -n 60 127.0.0.1 >nul"}});
#else
    DeviceCheck check("/bin/sh", dir.path, [&] { ++results; });
    check.SetSteps({{"-c", "echo Card: 7 of 23 checks&& sleep 60"}});
#endif
    daemon.service.SetDeviceCheck(check);
    REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
    daemon.server.StartHeartbeat(60);
    CHECK(Within(std::chrono::seconds(10), [&] { return central.offered.load(); }));

    daemon.reserved_until = static_cast<std::int64_t>(std::time(nullptr)) + 3600;
    CHECK(daemon.CheckDevices().find("This machine is reserved until ") == 0);
    daemon.reserved_until = 0;
    core::JobsOfThisNode().Add(Job("one"));
    CHECK(daemon.CheckDevices() == "A job is on this machine. Check the devices when it has ended.");
    core::JobsOfThisNode().EndedBeforeRun("one", JobPhase::Stopped, "CANCELLED", "");
    CHECK_FALSE(JobLimits().checking_devices);
    CHECK(daemon.CheckDevices(true) == "No device check runs.");

    CHECK(daemon.CheckDevices() == "");
    CHECK(Within(std::chrono::seconds(10), [&] { return !central.offered; }));
    ipc::DaemonStatus status;
    CHECK(Within(std::chrono::seconds(10), [&] {
        return daemon.client.GetStatus(status) && status.node.text.find("Now: Card: 7 of 23 checks") != std::string::npos;
    }));
    CHECK(status.node.state == core::NodeState::Checking);
    CHECK(daemon.CheckDevices(true) == "");
    CHECK(Within(std::chrono::seconds(10), [&] { return !check.Now().running; }));
    CHECK(results == 0);
}

TEST_CASE("The threads of the processor that are lent are a limit", "[daemon_service]") {
    if (!core::CanLimitThreads() || core::ProcessorThreads() < 2) return;
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    auto lent = TheCard();
    lent[1].is_enabled = true;
    lent[1].cpu_cores_allocation = 1;
    REQUIRE(daemon.client.SetAllocations(lent, Token()).success);
    CHECK(core::UsedThreads() == 1);
    lent[1].is_enabled = false;  // the card only: the machine helps it with all it has
    REQUIRE(daemon.client.SetAllocations(lent, "").success);
    CHECK(core::UsedThreads() == core::ProcessorThreads());
}

TEST_CASE("Apply says why a device cannot be lent, and what to do", "[daemon_service]") {
    Checked machine(false);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    CHECK(daemon.client.SetAllocations(TheCard(), Token()).message ==
          "Card has not passed this machine's checks, so no job can train on it. "
          "Check the devices, or do not lend it.");
}

TEST_CASE("A node that ends answers, and changes nothing any more", "[daemon_service]") {
    Checked machine(true);
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:1", memory);
    REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
    const auto before = memory.Get();
    daemon.service.NodeEnds();
    ipc::DaemonStatus status;
    CHECK(daemon.client.GetStatus(status));
    CHECK(daemon.client.SetAllocations(TheCard(), Token()).message == "This node is stopping.");
    CHECK(daemon.client.DisconnectFromCentral().message == "This node is stopping.");
    CHECK(daemon.Pause(true) == "This node is stopping.");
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
            grpc::ClientContext context;
            cyxwiz::daemon::SignInRequest request;
            cyxwiz::daemon::SignInResponse response;
            request.set_email(email);
            request.set_password(password);
            REQUIRE(daemon.calls->SignIn(&context, request, &response).ok());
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
        ipc::DaemonStatus status;
        REQUIRE(daemon.client.GetStatus(status));
        CHECK(status.node.state == core::NodeState::NotSetUp);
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
        ipc::DaemonStatus status;
        REQUIRE(daemon.client.GetStatus(status));
        CHECK_FALSE(status.machine_known);
        CHECK(status.machine_problem.empty());  // nobody signed in, so nobody was asked
        grpc::ClientContext context;
        cyxwiz::daemon::GetStatusResponse whole;
        REQUIRE(daemon.calls->GetStatus(&context, {}, &whole).ok());
        CHECK(whole.machine_name() == "Desk");
        CHECK(whole.accounts_address() == "http://127.0.0.1:" + std::to_string(port) + "/api");
        REQUIRE(daemon.client.SignIn(Token()));
        CHECK(Within(std::chrono::seconds(10), [&] {
            return daemon.client.GetStatus(status) &&
                   status.machine_problem == "The CyxWiz service didn't accept it: Too many machines.";
        }));
        CHECK_FALSE(status.machine_known);
        takes = true;
        CHECK(Within(std::chrono::seconds(10),
                     [&] { return daemon.client.GetStatus(status) && status.machine_known; }));
        CHECK(status.machine_problem.empty());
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
    const auto applied = daemon.client.SetAllocations(TheCard(), Token());
    CHECK(applied.success);
    CHECK_FALSE(applied.connected_to_central);
    ipc::DaemonStatus status;
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.takes_part);
    CHECK(memory.Get().takes_part);

    Central central(port);
    REQUIRE(central.server);
    daemon.server.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(20), [&] { return daemon.client.GetStatus(status) && status.connected_to_central; }));
    CHECK(central.registered == 1);
}

TEST_CASE("The owner has the server asked at once", "[daemon_service]") {
    Checked machine(true);
    int port = 0;
    { port = Central().port; }
    core::NodeMemoryFile memory;
    Daemon daemon("127.0.0.1:" + std::to_string(port), memory);
    CHECK(daemon.AskServer() == "This node is not lent to others, so there is nothing to ask the server.");
    REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
    daemon.server.StartHeartbeat(600);

    Central central(port);
    REQUIRE(central.server);
    CHECK(daemon.AskServer() == "");
    ipc::DaemonStatus status;
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.connected_to_central);  // as soon as the question is answered, not some rounds later
    daemon.service.NodeEnds();
    CHECK(daemon.AskServer() == "This node is stopping.");
}

TEST_CASE("The server's no reaches the owner", "[daemon_service]") {
    Checked machine(true);
    Central central;
    central.refuses = "This node is registered to another account";
    core::NodeMemoryFile memory;
    Daemon daemon(central.Address(), memory);
    const auto applied = daemon.client.SetAllocations(TheCard(), Token());
    CHECK_FALSE(applied.success);
    CHECK(applied.message == "The central server refused this node: This node is registered to another account");
}

TEST_CASE("A device that no longer passes its check keeps the node from going online", "[daemon_service]") {
    Central central;
    core::NodeMemoryFile memory;
    {
        Checked machine(true);
        Daemon daemon(central.Address(), memory);
        REQUIRE(daemon.client.SetAllocations(TheCard(), Token()).success);
    }
    {
        Checked machine(false);  // a new driver, say
        Daemon daemon(central.Address(), memory);
        daemon.service.GoOn();
        daemon.server.StartHeartbeat(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));
        CHECK(central.registered == 1);  // it is not offered with another device instead
        CHECK_FALSE(core::GetLentPaths());
        ipc::DaemonStatus status;
        REQUIRE(daemon.client.GetStatus(status));
        CHECK(status.node.state == core::NodeState::NeedsAttention);
        const auto newer = Token();
        REQUIRE(daemon.client.SignIn(newer));
        CHECK(memory.Get().sign_in == newer);
        CHECK(memory.Get().takes_part);  // its owner never took it out
        CHECK_FALSE(core::LentProblem().empty());  // and no job gets in
        REQUIRE(daemon.client.GetStatus(status));
        CHECK(status.takes_part);  // so that the window offers to take it out
    }
    Checked machine(true);  // checked again: it goes on by itself
    Daemon daemon(central.Address(), memory);
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(10), [&] { return central.registered == 2; }));
}

TEST_CASE("What one account lent is not offered for the next one", "[daemon_service]") {
    Central central;
    core::NodeMemoryFile memory;
    {
        Checked machine(true);
        Daemon daemon(central.Address(), memory);
        REQUIRE(daemon.client.SetAllocations(TheCard(), Token("ada")).success);
    }
    const int ada = central.registered;
    {
        Checked machine(false);
        Daemon daemon(central.Address(), memory);
        daemon.service.GoOn();  // it cannot lend, so ada's node is not in service
        REQUIRE(daemon.client.SignIn(Token("bob")));
        CHECK_FALSE(memory.Get().takes_part);
        ipc::DaemonStatus status;
        REQUIRE(daemon.client.GetStatus(status));
        CHECK_FALSE(status.takes_part);
    }
    Checked machine(true);
    Daemon daemon(central.Address(), memory);
    daemon.service.GoOn();
    daemon.server.StartHeartbeat(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    CHECK(central.registered == ada);  // bob never lent anything
}

TEST_CASE("The window reads the node's jobs", "[daemon_service]") {
    Daemon daemon;
    Trains("lists_ended", 3);
    core::JobsOfThisNode().RunEnded("lists_ended", JobPhase::Failed, "DATA_ERROR", "no such column");
    Trains("lists_running", 2);
    core::JobsOfThisNode().AddRefused(Job("lists_refused"), "REFUSED", "This node takes no jobs.");

    // The list is the process's: the other cases' jobs are in it too
    std::vector<core::NodeJob> jobs;
    const auto list = [&](bool with_ended) {
        const bool answered = daemon.client.ListJobs(jobs, with_ended);
        std::erase_if(jobs, [](const core::NodeJob& job) { return job.id.rfind("lists_", 0) != 0; });
        return answered;
    };
    REQUIRE(list(false));
    REQUIRE(jobs.size() == 1);
    CHECK(jobs[0].id == "lists_running");
    CHECK(jobs[0].phase == JobPhase::Training);
    CHECK(jobs[0].losses.size() == 2);

    REQUIRE(list(true));
    REQUIRE(jobs.size() == 3);
    CHECK(jobs[0].id == "lists_refused");  // the newest first
    CHECK(jobs[0].reason == "This node takes no jobs.");
    CHECK(jobs[2].reason_code == "DATA_ERROR");
    CHECK(jobs[2].losses.empty());  // the list stays small; one job's curve comes with GetJob

    core::NodeJob job;
    REQUIRE(daemon.client.GetJob("lists_ended", job));
    CHECK(job.name == "graph of lists_ended");
    CHECK(job.reason == "no such column");
    CHECK(job.losses == std::vector<float>{1.0f, 0.5f, 1.0f / 3});
    CHECK_FALSE(daemon.client.GetJob("nobody", job));
}

TEST_CASE("The window stops a job", "[daemon_service]") {
    Daemon daemon;
    Trains("stops", 1);
    std::string error;
    CHECK(daemon.client.CancelJob("stops", error));
    CHECK(daemon.stopped == std::vector<std::string>{"stops"});
    CHECK(core::JobsOfThisNode().Find("stops")->phase == JobPhase::Stopped);
    CHECK_FALSE(daemon.client.CancelJob("stops", error));
    CHECK(error.find("does not run on this node") != std::string::npos);
    CHECK_FALSE(daemon.client.CancelJob("nobody", error));
    CHECK(daemon.stopped.size() == 1);
}

TEST_CASE("The window hears each change of a job", "[daemon_service]") {
    Daemon daemon;
    Trains("before", 1);
    core::JobsOfThisNode().RunEnded("before", JobPhase::Finished);
    Trains("live", 1);

    std::mutex mutex;
    std::vector<core::NodeJob> heard;
    daemon.client.StartJobUpdatesStream([&](const core::NodeJob& job) {
        std::lock_guard<std::mutex> lock(mutex);
        heard.push_back(job);
    });
    const auto last = [&](const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = std::find_if(heard.rbegin(), heard.rend(), [&](const core::NodeJob& job) { return job.id == id; });
        return it == heard.rend() ? core::NodeJob{} : *it;
    };
    using std::chrono::seconds;
    CHECK(Within(seconds(10), [&] { return last("live").phase == JobPhase::Training; }));  // what runs already
    core::JobsOfThisNode().Add(Job("comes"));
    CHECK(Within(seconds(10), [&] { return last("comes").id == "comes"; }));
    core::JobsOfThisNode().RunEnded("live", JobPhase::Failed, "OUT_OF_MEMORY", "it needs more");
    CHECK(Within(seconds(10), [&] { return last("live").reason == "it needs more"; }));
    CHECK(last("before").id.empty());  // what ended before is in the list, not news

    const auto start = std::chrono::steady_clock::now();
    daemon.client.StopJobUpdatesStream();
    CHECK(std::chrono::steady_clock::now() - start < seconds(3));
    core::JobsOfThisNode().EndedBeforeRun("comes", JobPhase::Stopped, "CANCELLED", "over");
}

TEST_CASE("The window ends the node, or starts it again", "[daemon_service]") {
    Daemon daemon;
    std::string error;
    CHECK(daemon.client.Restart(error));
    CHECK(daemon.again == 1);
    CHECK(daemon.ended == 0);
    CHECK(daemon.client.Shutdown(true, error));
    CHECK(daemon.ended == 1);

    // An idle client does not hold it up
    const auto start = std::chrono::steady_clock::now();
    daemon.service.Stop();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(4));
}

TEST_CASE("The window changes the node's settings through the node", "[daemon_service][settings]") {
    TempDir dir;
    std::filesystem::create_directories(dir.path);
    const auto file = (dir.path / "server_config.yaml").string();
    std::ofstream(file) << "network:\n  p2p_address: 127.0.0.1:1234\n";
    core::ConfigManager settings;
    REQUIRE(settings.Load(file));
    Daemon daemon("127.0.0.1:1", Daemon::Nothing(), &settings);
    const auto now = [&] {
        grpc::ClientContext context;
        cyxwiz::daemon::GetConfigResponse config;
        REQUIRE(daemon.calls->GetConfig(&context, {}, &config).ok());
        return config;
    };
    const auto saved = [&] {
        core::NodeConfig config;
        REQUIRE(core::ConfigManager::LoadConfig(file, config));
        return config;
    };
    cyxwiz::daemon::SetConfigRequest request;
    request.set_node_name(now().node_name());
    request.set_central_server_address(now().central_server_address());
    request.set_max_concurrent_jobs(3);
    request.set_log_level("info");
    const auto change = [&] {
        grpc::ClientContext context;
        cyxwiz::daemon::SetConfigResponse response;
        REQUIRE(daemon.calls->SetConfig(&context, request, &response).ok());
        CHECK(response.success() == response.error_message().empty());
        return response;
    };
    CHECK_FALSE(now().restart_required());
    CHECK(change().success());
    CHECK_FALSE(now().restart_required());  // the number of jobs counts at once
    CHECK(saved().max_concurrent_jobs == 3);
    CHECK(saved().p2p_address == "127.0.0.1:1234");  // what the window does not show stays

    // A server that cannot be never gets into the file
    request.set_cyxwiz_server("10.0.0.1:8000");
    CHECK(change().error_message().find("can't be used") != std::string::npos);
    request.set_cyxwiz_server("https://cloud.example.com");
    request.set_server_ca_file((dir.path / "no.crt").string());
    CHECK(change().error_message().find("The certificate authority cannot be used: ") == 0);
    std::ofstream(dir.path / "no.crt") << "no certificate";
    CHECK(change().error_message().find("holds no PEM certificate") != std::string::npos);
    request.clear_server_ca_file();
    request.set_http_api_port(70000);
    CHECK(change().error_message() == "A port is a number from 1 to 65535");
    CHECK(saved().cyxwiz_server.empty());

    request.set_http_api_port(8181);
    CHECK(change().restart_required());
    CHECK(saved().cyxwiz_server == "https://cloud.example.com");
    CHECK(now().cyxwiz_server() == "https://cloud.example.com");
    CHECK(now().http_api_port() == 8181);
    CHECK(now().restart_required());  // also for a window that opens later

    // A program from before these settings leaves them as they are
    request.clear_cyxwiz_server();
    request.clear_http_api_port();
    CHECK(change().success());
    CHECK(saved().cyxwiz_server == "https://cloud.example.com");
    CHECK(saved().http_api_port == 8181);
}
