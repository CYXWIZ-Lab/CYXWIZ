// The daemon's own answers to the window, the terminal and the commands, asked
// through the client they use: how it is doing, its jobs, a stop, a restart.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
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

#include "core/lent_devices.h"
#include "core/node_jobs.h"
#include "core/node_memory.h"
#include "core/route_qualification_snapshot.h"
#include "ipc/daemon_client.h"
#include "ipc/daemon_service.h"
#include "node_client.h"

#include <grpcpp/grpcpp.h>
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

    explicit Daemon(const std::string& central = "127.0.0.1:1", core::NodeMemoryFile& remembers = Nothing())
        : memory(remembers), server(central, "node"), service("node", [this](const std::string& id) {
              const auto job = core::JobsOfThisNode().Find(id);
              if (!job || core::HasEnded(job->phase)) return false;
              stopped.push_back(id);
              core::JobsOfThisNode().RunEnded(id, JobPhase::Stopped, "CANCELLED", "It was stopped on this node.");
              return true;
          }, [this] { return reserved_until; }, nullptr, &server, remembers, nullptr, nullptr) {
        memory.Load(central);
        server.RememberIn(memory);
        service.SetEndDaemon([this](bool start_again) { ++(start_again ? again : ended); });
        std::string address;
        for (int port = 47150; port < 47200; ++port) {
            address = "127.0.0.1:" + std::to_string(port);
            if (service.Start(address)) break;
        }
        REQUIRE(client.Connect(address));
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
    }
};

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
    std::string refuses;  // set before anybody asks
    grpc::Status RegisterNode(grpc::ServerContext*, const cyxwiz::protocol::RegisterNodeRequest*,
                              cyxwiz::protocol::RegisterNodeResponse* response) override {
        if (!refuses.empty()) return {grpc::StatusCode::PERMISSION_DENIED, refuses};
        ++registered;
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_node_id("node");
        return grpc::Status::OK;
    }
    grpc::Status Heartbeat(grpc::ServerContext*, const cyxwiz::protocol::HeartbeatRequest*,
                           cyxwiz::protocol::HeartbeatResponse* response) override {
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_keep_alive(true);
        return grpc::Status::OK;
    }
    std::string Address() const { return "127.0.0.1:" + std::to_string(port); }
};

// A machine whose processor passed its check, and its card if `card` says so
struct Checked {
    explicit Checked(bool card) {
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

TEST_CASE("A node takes part also while its server is away", "[daemon_service]") {
    Central central;
    Daemon daemon("127.0.0.1:" + std::to_string(central.port));
    ipc::DaemonStatus status;
    REQUIRE(daemon.client.GetStatus(status));
    CHECK_FALSE(status.takes_part);

    daemon.server.SetAuthToken("a sign-in");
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
        std::vector<ipc::DeviceAllocationInfo> lent;
        CHECK(daemon.client.GetAllocations(lent));
        CHECK(lent.empty());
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
    CHECK(core::GetLentPaths()->front().memory_share == 0.5);

    std::vector<ipc::DeviceAllocationInfo> lent;
    REQUIRE(daemon.client.GetAllocations(lent));
    REQUIRE(lent.size() == 2);
    CHECK(lent[0].device_name == "Card");
    CHECK(lent[0].is_enabled);
    CHECK(lent[0].vram_allocation_mb == 4000);
    CHECK(lent[0].priority == ipc::AllocPriority::High);
    CHECK(lent[1].device_type == ipc::AllocDeviceType::Cpu);
    CHECK_FALSE(lent[1].is_enabled);
    CHECK(lent[1].cpu_cores_allocation == 6);

    // The sign-in is the node's now: the next choice comes without one
    CHECK(daemon.client.SetAllocations(TheCard(), "").success);
    CHECK(daemon.client.SignOut());
    REQUIRE(daemon.client.GetStatus(status));
    CHECK(status.node.state == core::NodeState::SignedOut);
    CHECK_FALSE(status.takes_part);
    CHECK(memory.Get().sign_in.empty());
    CHECK(memory.Get().devices.size() == 2);  // still chosen for the next sign-in
    CHECK(on_disk().find(token) == std::string::npos);
    CHECK(on_disk().find("Card") != std::string::npos);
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
