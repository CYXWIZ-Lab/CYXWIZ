// The daemon's own answers to the window, the terminal and the commands, asked
// through the client they use: how it is doing, its jobs, a stop, a restart.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/node_jobs.h"
#include "ipc/daemon_client.h"
#include "ipc/daemon_service.h"
#include "node_client.h"

#include <grpcpp/grpcpp.h>
#include <node.grpc.pb.h>

// daemon_main.cpp has the real one
std::function<void(const std::string&, const std::string&)> g_save_node_id_callback;

using namespace cyxwiz::servernode;
using core::JobPhase;

namespace {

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
    NodeClient server;  // the central server, as the daemon knows it
    std::int64_t reserved_until = 0;
    std::vector<std::string> stopped;
    int ended = 0, again = 0;
    ipc::DaemonServiceImpl service;
    ipc::DaemonClient client;

    explicit Daemon(const std::string& central = "127.0.0.1:1")
        : server(central, "node"), service("node", [this](const std::string& id) {
              const auto job = core::JobsOfThisNode().Find(id);
              if (!job || core::HasEnded(job->phase)) return false;
              stopped.push_back(id);
              core::JobsOfThisNode().RunEnded(id, JobPhase::Stopped, "CANCELLED", "It was stopped on this node.");
              return true;
          }, [this] { return reserved_until; }, nullptr, &server, nullptr, nullptr, nullptr) {
        service.SetEndDaemon([this](bool start_again) { ++(start_again ? again : ended); });
        std::string address;
        for (int port = 47150; port < 47200; ++port) {
            address = "127.0.0.1:" + std::to_string(port);
            if (service.Start(address)) break;
        }
        REQUIRE(client.Connect(address));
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
    Central() {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
    }
    grpc::Status RegisterNode(grpc::ServerContext*, const cyxwiz::protocol::RegisterNodeRequest*,
                              cyxwiz::protocol::RegisterNodeResponse* response) override {
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_node_id("node");
        return grpc::Status::OK;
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
    REQUIRE(daemon.server.RegisterWithAllocations({}));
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
