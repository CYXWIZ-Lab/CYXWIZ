// TOFIX254 B9. Real streaming RPCs over a socket-free in-process channel; the
// connection retries wait on a client channel nobody answers, because an
// in-process channel has no connection to wait for and gRPC aborts.
#include "network/datastream_client.h"
#include "network/p2p_client.h"
#include "network/reservation_client.h"

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef STATUS_SUCCESS
#undef STATUS_SUCCESS
#endif

namespace network {
struct NetworkWorkerTestAccess {
    static void Attach(P2PClient& client, const std::shared_ptr<grpc::Channel>& channel) {
        client.channel_ = channel;
        client.stub_ = cyxwiz::protocol::JobExecutionService::NewStub(channel);
        client.connected_ = true;
    }
    static bool Joined(const P2PClient& client) { return !client.streaming_thread_.joinable(); }
    static void Attach(DataStreamClient& client, const std::shared_ptr<grpc::Channel>& channel) {
        client.channel_ = channel;
        client.stub_ = cyxcloud::datastream::DataStreamService::NewStub(channel);
        client.connected_ = true;
    }
    static bool Joined(const DataStreamClient& client) { return !client.streaming_thread_.joinable(); }

    // Reproduce both disconnected worker states without a network timeout.
    static void SeedConnect(ReservationClient& client, bool pending) {
        client.cancel_connect_ = false;
        client.connect_thread_ = std::thread([&client, pending] {
            if (!pending) return;
            while (!client.cancel_connect_) std::this_thread::yield();
            client.connected_ = true;  // Success racing with cancellation.
        });
    }
    static void Retry(ReservationClient& client) {
        client.BeginConnect("nobody", grpc::CreateChannel("127.0.0.1:1", grpc::InsecureChannelCredentials()));
    }
    static void Attach(ReservationClient& client, const std::shared_ptr<grpc::Channel>& channel) {
        client.channel_ = channel;
        client.stub_ = cyxwiz::protocol::JobReservationService::NewStub(channel);
        client.connected_ = true;
    }
    static bool Joined(const ReservationClient& client) {
        return !client.connect_thread_.joinable() && !client.async_reserve_thread_.joinable() &&
               !client.heartbeat_thread_.joinable();
    }
};
}  // namespace network

namespace {
using namespace std::chrono_literals;
using Access = network::NetworkWorkerTestAccess;
namespace protocol = cyxwiz::protocol;
namespace data = cyxcloud::datastream;

void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Predicate>
void Await(Predicate ready, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!ready()) {
        Check(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::sleep_for(1ms);
    }
}

class TrainingService final : public protocol::JobExecutionService::Service {
public:
    grpc::Status StreamTrainingMetrics(
        grpc::ServerContext* context,
        grpc::ServerReaderWriter<protocol::TrainingUpdate, protocol::TrainingCommand>* stream) override {
        const auto& metadata = context->client_metadata();
        const auto job = metadata.find("x-job-id");
        if (job == metadata.end()) return {grpc::StatusCode::INVALID_ARGUMENT, "missing job"};
        const std::string id(job->second.data(), job->second.size());
        if (const auto ticket = metadata.find("authorization"); ticket != metadata.end()) {
            std::lock_guard<std::mutex> lock(ticket_mutex);
            last_ticket.assign(ticket->second.data(), ticket->second.size());
        }
        if (id == "eof") return grpc::Status::OK;
        protocol::TrainingUpdate update;
        update.set_job_id(id);
        if (id == "fatal") update.mutable_error()->set_recoverable(false);
        if (id == "refused") update.mutable_error()->set_recoverable(true);
        if (id == "callback") update.mutable_progress()->set_current_epoch(1);
        if (id != "block") stream->Write(update);
        // A fatal update and a callback stop must both unblock the peer.
        protocol::TrainingCommand command;
        while (stream->Read(&command)) {}
        return grpc::Status::OK;
    }
    std::string LastTicket() {
        std::lock_guard<std::mutex> lock(ticket_mutex);
        return last_ticket;
    }

private:
    std::mutex ticket_mutex;
    std::string last_ticket;
};

// A longer reservation comes with a new ticket: the calls after it carry that one.
void TestExtension(const std::shared_ptr<grpc::Channel>& channel, TrainingService& node) {
    network::P2PClient client;
    Access::Attach(client, channel);
    Check(client.StartTrainingStream("block"), "training stream start");
    // The stream opens in a thread of its own
    Await([&] { return client.SendReservationExtension("longer"); }, "the extension reaches the node");
    client.StopTrainingStream();
    Check(client.StartTrainingStream("eof"), "the next stream starts");
    Await([&] { return !client.IsStreaming(); }, "the next stream ends");
    Check(node.LastTicket() == "Bearer longer", "the next call carries the new ticket");
}

void TestTraining(const std::shared_ptr<grpc::Channel>& channel) {
    for (const std::string id : {"eof", "fatal"}) {
        std::atomic<bool> fatal{false};
        network::P2PClient client;
        Access::Attach(client, channel);
        client.SetErrorCallback([&](const std::string&, bool value) { fatal = value; });
        Check(client.StartTrainingStream(id), "training stream start");
        Await([&] { return !client.IsStreaming(); }, "training stream terminal state");
        Check(fatal == (id == "fatal"), "training terminal status");
        // Destroy immediately after EOF or fatal completion, without explicit stop.
    }

    {
        // A job that failed or was refused leaves the reservation open for another
        network::P2PClient client;
        Access::Attach(client, channel);
        Check(client.StartTrainingStream("refused"), "training stream start");
        Await([&] { return client.IsWaitingForNewJob(); }, "a refused job must leave room for the next one");
        Check(client.IsStreaming(), "a refused job must not end the stream");
    }

    std::atomic<bool> stopped{false};
    network::P2PClient client;
    Access::Attach(client, channel);
    client.SetProgressCallback([&](const auto&) {
        client.StopTrainingStream();
        stopped = true;
    });
    Check(client.StartTrainingStream("callback"), "training callback start");
    Await([&] { return stopped.load(); }, "training callback self-stop");
    for (int i = 0; i < 4; ++i) {
        Check(client.StartTrainingStream("block"), "training restart");
        client.StopTrainingStream();
        Check(Access::Joined(client), "training stop must join");
    }
}

grpc::Status WaitForCancellation(grpc::ServerContext* context, std::atomic<bool>& timed_out) {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!context->IsCancelled() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    if (!context->IsCancelled()) timed_out = true;
    return grpc::Status::CANCELLED;
}

class BatchService final : public data::DataStreamService::Service {
public:
    grpc::Status StreamBatches(grpc::ServerContext* context,
                               const data::StreamBatchesRequest* request,
                               grpc::ServerWriter<data::BatchResponse>* writer) override {
        if (request->dataset_id() == "eof") return grpc::Status::OK;
        if (request->dataset_id() == "error") return {grpc::StatusCode::UNAVAILABLE, "offline"};
        if (request->dataset_id() == "callback") {
            data::BatchResponse batch;
            batch.set_total_batches(2);
            writer->Write(batch);
        }
        return WaitForCancellation(context, timed_out);
    }
    std::atomic<bool> timed_out{false};
};

void TestBatches(const std::shared_ptr<grpc::Channel>& channel) {
    std::atomic<bool> complete{false}, failed{false}, stopped{false}, unexpected{false};
    const auto on_cancelled = [&](const auto&) { unexpected = true; };
    network::DataStreamClient client;
    Access::Attach(client, channel);
    Check(client.StartStreaming("eof", 1, nullptr, nullptr, [&](auto) { complete = true; }),
          "batch stream start");
    Await([&] { return complete.load(); }, "batch stream EOF");
    Check(client.StartStreaming("error", 1, nullptr, [&](const auto&) { failed = true; }),
          "retry after EOF");
    Await([&] { return failed.load(); }, "batch stream error");
    Check(client.StartStreaming("callback", 1, [&](const auto&) {
        client.StopStreaming();
        stopped = true;
    }, on_cancelled, on_cancelled), "retry after error");
    Await([&] { return stopped.load(); }, "batch callback self-stop");
    for (int i = 0; i < 4; ++i) {
        Check(client.StartStreaming("block", 1, nullptr, on_cancelled, on_cancelled),
              "batch stream restart");
        client.StopStreaming();
        Check(!unexpected, "cancelled batch must not signal completion or error");
        Check(Access::Joined(client) && !client.IsStreaming(), "batch stream stop must join");
    }
}

void TestReservations() {
    for (bool pending : {false, true}) {
        network::ReservationClient client;
        Access::SeedConnect(client, pending);
        Access::Retry(client);
        Access::Retry(client);
        client.Disconnect();
        Check(Access::Joined(client) && !client.IsConnected(), "disconnect after reservation retries");
    }
    network::ReservationClient client;
    Access::SeedConnect(client, true);
    client.Disconnect();
    Check(Access::Joined(client) && !client.IsConnected(), "late connect cannot undo disconnect");
}

class ReservationService final : public protocol::JobReservationService::Service {
public:
    grpc::Status ReserveNode(grpc::ServerContext* context, const protocol::ReserveNodeRequest* request,
                             protocol::ReserveNodeResponse* response) override {
        if (request->node_id() == "pending") {
            reserving = true;
            return WaitForCancellation(context, timed_out);
        }
        response->set_status(protocol::STATUS_SUCCESS);
        response->set_reservation_id("ready");
        response->set_job_id("job");
        return grpc::Status::OK;
    }

    grpc::Status EngineHeartbeat(grpc::ServerContext* context,
                                 const protocol::EngineHeartbeatRequest* request,
                                 protocol::EngineHeartbeatResponse* response) override {
        if (request->reservation_id() == "blocked") {
            heartbeat = true;
            return WaitForCancellation(context, timed_out);
        }
        response->set_status(protocol::STATUS_SUCCESS);
        return grpc::Status::OK;
    }

    std::atomic<bool> reserving{false}, heartbeat{false}, timed_out{false};
};

void TestReservationShutdown(const std::shared_ptr<grpc::Channel>& channel, ReservationService& service) {
    std::atomic<bool> delivered{false}, started{false}, stopped{false};
    network::ReservationClient client;
    Access::Attach(client, channel);
    client.ReserveNodeAsync("pending", 1, {}, [&](bool, const auto&, const auto&) { delivered = true; });
    Await([&] { return service.reserving.load(); }, "pending reservation RPC");
    client.Disconnect();
    Check(Access::Joined(client) && !delivered, "disconnect cancels reservation without late callbacks");

    Access::Attach(client, channel);
    client.SetHeartbeatCallback([&](const auto&) {
        client.StopHeartbeat();
        stopped = true;
    });
    client.ReserveNodeAsync("ready", 1, {}, [&](bool ok, const auto& info, const auto&) {
        if (ok) {
            client.StartHeartbeat(info.reservation_id, info.job_id);
            started = true;
        }
    });
    Await([&] { return started && stopped; }, "heartbeat callback self-stop");
    client.StartHeartbeat("blocked", "job");
    Await([&] { return service.heartbeat.load(); }, "heartbeat retry reached the peer");
    client.Disconnect();
    Check(Access::Joined(client) && !client.IsHeartbeatActive(), "disconnect joins active heartbeat");
}
}  // namespace

int main() {
    try {
        TrainingService training;
        BatchService batches;
        ReservationService reservations;
        grpc::ServerBuilder builder;
        builder.RegisterService(&training);
        builder.RegisterService(&batches);
        builder.RegisterService(&reservations);
        auto server = builder.BuildAndStart();
        Check(server != nullptr, "in-process server startup");
        auto channel = server->InProcessChannel(grpc::ChannelArguments{});
        TestTraining(channel);
        TestExtension(channel, training);
        TestBatches(channel);
        TestReservations();
        TestReservationShutdown(channel, reservations);
        server->Shutdown();
        Check(!batches.timed_out, "stopped batch RPC must cancel before the peer times out");
        Check(!reservations.timed_out, "reservation and heartbeat must cancel before the peer times out");
        std::cout << "Network worker lifecycle checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
