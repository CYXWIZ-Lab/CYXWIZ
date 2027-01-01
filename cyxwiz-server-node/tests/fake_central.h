// fake_central.h - a sign-in and a central server for the tests of the node
#pragma once

#include "core/jwt_expiry.h"
#include "node_client.h"

#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>

#include <grpcpp/grpcpp.h>
#include <node.grpc.pb.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

std::string Token(const std::string& account, std::chrono::hours valid_for = std::chrono::hours(24),
                  std::chrono::hours age = std::chrono::hours(0)) {
    static std::atomic<int> serial{0};
    const auto now = std::chrono::system_clock::now();
    return jwt::create<jwt::traits::nlohmann_json>()
        .set_subject(account)
        .set_id(std::to_string(++serial))
        .set_issued_at(now - age)
        .set_expires_at(now + valid_for)
        .sign(jwt::algorithm::hs256{"a test secret"});
}

cyxwiz::servernode::DeviceAllocation Card() {
    cyxwiz::servernode::DeviceAllocation card{};
    card.device_type = 2;
    card.device_name = "Graphics card";
    card.is_enabled = true;
    return card;
}

// A central server that knows one good token, or takes every one that has not run out.
class FakeCentral final : public cyxwiz::protocol::NodeService::Service {
public:
    std::string good;
    std::atomic<bool> takes_every_token{false};
    std::atomic<bool> offered{false};  // what the node said last: it takes jobs
    std::atomic<bool> registered_offered{false};  // the same, when it registered last
    std::atomic<int> accepted{0};
    std::atomic<int> refused{0};
    std::atomic<bool> other_owner{false};  // the machine belongs to another account
    std::atomic<bool> unknown{false};      // it knows no node, whatever registers
    std::atomic<bool> forgot{false};       // it lost its list of nodes
    std::atomic<int> registrations{0};
    // While held, a heartbeat waits before it is answered.
    std::atomic<bool> hold{false};
    std::atomic<bool> waiting{false};

    grpc::Status RegisterNode(grpc::ServerContext*, const cyxwiz::protocol::RegisterNodeRequest* request,
                              cyxwiz::protocol::RegisterNodeResponse* response) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            devices.clear();
            for (const auto& device : request->info().devices()) devices.push_back(device.device_name());
            asked_id = request->info().node_id();
            name = request->info().name();
            address = request->info().ip_address();
        }
        ++registrations;
        registered_offered = request->info().is_online();
        offered = registered_offered.load();
        if (other_owner) return {grpc::StatusCode::PERMISSION_DENIED, "This node is registered to another account"};
        forgot = false;
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_node_id("node-1");
        for (const auto& key : TicketKeys()) response->add_ticket_keys(key);
        return grpc::Status::OK;
    }
    grpc::Status Heartbeat(grpc::ServerContext* context, const cyxwiz::protocol::HeartbeatRequest* request,
                           cyxwiz::protocol::HeartbeatResponse* response) override {
        const auto sent = context->client_metadata().find("authorization");
        const std::string token = sent == context->client_metadata().end()
                                      ? "" : std::string(sent->second.data(), sent->second.size());
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ok = token == "Bearer " + good;
        }
        if (takes_every_token) {
            ok = cyxwiz::JwtExpiry(token.substr(std::min<size_t>(7, token.size()))) > static_cast<long long>(std::time(nullptr));
        }
        if (unknown || forgot) return {grpc::StatusCode::NOT_FOUND, "Node node-1 is not registered"};
        while (hold) {
            waiting = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!ok) {
            ++refused;
            return {grpc::StatusCode::UNAUTHENTICATED, "the sign-in is not valid or has expired"};
        }
        ++accepted;
        offered = request->current_status().is_online();
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_keep_alive(true);
        for (const auto& key : TicketKeys()) response->add_ticket_keys(key);
        return grpc::Status::OK;
    }
    std::vector<std::string> Devices() {
        std::lock_guard<std::mutex> lock(mutex_);
        return devices;
    }
    std::string AskedId() {
        std::lock_guard<std::mutex> lock(mutex_);
        return asked_id;
    }
    std::string Name() {
        std::lock_guard<std::mutex> lock(mutex_);
        return name;
    }
    std::string MachineAddress() {
        std::lock_guard<std::mutex> lock(mutex_);
        return address;
    }
    std::vector<std::string> TicketKeys() {
        std::lock_guard<std::mutex> lock(mutex_);
        return ticket_keys;
    }
    void SignWith(std::vector<std::string> keys) {
        std::lock_guard<std::mutex> lock(mutex_);
        ticket_keys = std::move(keys);
    }
    void Accept(const std::string& token) {
        std::lock_guard<std::mutex> lock(mutex_);
        good = token;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> devices;  // of the last registration
    std::string asked_id;              // and the id it came with
    std::vector<std::string> ticket_keys{"the key"};
    std::string name = "none yet";
    std::string address;
};

struct RunningCentral {
    FakeCentral service;
    int port = 0;
    std::unique_ptr<grpc::Server> server;
    explicit RunningCentral(int on_port = 0) {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:" + std::to_string(on_port), grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&service);
        server = builder.BuildAndStart();
    }
    ~RunningCentral() {
        service.hold = false;
        server->Shutdown(std::chrono::system_clock::now());
    }
    std::string Address() const { return "127.0.0.1:" + std::to_string(port); }
};

template <class Condition>
bool Within(std::chrono::seconds limit, Condition condition) {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < until) {
        if (condition()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return condition();
}

}  // namespace
