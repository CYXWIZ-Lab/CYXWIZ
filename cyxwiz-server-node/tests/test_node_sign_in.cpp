// A running node whose sign-in ran out goes on after its owner signs in again,
// without a restart. Until 2026-12-26 the refusal was remembered for ever.
#include "node_client.h"
#include "core/jwt_expiry.h"

#include <catch2/catch_test_macros.hpp>
#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>

#include <grpcpp/grpcpp.h>
#include <node.grpc.pb.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

using cyxwiz::servernode::NodeClient;

namespace {

std::string Token(const std::string& account, std::chrono::hours valid_for = std::chrono::hours(24)) {
    static std::atomic<int> serial{0};
    const auto now = std::chrono::system_clock::now();
    return jwt::create<jwt::traits::nlohmann_json>()
        .set_subject(account)
        .set_id(std::to_string(++serial))
        .set_expires_at(now + valid_for)
        .sign(jwt::algorithm::hs256{"a test secret"});
}

// A central server that knows one good token.
class FakeCentral final : public cyxwiz::protocol::NodeService::Service {
public:
    std::string good;
    std::atomic<int> accepted{0};
    std::atomic<int> refused{0};
    std::atomic<bool> other_owner{false};  // the machine belongs to another account
    std::atomic<bool> unknown{false};      // it lost its list of nodes
    // While held, a heartbeat waits before it is answered.
    std::atomic<bool> hold{false};
    std::atomic<bool> waiting{false};

    grpc::Status RegisterNode(grpc::ServerContext*, const cyxwiz::protocol::RegisterNodeRequest* request,
                              cyxwiz::protocol::RegisterNodeResponse* response) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            devices.clear();
            for (const auto& device : request->info().devices()) devices.push_back(device.device_name());
        }
        if (other_owner) return {grpc::StatusCode::PERMISSION_DENIED, "This node is registered to another account"};
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_node_id("node-1");
        return grpc::Status::OK;
    }
    grpc::Status Heartbeat(grpc::ServerContext* context, const cyxwiz::protocol::HeartbeatRequest*,
                           cyxwiz::protocol::HeartbeatResponse* response) override {
        const auto sent = context->client_metadata().find("authorization");
        const std::string token = sent == context->client_metadata().end()
                                      ? "" : std::string(sent->second.data(), sent->second.size());
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ok = token == "Bearer " + good;
        }
        if (unknown) return {grpc::StatusCode::NOT_FOUND, "Node node-1 is not registered"};
        while (hold) {
            waiting = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!ok) {
            ++refused;
            return {grpc::StatusCode::UNAUTHENTICATED, "the sign-in is not valid or has expired"};
        }
        ++accepted;
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_keep_alive(true);
        return grpc::Status::OK;
    }
    std::vector<std::string> Devices() {
        std::lock_guard<std::mutex> lock(mutex_);
        return devices;
    }
    void Accept(const std::string& token) {
        std::lock_guard<std::mutex> lock(mutex_);
        good = token;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> devices;  // of the last registration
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

TEST_CASE("A node goes back online after its owner signs in again", "[sign_in]") {
    RunningCentral central;
    const auto first = Token("ada");
    central.service.Accept(first);
    NodeClient node(central.Address(), "node-1");
    node.SetAuthApiUrl("http://127.0.0.1:1/api");
    REQUIRE(node.SignIn(first));
    REQUIRE(node.RegisterWithAllocations({}));
    REQUIRE(node.StartHeartbeat(1));
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
    CHECK_FALSE(node.NeedsSignIn());

    central.service.Accept("nothing");  // the server refuses the sign-in
    REQUIRE(Within(std::chrono::seconds(5), [&] { return node.NeedsSignIn(); }));

    const auto second = Token("ada");
    central.service.Accept(second);
    REQUIRE(node.SignIn(second));
    CHECK_FALSE(node.NeedsSignIn());
    CHECK(node.IsRegistered());
    const int before = central.service.accepted;
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > before; }));
    CHECK_FALSE(node.NeedsSignIn());
    node.Disconnect();
}

TEST_CASE("A sign-in that ran out is said once and not sent", "[sign_in]") {
    RunningCentral central;
    NodeClient node(central.Address(), "node-1");
    node.SetAuthApiUrl("http://127.0.0.1:1/api");
    node.SetAuthToken(Token("ada", std::chrono::hours(-1)));
    CHECK_FALSE(node.RefreshAuthTokenIfDue());
    CHECK(node.NeedsSignIn());
    REQUIRE(node.RegisterWithAllocations({}));
    REQUIRE(node.StartHeartbeat(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK(central.service.refused == 0);
    CHECK(central.service.accepted == 0);
    node.Disconnect();
}

TEST_CASE("A late refusal of the old sign-in does not undo the new one", "[sign_in]") {
    RunningCentral central;
    NodeClient node(central.Address(), "node-1");
    node.SetAuthToken(Token("ada"));
    REQUIRE(node.RegisterWithAllocations({}));
    central.service.hold = true;
    std::thread beat([&] { node.SendHeartbeat(); });
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.waiting.load(); }));
    REQUIRE(node.SignIn(Token("ada", std::chrono::hours(25))));
    central.service.hold = false;
    beat.join();
    CHECK(central.service.refused == 1);
    CHECK_FALSE(node.NeedsSignIn());
}

TEST_CASE("The sign-in that lasts longer stays", "[sign_in]") {
    NodeClient node("127.0.0.1:1", "node-1");
    const auto renewed = Token("ada", std::chrono::hours(24));
    REQUIRE(node.SignIn(renewed));
    CHECK(node.SignIn(Token("ada", std::chrono::hours(3))));
    CHECK(node.CurrentToken() == renewed);
    const auto later = Token("ada", std::chrono::hours(25));
    CHECK(node.SignIn(later));
    CHECK(node.CurrentToken() == later);
}

TEST_CASE("Another account's sign-in does not take a working node", "[sign_in]") {
    RunningCentral central;
    const auto ada = Token("ada");
    central.service.Accept(ada);
    NodeClient node(central.Address(), "node-1");
    REQUIRE(node.SignIn(ada));
    REQUIRE(node.RegisterWithAllocations({}));

    CHECK_FALSE(node.SignIn(Token("bob")));
    CHECK(node.CurrentToken() == ada);
    CHECK(node.IsRegistered());

    central.service.Accept("nothing");
    CHECK_FALSE(node.SendHeartbeat());
    REQUIRE(node.NeedsSignIn());
    const auto bob = Token("bob");
    CHECK(node.SignIn(bob));  // the node waited for a sign-in: it leaves ada's account
    CHECK_FALSE(node.IsRegistered());
    CHECK(node.CurrentToken() == bob);
}

TEST_CASE("Why the server refused a node reaches its owner", "[sign_in]") {
    std::string refusal;
    {
        RunningCentral central;
        central.service.other_owner = true;
        NodeClient node(central.Address(), "node-1");
        node.SetAuthToken(Token("bob"));
        CHECK_FALSE(node.RegisterWithAllocations({}, &refusal));
        CHECK(refusal == "This node is registered to another account");
        CHECK_FALSE(node.IsRegistered());
        CHECK(node.Link().state == cyxwiz::servernode::core::ServerLink::State::Refused);
        CHECK(node.Link().reason == refusal);
    }
    refusal.clear();
    NodeClient alone("127.0.0.1:1", "node-1");  // nobody answers: no refusal
    CHECK_FALSE(alone.RegisterWithAllocations({}, &refusal));
    CHECK(refusal.empty());
    CHECK(alone.Link().state == cyxwiz::servernode::core::ServerLink::State::NotJoined);
    CHECK(alone.Link().reason == "127.0.0.1 did not answer.");
}

TEST_CASE("The node knows when its server is away, and says it once", "[sign_in]") {
    using Link = cyxwiz::servernode::core::ServerLink::State;
    std::ostringstream log;
    struct Restore {  // also when a check ends the case early
        std::shared_ptr<spdlog::logger> logger = spdlog::default_logger();
        ~Restore() { spdlog::set_default_logger(logger); }
    } restore;
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("test", std::make_shared<spdlog::sinks::ostream_sink_mt>(log)));
    const auto ada = Token("ada");
    int port = 0;
    {
        auto central = std::make_unique<RunningCentral>();
        port = central->port;
        central->service.Accept(ada);
        NodeClient node(central->Address(), "node-1");
        node.SetAuthApiUrl("http://127.0.0.1:1/api");
        CHECK(node.Link().state == Link::NotJoined);
        std::atomic<int> lost{0};
        node.SetConnectionLostCallback([&] { ++lost; });
        node.SetAuthToken(ada);
        REQUIRE(node.RegisterWithAllocations({}));
        CHECK(node.Link().state == Link::Connected);
        CHECK(node.Link().since > 0);
        REQUIRE(node.StartHeartbeat(1));
        REQUIRE(Within(std::chrono::seconds(5), [&] { return central->service.accepted > 1; }));

        central.reset();
        REQUIRE(Within(std::chrono::seconds(8), [&] { return node.Link().state == Link::NotAnswering; }));
        CHECK(node.IsRegistered());  // it goes on by itself
        const auto since = node.Link().since;
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        CHECK(node.Link().since == since);
        CHECK(lost == 1);

        central = std::make_unique<RunningCentral>(port);
        REQUIRE(central->server);
        central->service.Accept(ada);
        CHECK(Within(std::chrono::seconds(20), [&] { return node.Link().state == Link::Connected; }));

        central->service.unknown = true;
        CHECK(Within(std::chrono::seconds(5), [&] { return node.Link().state == Link::Refused; }));
        CHECK(node.Link().reason == "Node node-1 is not registered");
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        node.Disconnect();
        CHECK(node.Link().state == Link::NotJoined);
    }
    const auto count = [text = log.str()](const std::string& words) {
        int found = 0;
        for (auto at = text.find(words); at != std::string::npos; at = text.find(words, at + 1)) ++found;
        return found;
    };
    CHECK(count("does not answer") == 1);
    CHECK(count("answers again") == 1);
    CHECK(count("refused this node: Node node-1 is not registered") == 1);
}

TEST_CASE("A refused sign-in is not hidden by a server that goes away", "[sign_in]") {
    using Link = cyxwiz::servernode::core::ServerLink::State;
    auto central = std::make_unique<RunningCentral>();
    const int port = central->port;
    const auto ada = Token("ada");
    central->service.Accept("nothing");
    NodeClient node(central->Address(), "node-1");
    node.SetAuthApiUrl("http://127.0.0.1:1/api");
    node.SetAuthToken(ada);
    REQUIRE(node.RegisterWithAllocations({}));
    CHECK_FALSE(node.SendHeartbeat());
    CHECK(node.Link().state == Link::SignInNeeded);

    central.reset();
    CHECK_FALSE(node.SendHeartbeat());
    CHECK(node.Link().state == Link::SignInNeeded);
    central = std::make_unique<RunningCentral>(port);
    REQUIRE(central->server);
    central->service.Accept("nothing");
    CHECK(Within(std::chrono::seconds(20), [&] { node.SendHeartbeat(); return central->service.refused > 0; }));
    CHECK(node.Link().state == Link::SignInNeeded);
    REQUIRE(node.RegisterWithAllocations({}));  // the server takes a registration without looking at the sign-in
    CHECK(node.Link().state == Link::SignInNeeded);

    const auto fresh = Token("ada");
    central->service.Accept(fresh);
    REQUIRE(node.SignIn(fresh));
    CHECK(node.SendHeartbeat());
    CHECK(node.Link().state == Link::Connected);
}

TEST_CASE("A new sign-in counts at once", "[sign_in]") {
    using Link = cyxwiz::servernode::core::ServerLink::State;
    RunningCentral central;
    const auto first = Token("ada");
    central.service.Accept(first);
    NodeClient node(central.Address(), "node-1");
    node.SetAuthApiUrl("http://127.0.0.1:1/api");
    node.SetAuthToken(first);
    REQUIRE(node.RegisterWithAllocations({}));
    REQUIRE(node.StartHeartbeat(60));
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.accepted == 1; }));
    central.service.Accept("nothing");
    CHECK_FALSE(node.SendHeartbeat());
    CHECK(node.Link().state == Link::SignInNeeded);

    const auto second = Token("ada");
    central.service.Accept(second);
    REQUIRE(node.SignIn(second));
    CHECK(Within(std::chrono::seconds(5), [&] { return node.Link().state == Link::Connected; }));  // not after a minute
    const auto start = std::chrono::steady_clock::now();
    node.Disconnect();  // and it does not wait for the next one either
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
}

TEST_CASE("Going online twice keeps one heartbeat", "[sign_in]") {
    RunningCentral central;
    const auto ada = Token("ada");
    central.service.Accept(ada);
    NodeClient node(central.Address(), "node-1");
    node.SetAuthToken(ada);
    REQUIRE(node.RegisterWithAllocations({}));
    REQUIRE(node.StartHeartbeat(1));
    CHECK(node.StartHeartbeat(1));  // a second Apply; this ended the daemon before
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
    node.Disconnect();
}

TEST_CASE("A registered node tells the central server what it lends now", "[sign_in]") {
    RunningCentral central;
    const auto token = Token("ada");
    central.service.Accept(token);
    NodeClient node(central.Address(), "node-1");
    REQUIRE(node.SignIn(token));
    cyxwiz::servernode::DeviceAllocation card{};
    card.device_type = 2;
    card.device_name = "Graphics card";
    card.is_enabled = true;
    cyxwiz::servernode::DeviceAllocation processor{};
    processor.device_name = "Processor";
    processor.is_enabled = true;

    REQUIRE(node.RegisterWithAllocations({card, processor}));
    REQUIRE(node.StartHeartbeat(1));
    CHECK(central.service.Devices() == std::vector<std::string>{"Graphics card", "Processor"});
    REQUIRE(node.RegisterWithAllocations({processor}));
    CHECK(central.service.Devices() == std::vector<std::string>{"Processor"});
    const int before = central.service.accepted;
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > before; }));
    node.Disconnect();
}

TEST_CASE("Unreadable tokens have no owner and no end", "[sign_in]") {
    CHECK(cyxwiz::JwtSubject(Token("ada")) == "ada");
    CHECK(cyxwiz::JwtExpiry(Token("ada")) > 0);
    for (const char* bad : {"", "x", "a.b", "a.!!.c", "a.bm90IGpzb24.c", "a.W10.c", "a.eyJleHAiOiJ4Iiwic3ViIjo1fQ.c"}) {
        INFO(bad);
        CHECK(cyxwiz::JwtSubject(bad).empty());
        CHECK(cyxwiz::JwtExpiry(bad) == 0);
    }
}
