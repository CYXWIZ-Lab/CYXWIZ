// A running node whose sign-in ran out goes on after its owner signs in again,
// without a restart. Until 2026-12-26 the refusal was remembered for ever.
#include "node_client.h"
#include "core/jwt_expiry.h"
#include "node_group_state.h"

#include <catch2/catch_test_macros.hpp>
#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>

#include <httplib.h>
#include <nlohmann/json.hpp>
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
namespace core = cyxwiz::servernode::core;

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

// A central server that knows one good token.
class FakeCentral final : public cyxwiz::protocol::NodeService::Service {
public:
    std::string good;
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
        }
        ++registrations;
        if (other_owner) return {grpc::StatusCode::PERMISSION_DENIED, "This node is registered to another account"};
        forgot = false;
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
        response->set_status(cyxwiz::protocol::STATUS_SUCCESS);
        response->set_keep_alive(true);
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
    void Accept(const std::string& token) {
        std::lock_guard<std::mutex> lock(mutex_);
        good = token;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> devices;  // of the last registration
    std::string asked_id;              // and the id it came with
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
    REQUIRE(node.TakePart({}));
    node.StartHeartbeat(1);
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
    REQUIRE(node.TakePart({}));
    node.StartHeartbeat(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK(central.service.refused == 0);
    CHECK(central.service.accepted == 0);
    node.Disconnect();
}

TEST_CASE("A late refusal of the old sign-in does not undo the new one", "[sign_in]") {
    RunningCentral central;
    NodeClient node(central.Address(), "node-1");
    node.SetAuthToken(Token("ada"));
    REQUIRE(node.TakePart({}));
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
    REQUIRE(node.TakePart({}));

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
        CHECK_FALSE(node.TakePart({}, &refusal));
        CHECK(refusal == "This node is registered to another account");
        CHECK_FALSE(node.IsRegistered());
        CHECK(node.Link().state == cyxwiz::servernode::core::ServerLink::State::Refused);
        CHECK(node.Link().reason == refusal);
        CHECK(node.TakesPart());  // it asks again, until its owner takes it out
        // The right account signs in: the node is its own to offer
        CHECK(node.SignIn(Token("ada")));
        CHECK_FALSE(node.TakesPart());
    }
    refusal.clear();
    NodeClient alone("127.0.0.1:1", "node-1");  // nobody answers: no refusal
    CHECK_FALSE(alone.TakePart({}, &refusal));
    CHECK(refusal.empty());
    CHECK(alone.Link().state == cyxwiz::servernode::core::ServerLink::State::NotAnswering);
    CHECK(alone.TakesPart());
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
        REQUIRE(node.TakePart({}));
        CHECK(node.Link().state == Link::Connected);
        CHECK(node.Link().since > 0);
        node.StartHeartbeat(1);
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
    CHECK(count("this node is online") == 2);  // at first, and after the server came back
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
    REQUIRE(node.TakePart({}));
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
    REQUIRE(node.TakePart({}));  // the server takes a registration without looking at the sign-in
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
    REQUIRE(node.TakePart({}));
    node.StartHeartbeat(60);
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
    REQUIRE(node.TakePart({}));
    node.StartHeartbeat(1);
    node.StartHeartbeat(1);  // a second Apply; this ended the daemon before
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
    node.Disconnect();
}

TEST_CASE("A registered node tells the central server what it lends now", "[sign_in]") {
    RunningCentral central;
    const auto token = Token("ada");
    central.service.Accept(token);
    NodeClient node(central.Address(), "node-1");
    REQUIRE(node.SignIn(token));
    const auto card = Card();
    cyxwiz::servernode::DeviceAllocation processor{};
    processor.device_name = "Processor";
    processor.is_enabled = true;

    REQUIRE(node.TakePart({card, processor}));
    node.StartHeartbeat(1);
    CHECK(central.service.Devices() == std::vector<std::string>{"Graphics card", "Processor"});
    REQUIRE(node.TakePart({processor}));
    CHECK(central.service.Devices() == std::vector<std::string>{"Processor"});
    const int before = central.service.accepted;
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > before; }));
    node.Disconnect();
}

TEST_CASE("A node goes online by itself after a restart", "[sign_in]") {
    using Link = core::ServerLink::State;
    RunningCentral central;
    const auto ada = Token("ada");
    central.service.Accept(ada);
    core::NodeMemoryFile memory;
    memory.Load(central.Address());
    {
        NodeClient node(central.Address(), "node_123");
        node.RememberIn(memory);
        REQUIRE(node.SignIn(ada));
        CHECK_FALSE(memory.Get().takes_part);
        REQUIRE(node.TakePart({Card()}));
        CHECK(memory.Get().sign_in == ada);
        CHECK(memory.Get().node_id == "node-1");  // the server's, not its own
        CHECK(memory.Get().takes_part);
    }
    CHECK(memory.Get().takes_part);  // the end of the daemon is no wish of its owner

    NodeClient node(central.Address(), "node_456");
    node.RememberIn(memory);
    CHECK(node.HasAuthToken());
    CHECK_FALSE(node.TakesPart());
    node.OfferDevices({Card()});
    CHECK(node.TakesPart());
    node.StartHeartbeat(1);
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
    CHECK(node.Link().state == Link::Connected);
    CHECK(central.service.AskedId() == "node-1");
    CHECK(central.service.Devices() == std::vector<std::string>{"Graphics card"});

    node.Disconnect();
    CHECK_FALSE(memory.Get().takes_part);
    CHECK(memory.Get().sign_in == ada);  // it stays signed in
}

TEST_CASE("A node that starts before its server joins it later", "[sign_in]") {
    using Link = core::ServerLink::State;
    int port = 0;
    { port = RunningCentral().port; }
    const auto ada = Token("ada");
    NodeClient node("127.0.0.1:" + std::to_string(port), "node-1");
    node.SetAuthToken(ada);
    node.OfferDevices({Card()});
    node.StartHeartbeat(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK(node.Link().state == Link::NotAnswering);

    RunningCentral central(port);
    REQUIRE(central.server);
    central.service.Accept(ada);
    CHECK(Within(std::chrono::seconds(20), [&] { return central.service.accepted > 0; }));
    CHECK(node.Link().state == Link::Connected);
}

TEST_CASE("A server that lost its list of nodes gets this one again", "[sign_in]") {
    using Link = core::ServerLink::State;
    RunningCentral central;
    const auto ada = Token("ada");
    central.service.Accept(ada);
    NodeClient node(central.Address(), "node-1");
    node.SetAuthToken(ada);
    REQUIRE(node.TakePart({Card()}));
    node.StartHeartbeat(1);
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
    CHECK(central.service.registrations == 1);
    central.service.forgot = true;
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.registrations == 2; }));
    CHECK(central.service.Devices() == std::vector<std::string>{"Graphics card"});
    CHECK(Within(std::chrono::seconds(5), [&] { return node.Link().state == Link::Connected; }));
}

TEST_CASE("A server that says no is not asked every few seconds", "[sign_in]") {
    RunningCentral central;
    central.service.other_owner = true;
    NodeClient node(central.Address(), "node-1");
    node.SetAuthToken(Token("bob"));
    node.OfferDevices({Card()});
    node.StartHeartbeat(1);
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.registrations == 1; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    CHECK(central.service.registrations == 1);
    central.service.other_owner = false;
    node.OfferDevices({Card()});  // its owner applies again: at once
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.registrations == 2; }));
}

TEST_CASE("A sign-in the server refuses is not sent every few seconds", "[sign_in]") {
    RunningCentral central;
    central.service.Accept("nothing");
    NodeClient node(central.Address(), "node-1");
    node.SetAuthApiUrl("http://127.0.0.1:1/api");
    node.SetAuthToken(Token("ada"));
    node.OfferDevices({Card()});
    node.StartHeartbeat(1);
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.refused == 1; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    CHECK(central.service.refused == 1);
    const auto fresh = Token("ada");
    central.service.Accept(fresh);
    REQUIRE(node.SignIn(fresh));  // at once, not at the end of that minute
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
}

TEST_CASE("Signing out takes the node out and forgets the sign-in", "[sign_in]") {
    using Link = core::ServerLink::State;
    RunningCentral central;
    const auto ada = Token("ada");
    central.service.Accept(ada);
    core::NodeMemoryFile memory;
    memory.Load(central.Address());
    NodeClient node(central.Address(), "node-1");
    node.RememberIn(memory);
    REQUIRE(node.SignIn(ada));
    REQUIRE(node.TakePart({Card()}));
    node.StartHeartbeat(1);
    REQUIRE(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));

    CHECK(node.SignOut());
    const int before = central.service.accepted + central.service.refused;
    CHECK_FALSE(node.HasAuthToken());
    CHECK_FALSE(node.TakesPart());
    CHECK(node.Link().state == Link::NotJoined);
    CHECK(memory.Get().sign_in.empty());
    CHECK_FALSE(memory.Get().takes_part);
    CHECK(memory.Get().node_id == "node-1");  // the same machine for the next sign-in
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK(central.service.accepted + central.service.refused == before);

    const auto bob = Token("bob");
    central.service.Accept(bob);
    CHECK(node.SignIn(bob));
    CHECK_FALSE(node.TakesPart());  // whoever signs in next says anew what is lent
    CHECK(memory.Get().sign_in == bob);
}

TEST_CASE("The sign-in is renewed in the second half of its life, and kept", "[sign_in]") {
    using std::chrono::hours;
    const auto fresh = Token("ada");
    std::atomic<int> asked{0};
    httplib::Server api;
    api.Post("/api/auth/refresh", [&](const httplib::Request&, httplib::Response& response) {
        ++asked;
        response.set_content(nlohmann::json{{"token", fresh}}.dump(), "application/json");
    });
    const int port = api.bind_to_any_port("127.0.0.1");
    std::thread serves([&] { api.listen_after_bind(); });
    api.wait_until_ready();
    core::NodeMemoryFile memory;
    NodeClient node("127.0.0.1:1", "node-1");
    node.RememberIn(memory);
    node.SetAuthApiUrl("http://127.0.0.1:" + std::to_string(port) + "/api");

    const auto young = Token("ada", hours(13), hours(11));
    node.SetAuthToken(young);
    CHECK(node.RefreshAuthTokenIfDue());
    CHECK(asked == 0);
    CHECK(node.CurrentToken() == young);

    node.SetAuthToken(Token("ada", hours(11), hours(13)));
    node.StartHeartbeat(1);  // also of a node that takes no part
    CHECK(Within(std::chrono::seconds(5), [&] { return memory.Get().sign_in == fresh; }));
    CHECK(node.CurrentToken() == fresh);
    CHECK(asked == 1);
    node.StopHeartbeat();
    api.stop();
    serves.join();

    // Nobody renews it now: no hurry while it counts for hours
    const auto old = Token("ada", hours(11), hours(13));
    node.SetAuthToken(old);
    CHECK(node.RefreshAuthTokenIfDue());
    const auto start = std::chrono::steady_clock::now();
    CHECK(node.RefreshAuthTokenIfDue());  // not asked again already
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(200));
    CHECK(node.CurrentToken() == old);
}

TEST_CASE("A node in a training group is not offered meanwhile", "[sign_in]") {
    RunningCentral central;
    const auto ada = Token("ada");
    central.service.Accept(ada);
    struct Group {
        Group() { cyxwiz::servernode::NodeInGroup() = true; }
        ~Group() { cyxwiz::servernode::NodeInGroup() = false; }
    };
    NodeClient node(central.Address(), "node-1");
    node.SetAuthToken(ada);
    {
        Group group;
        node.OfferDevices({Card()});
        node.StartHeartbeat(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        CHECK(central.service.registrations == 0);
        std::string refusal;
        CHECK_FALSE(node.TakePart({Card()}, &refusal));  // its owner applies again meanwhile
        CHECK(refusal.empty());
        CHECK(central.service.registrations == 0);
        CHECK(node.TakesPart());
    }
    CHECK(Within(std::chrono::seconds(5), [&] { return central.service.accepted > 0; }));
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
