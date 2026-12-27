// This machine in its owner's account: it registers there once, renews its
// sign-in with its own key, and is signed out when its owner removes it.
#include "fake_central.h"
#include "core/jwt_expiry.h"
#include "core/node_memory.h"
#include "job_limits.h"
#include "machine_account.h"
#include "node_client.h"

#include <catch2/catch_test_macros.hpp>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using cyxwiz::servernode::MachineAccount;
using cyxwiz::servernode::NodeClient;
namespace core = cyxwiz::servernode::core;
namespace fs = std::filesystem;
using Link = core::ServerLink::State;
using std::chrono::hours;
using std::chrono::milliseconds;
using std::chrono::seconds;

namespace {

// The accounts service, as far as a machine sees it.
class FakeAccounts {
public:
    struct Machine {
        std::string owner, key;
        nlohmann::json described;
        bool online = false;
        std::string version;
    };

    FakeAccounts() { Open(); }
    ~FakeAccounts() { Close(); }

    // Nobody answers on its port between the two
    void Close() {
        held = false;
        if (!server_) return;
        server_->stop();
        serves_.join();
        server_.reset();
    }
    void Open() {
        server_ = std::make_unique<httplib::Server>();
        Answer();
        if (port_ == 0) {
            port_ = server_->bind_to_any_port("127.0.0.1");
        } else {
            REQUIRE(server_->bind_to_port("127.0.0.1", port_));
        }
        serves_ = std::thread([this] { server_->listen_after_bind(); });
        server_->wait_until_ready();
    }
    std::string Url() const { return "http://127.0.0.1:" + std::to_string(port_) + "/api"; }

    std::map<std::string, Machine> Machines() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return machines_;
    }
    // Such a sign-in ends with the machine; the owner's own does not
    bool GaveForKey(const std::string& token) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return given_for_key_.contains(token);
    }
    // Its owner removes it on the website
    void Remove(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex_);
        machines_.erase(id);
    }
    // The central server's id of it belongs to someone else's machine
    void Add(const std::string& id, Machine machine) {
        std::lock_guard<std::mutex> lock(mutex_);
        machines_[id] = std::move(machine);
    }

    std::atomic<int> calls{0};
    std::atomic<int> registered{0}, renewed_by_key{0}, renewed_by_token{0}, updated{0}, beats{0};
    std::atomic<bool> held{false};         // a registration waits before it is answered
    std::atomic<bool> loses_answer{false};  // the next registration, or change of id, counts but breaks its connection
    std::atomic<bool> suspended{false};    // the account
    std::atomic<bool> walled{false};       // something before the service refuses everyone

private:
    static void Refuse(httplib::Response& response, int status, const std::string& words) {
        response.status = status;
        response.set_content(nlohmann::json{{"error", words}}.dump(), "application/json");
    }
    static void Say(httplib::Response& response, const nlohmann::json& json) {
        response.set_content(json.dump(), "application/json");
    }
    static std::string Owner(const httplib::Request& request) {
        const auto token = request.get_header_value("Authorization").substr(7);
        return cyxwiz::JwtExpiry(token) > std::time(nullptr) ? cyxwiz::JwtSubject(token) : "";
    }
    // With mutex_ held; the machine of this id, when the key is its own
    std::map<std::string, Machine>::iterator Of(const std::string& id, const nlohmann::json& body) {
        const auto found = machines_.find(id);
        return found != machines_.end() && found->second.key == body.at("api_key").get<std::string>() ? found : machines_.end();
    }

    void Answer() {
        server_->set_pre_routing_handler([this](const httplib::Request&, httplib::Response& response) {
            ++calls;
            if (!walled) return httplib::Server::HandlerResponse::Unhandled;
            response.status = 403;
            if (calls % 2) {
                response.set_content("<html>Checking your browser</html>", "text/html");
            } else {
                response.set_content(R"({"message": "Forbidden"})", "application/json");  // as gateways say it
            }
            return httplib::Server::HandlerResponse::Handled;
        });
        server_->Post("/api/machines/register", [this](const httplib::Request& request, httplib::Response& response) {
            const auto owner = Owner(request);
            if (owner.empty()) return Refuse(response, 401, "Invalid or expired token");
            while (held) std::this_thread::sleep_for(milliseconds(5));
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            ++registered;
            std::string id = body.at("node_id");
            if (machines_.contains(id) && machines_[id].owner != owner) id = "machine-" + std::to_string(registered);
            machines_[id] = {owner, "key-" + std::to_string(registered), body};
            if (loses_answer.exchange(false)) return Refuse(response, 502, "Bad gateway");
            Say(response, {{"machine", {{"machine_id", id}}}, {"api_key", machines_[id].key}});
        });
        server_->Post("/api/machines/token", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& [id, machine] : machines_) {
                if (machine.key != body.at("api_key").get<std::string>()) continue;
                if (suspended) return Refuse(response, 403, "This account is suspended");
                ++renewed_by_key;
                const auto token = *given_for_key_.insert(Token(machine.owner)).first;
                return Say(response, {{"token", token}, {"machine_id", id}});
            }
            Refuse(response, 401, "This machine was removed from its account");
        });
        server_->Post("/api/auth/refresh", [this](const httplib::Request& request, httplib::Response& response) {
            const auto owner = Owner(request);
            if (owner.empty()) return Refuse(response, 401, "Invalid or expired token");
            if (suspended) return Refuse(response, 403, "This account is suspended");
            ++renewed_by_token;
            Say(response, {{"token", Token(owner)}});
        });
        server_->Put(R"(/api/machines/([^/]+))", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = Of(request.matches[1], body);
            if (machine == machines_.end()) return Refuse(response, 401, "This machine was removed from its account");
            ++updated;
            machine->second.described = body;
            Say(response, {{"machine", {{"machine_id", machine->first}}}});
        });
        server_->Put(R"(/api/machines/([^/]+)/node-id)", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = Of(request.matches[1], body);
            if (machine == machines_.end()) return Refuse(response, 404, "Machine not found");
            const std::string id = body.at("new_node_id");
            if (machines_.contains(id) && machines_[id].owner != machine->second.owner) {
                return Refuse(response, 409, "This node ID belongs to another account");
            }
            const auto moved = machine->second;
            machines_.erase(machine);
            machines_[id] = moved;
            if (loses_answer.exchange(false)) return Refuse(response, 502, "Bad gateway");
            Say(response, {{"success", true}});
        });
        server_->Post(R"(/api/machines/([^/]+)/heartbeat)", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = Of(request.matches[1], body);
            if (machine == machines_.end()) return Refuse(response, 401, "This machine was removed from its account");
            ++beats;
            machine->second.online = body.at("is_online");
            machine->second.version = body.at("version");
            Say(response, {{"machine", {{"machine_id", machine->first}}}});
        });
        server_->Delete(R"(/api/machines/([^/]+))", [this](const httplib::Request& request, httplib::Response& response) {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = machines_.find(request.matches[1]);
            if (machine == machines_.end()) return Refuse(response, 404, "Machine not found");
            if (machine->second.owner != Owner(request)) return Refuse(response, 403, "This machine belongs to another account");
            machines_.erase(machine);
            response.status = 204;
        });
    }

    mutable std::mutex mutex_;
    std::map<std::string, Machine> machines_;
    std::set<std::string> given_for_key_;
    std::unique_ptr<httplib::Server> server_;
    std::thread serves_;
    int port_ = 0;
};

core::ChosenDevice GraphicsCard(std::uint64_t lent_mb) {
    return {true, 0, "Graphics card", lent_mb > 0, 8192, lent_mb};
}

// A node as the daemon puts it together. Its end is the daemon's end.
struct Node {
    core::NodeMemoryFile memory;
    NodeClient client;
    MachineAccount account;

    Node(const RunningCentral& central, const FakeAccounts& accounts, fs::path file = {})
        : memory(std::move(file))
        , client((memory.Load(central.Address()), central.Address()), "node_123")
        , account(client, memory, "Desk", [] { return std::vector<core::ChosenDevice>{GraphicsCard(0), {false, 0, "Processor"}}; },
                  milliseconds(200)) {
        client.SetAuthApiUrl(accounts.Url());
        client.RememberIn(memory);
        if (memory.Get().takes_part) client.OfferDevices({Card()});
    }
    void Start() {
        client.StartHeartbeat(1);
        account.Start();
    }
    void Lend(std::uint64_t memory_mb) {
        memory.Change([&](core::NodeMemory& now) { now.devices = {GraphicsCard(memory_mb)}; });
        client.TakePart({Card()});
    }
    ~Node() {
        client.StopHeartbeat();
        account.Stop();
    }
};

struct TempFile {
    fs::path folder = fs::temp_directory_path() / ("cyxwiz-machine-account-" + std::to_string(std::random_device{}()));
    fs::path path = folder / "node.json";
    ~TempFile() {
        std::error_code ec;
        fs::remove_all(folder, ec);
    }
};

struct Servers {
    RunningCentral central;
    FakeAccounts accounts;
    Servers() { central.service.takes_every_token = true; }
};

}  // namespace

TEST_CASE("A machine registers once and keeps its key over a restart", "[machine_account]") {
    Servers net;
    TempFile file;
    std::string key;
    {
        Node node(net.central, net.accounts, file.path);
        node.Start();
        std::this_thread::sleep_for(milliseconds(500));
        CHECK(net.accounts.registered == 0);  // nobody signed in
        REQUIRE(node.client.SignIn(Token("ada")));
        REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
        CHECK(node.account.Problem().empty());
        node.Lend(6144);
        // Under the id that the central server gave it, once
        REQUIRE(Within(seconds(10), [&] {
            const auto machines = net.accounts.Machines();
            return machines.size() == 1 && machines.contains("node-1") && machines.at("node-1").online;
        }));
        const auto machine = net.accounts.Machines().at("node-1");
        CHECK(machine.owner == "ada");
        CHECK(machine.described["hostname"] == "Desk");
        CHECK(machine.described["hardware"]["ram_total_mb"] > 0);
        CHECK_FALSE(machine.version.empty());
        key = node.memory.Get().machine_key;
        CHECK(key == machine.key);
    }
    CHECK_FALSE(net.accounts.Machines().at("node-1").online);  // the node ended

    Node node(net.central, net.accounts, file.path);
    node.Start();
    CHECK(Within(seconds(10), [&] { return net.accounts.Machines().at("node-1").online; }));
    CHECK(node.memory.Get().machine_key == key);
    CHECK(node.account.Known());
    CHECK(net.accounts.registered == 1);
}

TEST_CASE("After weeks off the machine's key brings the node back", "[machine_account]") {
    Servers net;
    TempFile file;
    {
        Node node(net.central, net.accounts, file.path);
        REQUIRE(node.client.SignIn(Token("ada")));
        node.Lend(6144);
        node.Start();
        REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
    }
    {
        core::NodeMemoryFile memory(file.path);
        memory.Load(net.central.Address());
        memory.Change([](core::NodeMemory& now) { now.sign_in = Token("ada", hours(-500), hours(524)); });
    }
    const int accepted = net.central.service.accepted, renewed = net.accounts.renewed_by_key;
    Node node(net.central, net.accounts, file.path);
    node.Start();
    CHECK(Within(seconds(10), [&] { return net.central.service.accepted > accepted; }));
    CHECK(node.client.Link().state == Link::Connected);
    CHECK(net.accounts.renewed_by_key == renewed + 1);
    CHECK(net.accounts.renewed_by_token == 0);
    CHECK(net.accounts.registered == 1);
    CHECK(net.central.service.refused == 0);  // it never showed the old one
}

TEST_CASE("A machine removed on the website is signed out at once", "[machine_account]") {
    Servers net;
    TempFile file;
    {
        Node node(net.central, net.accounts, file.path);
        REQUIRE(node.client.SignIn(Token("ada")));
        node.Lend(6144);
        node.Start();
        REQUIRE(Within(seconds(10), [&] {
            return net.central.service.offered && net.accounts.Machines().contains("node-1");
        }));

        net.accounts.Remove("node-1");
        REQUIRE(Within(seconds(10), [&] { return node.client.NeedsSignIn(); }));
        CHECK_FALSE(node.client.HasAuthToken());
        CHECK(node.client.Link().state == Link::SignInNeeded);
        CHECK(node.client.Link().reason == "This machine was removed from its account");
        CHECK(Within(seconds(5), [&] { return node.memory.Get().sign_in.empty(); }));
        CHECK(node.memory.Get().machine_key.empty());
        CHECK_FALSE(net.central.service.offered);  // it said goodbye
        const int beats = net.central.service.accepted + net.central.service.refused;
        std::this_thread::sleep_for(milliseconds(1500));
        CHECK(net.central.service.accepted + net.central.service.refused == beats);
        CHECK(net.accounts.registered == 1);  // and does not come back by itself
    }
    {
        Node node(net.central, net.accounts, file.path);
        node.Start();
        CHECK(node.client.NeedsSignIn());  // it still knows why
        CHECK(node.client.Link().reason == "This machine was removed from its account");
        std::this_thread::sleep_for(milliseconds(1500));
        CHECK(net.accounts.registered == 1);

        // Its owner signs in: it lends again what it lent
        REQUIRE(node.client.SignIn(Token("ada")));
        CHECK(Within(seconds(10), [&] { return net.central.service.offered && node.account.Known(); }));
        CHECK(node.memory.Get().signed_out.empty());
        CHECK(net.accounts.registered == 2);
    }
}

TEST_CASE("Without a key a sign-in that ran out waits for its owner", "[machine_account]") {
    Servers net;
    TempFile file;
    {   // as the version before the key left it
        core::NodeMemoryFile memory(file.path);
        memory.Load(net.central.Address());
        memory.Change([](core::NodeMemory& now) {
            now.node_id = "node-1";
            now.sign_in = Token("ada", hours(-1), hours(25));
            now.takes_part = true;
        });
    }
    Node node(net.central, net.accounts, file.path);
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return node.client.NeedsSignIn(); }));
    CHECK(node.client.Link().reason.empty());  // it ran out
    std::this_thread::sleep_for(milliseconds(300));
    const int calls = net.accounts.calls;
    std::this_thread::sleep_for(milliseconds(1000));
    CHECK(net.accounts.calls == calls);  // nobody is asked in vain

    REQUIRE(node.client.SignIn(Token("ada")));
    CHECK(Within(seconds(10), [&] { return node.account.Known() && net.central.service.offered; }));
    CHECK(net.accounts.Machines().contains("node-1"));
}

TEST_CASE("A suspended account ends the sign-in with the service's words", "[machine_account]") {
    Servers net;
    net.accounts.suspended = true;
    NodeClient node(net.central.Address(), "node-1");
    core::NodeMemoryFile memory;
    node.RememberIn(memory);
    node.SetAuthApiUrl(net.accounts.Url());
    node.SetAuthToken(Token("ada", hours(11), hours(13)));  // due, and good for hours
    CHECK_FALSE(node.RefreshAuthTokenIfDue());
    CHECK(node.NeedsSignIn());
    CHECK(node.Link().reason == "This account is suspended");
    CHECK(memory.Get().signed_out == "This account is suspended");
    CHECK_FALSE(node.RefreshAuthTokenIfDue());
}

TEST_CASE("An accounts service that does not answer ends no sign-in", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Lend(6144);
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return node.account.Known() && net.central.service.offered; }));

    SECTION("a sign-in that still counts") {
        net.accounts.Close();
        node.client.SetAuthToken(Token("ada", hours(11), hours(13)));
        const int accepted = net.central.service.accepted;
        CHECK(Within(seconds(15), [&] { return net.central.service.accepted > accepted + 2; }));
        CHECK(node.client.Link().state == Link::Connected);
        CHECK(net.central.service.refused == 0);
    }
    SECTION("one that ran out") {
        net.accounts.Close();
        const int renewed = net.accounts.renewed_by_key;
        node.client.SetAuthToken(Token("ada", hours(-1), hours(25)));
        REQUIRE(Within(seconds(15), [&] { return node.client.Link().state == Link::NoSignInService; }));
        CHECK_FALSE(node.client.NeedsSignIn());
        CHECK(node.client.HasAuthToken());
        const int accepted = net.central.service.accepted;
        std::this_thread::sleep_for(milliseconds(1500));
        CHECK(net.central.service.accepted == accepted);
        CHECK(net.central.service.refused == 0);  // it does not show one that ran out

        net.accounts.Open();
        CHECK(Within(seconds(15), [&] { return net.central.service.accepted > accepted; }));
        CHECK(node.client.Link().state == Link::Connected);
        CHECK(net.accounts.renewed_by_key == renewed + 1);
    }
    CHECK_FALSE(node.memory.Get().machine_key.empty());
    CHECK(node.memory.Get().signed_out.empty());
}

TEST_CASE("Only the service itself ends a sign-in, not a wall before it", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Lend(6144);
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return node.account.Known() && net.central.service.offered; }));

    net.accounts.walled = true;
    SECTION("while the machine is in its account") {
        const int calls = net.accounts.calls;
        node.client.SetAuthToken(Token("ada", hours(-1), hours(25)));
        CHECK(Within(seconds(15), [&] { return node.client.Link().state == Link::NoSignInService; }));
        CHECK(Within(seconds(15), [&] { return net.accounts.calls > calls + 3; }));
        CHECK_FALSE(node.client.NeedsSignIn());
        CHECK_FALSE(node.memory.Get().machine_key.empty());
        net.accounts.walled = false;
        CHECK(Within(seconds(15), [&] { return node.client.Link().state == Link::Connected; }));
        CHECK(net.accounts.registered == 1);
    }
    SECTION("while it leaves the account") {
        node.client.SignOut();
        std::this_thread::sleep_for(milliseconds(1500));
        CHECK_FALSE(node.memory.Get().machine_key.empty());  // still to do
        net.accounts.walled = false;
        CHECK(Within(seconds(15), [&] { return net.accounts.Machines().empty(); }));
    }
}

TEST_CASE("A slow accounts service does not hold up the central server", "[machine_account]") {
    Servers net;
    net.accounts.held = true;
    Node node(net.central, net.accounts);
    node.Start();
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Lend(6144);
    CHECK(Within(seconds(8), [&] { return net.central.service.accepted > 3; }));
    CHECK_FALSE(node.account.Known());
    net.accounts.held = false;
    CHECK(Within(seconds(20), [&] { return node.account.Known(); }));
    CHECK(net.accounts.Machines().size() == 1);
}

TEST_CASE("The account sees what is lent now", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Start();
    const auto lent = [&] {
        const auto machines = net.accounts.Machines();
        return machines.size() == 1 ? machines.begin()->second.described.value("allocations", nlohmann::json())
                                    : nlohmann::json();
    };
    REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
    CHECK(lent() == nlohmann::json::array());  // what it has is not what it lends
    CHECK(net.accounts.Machines().begin()->second.described["hardware"]["gpus"][0]["vram_mb"] == 8192);

    node.Lend(6144);
    REQUIRE(Within(seconds(10), [&] { return lent().size() == 1 && lent()[0]["vram_allocated_mb"] == 6144; }));
    CHECK(lent()[0]["device_type"] == "gpu");
    node.Lend(4096);
    CHECK(Within(seconds(10), [&] { return lent().size() == 1 && lent()[0]["vram_allocated_mb"] == 4096; }));
    const int updates = net.accounts.updated;
    std::this_thread::sleep_for(milliseconds(800));
    CHECK(net.accounts.updated == updates);  // no news, no call
    CHECK(net.accounts.registered == 1);

    // Its owner pauses it, then takes it out
    REQUIRE(Within(seconds(10), [&] { return net.accounts.Machines().begin()->second.online; }));
    cyxwiz::servernode::JobLimits().paused_since = 1;
    CHECK(Within(seconds(10), [&] { return !net.accounts.Machines().begin()->second.online; }));
    cyxwiz::servernode::JobLimits().paused_since = 0;
    CHECK(Within(seconds(10), [&] { return net.accounts.Machines().begin()->second.online; }));
    node.client.Disconnect();
    CHECK(Within(seconds(10), [&] { return lent().empty() && !net.accounts.Machines().begin()->second.online; }));
    CHECK(node.account.Known());
}

TEST_CASE("Signing out takes the machine out of the account", "[machine_account]") {
    Servers net;
    TempFile file;
    {
        Node node(net.central, net.accounts, file.path);
        REQUIRE(node.client.SignIn(Token("ada")));
        node.Start();
        REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
        SECTION("at once") {
            node.client.SignOut();
            CHECK_FALSE(node.account.Known());
            CHECK(Within(seconds(10), [&] { return net.accounts.Machines().empty(); }));
            CHECK(Within(seconds(5), [&] { return node.memory.Get().machine_key.empty(); }));
        }
        SECTION("later, when the service does not answer now") {
            net.accounts.Close();
            node.client.SignOut();
            std::this_thread::sleep_for(milliseconds(1500));
            CHECK(net.accounts.Machines().size() == 1);
        }
    }
    net.accounts.Close();
    net.accounts.Open();
    Node node(net.central, net.accounts, file.path);  // also after a restart
    node.Start();
    CHECK(Within(seconds(10), [&] { return net.accounts.Machines().empty(); }));
    CHECK(Within(seconds(5), [&] { return node.memory.Get().machine_id.empty(); }));
    CHECK(net.accounts.registered == 1);
    CHECK_FALSE(node.client.NeedsSignIn());  // it was its owner's own wish
}

TEST_CASE("Another account gets a key of its own", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
    const auto first = node.memory.Get().machine_key;

    // The first account has to let it go before the next one can have it
    net.accounts.Close();
    REQUIRE(node.client.SignIn(Token("bob")));
    CHECK(Within(seconds(10), [&] { return node.account.Problem() == "The CyxWiz service couldn't be reached."; }));
    net.accounts.Open();
    REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
    CHECK(node.memory.Get().machine_account == "bob");
    CHECK(node.memory.Get().machine_key != first);
    const auto machines = net.accounts.Machines();
    REQUIRE(machines.size() == 1);  // ada's list has it no more
    CHECK(machines.begin()->second.owner == "bob");
}

TEST_CASE("A new sign-in of the same account gets a new key for the same machine", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
    const auto before = node.memory.Get();

    REQUIRE(node.client.SignIn(Token("ada", hours(25))));  // after a change of the password, say
    REQUIRE(Within(seconds(10), [&] { return net.accounts.registered == 2 && node.account.Known(); }));
    CHECK(node.memory.Get().machine_key != before.machine_key);
    CHECK(node.memory.Get().machine_id == before.machine_id);
    CHECK(net.accounts.Machines().size() == 1);
}

TEST_CASE("An answer that gets lost does not list the machine twice", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    SECTION("to the registration") {
        net.accounts.loses_answer = true;
        node.Start();
        REQUIRE(Within(seconds(10), [&] { return !node.account.Problem().empty(); }));
        CHECK(node.account.Problem() == "The CyxWiz service didn't accept it: Bad gateway.");
        REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
        CHECK(node.account.Problem().empty());
        CHECK(net.accounts.registered == 2);
    }
    SECTION("to the change of its id") {
        node.Start();
        REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
        net.accounts.loses_answer = true;
        node.Lend(6144);
        REQUIRE(Within(seconds(10), [&] { return node.memory.Get().machine_id == "node-1"; }));
        CHECK_FALSE(node.client.NeedsSignIn());
        CHECK(net.accounts.registered == 1);
    }
    CHECK(net.accounts.Machines().size() == 1);
}

TEST_CASE("An id that another account has does not stop the machine", "[machine_account]") {
    Servers net;
    net.accounts.Add("node-1", {"bob", "key-of-bob", {}});
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Lend(6144);
    node.Start();
    CHECK(Within(seconds(10), [&] {
        for (const auto& [id, machine] : net.accounts.Machines()) {
            if (machine.owner == "ada" && machine.online) return true;
        }
        return false;
    }));
    CHECK_FALSE(node.client.NeedsSignIn());
    CHECK(net.accounts.Machines().at("node-1").owner == "bob");
    CHECK(node.memory.Get().machine_id != "node-1");

    net.accounts.Remove("node-1");  // it is free now, and asked for again some time later
    CHECK(Within(seconds(10), [&] { return node.memory.Get().machine_id == "node-1"; }));
    CHECK(net.accounts.Machines().size() == 1);
}

TEST_CASE("The node keeps a sign-in that ends with the machine, not its owner's", "[machine_account]") {
    Servers net;
    Node node(net.central, net.accounts);
    const auto owners = Token("ada");
    REQUIRE(node.client.SignIn(owners));
    CHECK(node.memory.Get().sign_in == owners);
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return net.accounts.GaveForKey(node.memory.Get().sign_in); }));

    // The window brings the owner's again when they press Apply
    REQUIRE(node.client.SignIn(owners));
    std::this_thread::sleep_for(milliseconds(500));
    CHECK(net.accounts.GaveForKey(node.memory.Get().sign_in));
    CHECK(net.accounts.registered == 1);
}

TEST_CASE("Without an answer the owner hears why the machine is not listed", "[machine_account]") {
    Servers net;
    net.accounts.Close();
    Node node(net.central, net.accounts);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return !node.account.Problem().empty(); }));
    CHECK(node.account.Problem() == "The CyxWiz service couldn't be reached.");
    CHECK_FALSE(node.account.Known());
    net.accounts.Open();
    CHECK(Within(seconds(10), [&] { return node.account.Known(); }));
    CHECK(node.account.Problem().empty());
}
