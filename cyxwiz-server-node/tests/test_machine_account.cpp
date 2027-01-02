// This machine in its owner's account: it registers there once, renews its
// sign-in with its own key, and is signed out when its owner removes it.
#include "fake_accounts.h"
#include "fake_central.h"
#include "core/jwt_expiry.h"
#include "core/lent_devices.h"
#include "core/node_memory.h"
#include "job_limits.h"
#include "machine_account.h"
#include "node_client.h"

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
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

core::ChosenDevice GraphicsCard(std::uint64_t lent_mb) {
    return {true, 0, "Graphics card", lent_mb > 0, 8192, lent_mb};
}

// A node as the daemon puts it together. Its end is the daemon's end.
struct Node {
    core::NodeMemoryFile memory;
    NodeClient client;
    MachineAccount account;

    Node(const RunningCentral& central, const FakeAccounts& accounts, fs::path file = {}, milliseconds interval = milliseconds(200))
        : memory(std::move(file))
        , client((memory.Load(central.Address(), accounts.Url()), central.Address()), "node_123")
        , account(client, memory, "Desk", [] { return std::vector<core::ChosenDevice>{GraphicsCard(0), {false, 0, "Processor"}}; },
                  interval) {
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
        memory.Load(net.central.Address(), net.accounts.Url());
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

TEST_CASE("A node that signs out and ends at once leaves its account first", "[machine_account]") {
    Servers net;
    TempFile file;
    std::optional<Node> node(std::in_place, net.central, net.accounts, file.path, seconds(30));
    REQUIRE(node->client.SignIn(Token("ada")));
    node->Lend(6144);
    node->Start();
    REQUIRE(Within(seconds(10), [&] {
        const auto machines = net.accounts.Machines();
        return machines.contains("node-1") && machines.at("node-1").online;
    }));
    std::this_thread::sleep_for(milliseconds(300));  // it has said all it had to say

    SECTION("the service answers") {
        node->client.SignOut();
        node.reset();
        CHECK(net.accounts.Machines().empty());
        core::NodeMemoryFile memory(file.path);
        CHECK(memory.Load(net.central.Address(), net.accounts.Url()).machine_key.empty());
    }
    SECTION("it does not, and holds nothing up") {
        net.accounts.silent = true;
        node->client.SignOut();
        const auto began = std::chrono::steady_clock::now();
        node.reset();
        CHECK(std::chrono::steady_clock::now() - began < seconds(8));
        net.accounts.silent = false;
        // The next start at this server goes on with it
        core::NodeMemoryFile memory(file.path);
        CHECK_FALSE(memory.Load(net.central.Address(), net.accounts.Url()).machine_key.empty());
    }
}

TEST_CASE("Without a key a sign-in that ran out waits for its owner", "[machine_account]") {
    Servers net;
    TempFile file;
    {   // as the version before the key left it
        core::NodeMemoryFile memory(file.path);
        memory.Load(net.central.Address(), net.accounts.Url());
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

TEST_CASE("A service that gave no answer is asked again after a while, or when there is news", "[machine_account]") {
    Servers net;
    net.accounts.walled = true;
    Node node(net.central, net.accounts, {}, seconds(30));  // it looks for news every second all the same
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Start();
    REQUIRE(Within(seconds(10), [&] { return net.accounts.calls > 0; }));
    std::this_thread::sleep_for(milliseconds(2500));
    CHECK(net.accounts.calls == 1);

    net.accounts.walled = false;
    node.memory.Change([](core::NodeMemory& now) { now.devices = {GraphicsCard(6144)}; });
    CHECK(Within(seconds(10), [&] { return node.account.Known(); }));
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
    // Jobs get less of it, and so it says
    core::SetNodeDeviceMemory({{cyxwiz::DeviceType::OPENCL, 0, std::uint64_t{3000} << 20, "Graphics card", true}});
    core::SetLentPaths({{cyxwiz::DeviceType::OPENCL, 0, true, 4096}});
    CHECK(Within(seconds(10), [&] { return lent().size() == 1 && lent()[0]["vram_allocated_mb"] == 3000; }));
    // Left out, since it does not work closed in: others get only the processor
    core::SetLentPaths({{cyxwiz::DeviceType::CPU, 0, false, 0, 1}});
    CHECK(Within(seconds(10), [&] { return lent() == nlohmann::json::array(); }));
    core::SetLentProblem("Graphics card has not passed its check");  // then nothing is settled
    CHECK(Within(seconds(10), [&] { return lent().size() == 1; }));
    core::SetLentPaths({});
    core::SetNodeDeviceMemory({});
    CHECK(Within(seconds(10), [&] { return lent().size() == 1 && lent()[0]["vram_allocated_mb"] == 4096; }));
    const int updates = net.accounts.updated;
    std::this_thread::sleep_for(milliseconds(800));
    CHECK(net.accounts.updated == updates);  // no news, no call
    CHECK(net.accounts.registered == 1);

    // Its owner goes offline, then takes it out
    REQUIRE(Within(seconds(10), [&] { return net.accounts.Machines().begin()->second.online; }));
    cyxwiz::servernode::JobLimits().offline_since = 1;
    CHECK(Within(seconds(10), [&] { return !net.accounts.Machines().begin()->second.online; }));
    cyxwiz::servernode::JobLimits().offline_since = 0;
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

TEST_CASE("The key of another account's machine renews no sign-in", "[machine_account]") {
    // Bob signed in, and the service has not taken the machine off ada's list yet
    Servers net;
    net.accounts.Add("node-1", {"ada", "ada's key", {}});
    Node node(net.central, net.accounts);
    node.memory.Change([](core::NodeMemory& now) {
        now.machine_id = "node-1";
        now.machine_key = "ada's key";
        now.machine_account = "ada";
    });
    SECTION("one that is due") {
        REQUIRE(node.client.SignIn(Token("bob", hours(11), hours(13))));
        REQUIRE(node.memory.Get().machine_key == "ada's key");  // to take it off her list
        CHECK(node.client.RefreshAuthTokenIfDue());
        CHECK(net.accounts.renewed_by_token == 1);
        CHECK(cyxwiz::JwtSubject(node.client.CurrentToken()) == "bob");
    }
    SECTION("one that ran out") {
        node.client.SetAuthToken(Token("bob", hours(-1), hours(25)));
        CHECK_FALSE(node.client.RefreshAuthTokenIfDue());
        CHECK(node.client.NeedsSignIn());
    }
    CHECK(net.accounts.renewed_by_key == 0);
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

    const int asked = net.accounts.asked_for_id;  // not with every look at what is new
    std::this_thread::sleep_for(seconds(1));
    CHECK(net.accounts.asked_for_id <= asked + 1);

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
