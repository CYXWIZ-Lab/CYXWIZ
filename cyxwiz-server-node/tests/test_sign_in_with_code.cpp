// `cyxwiz-node sign-in` with a code, from the command to the accounts service:
// the owner allows this machine on the website, and nobody else signs it in.
#include "fake_accounts.h"
#include "fake_central.h"
#include "cli/node_commands.h"
#include "core/node_memory.h"
#include "ipc/daemon_service.h"
#include "machine_account.h"
#include "node_client.h"

#include <catch2/catch_test_macros.hpp>
#include <daemon.grpc.pb.h>
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace cyxwiz::servernode;
namespace fs = std::filesystem;
using std::chrono::milliseconds;
using std::chrono::seconds;
using Clock = std::chrono::steady_clock;

namespace {

struct TempFile {
    fs::path folder = fs::temp_directory_path() / ("cyxwiz-sign-in-with-code-" + std::to_string(std::random_device{}()));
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

// The parts of a daemon that a sign-in touches, and its end in the daemon's order
struct Node {
    core::NodeMemoryFile memory;
    NodeClient client;
    MachineAccount account;
    ipc::DaemonServiceImpl service;
    std::string address;

    explicit Node(const Servers& net, fs::path file = {})
        : memory(std::move(file))
        , client((memory.Load(net.central.Address()), net.central.Address()), "node_123")
        , account(client, memory, "Desk", [] { return std::vector<core::ChosenDevice>{{true, 0, "Graphics card", false, 8192, 0}}; },
                  milliseconds(200))
        , service("node", [](const std::string&) { return false; }, [](bool) { return std::int64_t{0}; }, nullptr, &client,
                  memory, nullptr, nullptr) {
        client.SetAuthApiUrl(net.accounts.Url());
        client.RememberIn(memory);
        service.SetMachineAccount(account);
        if (memory.Get().takes_part) client.OfferDevices({Card()});
        for (int port = 47200; port < 47250; ++port) {
            address = "127.0.0.1:" + std::to_string(port);
            if (service.Start(address)) break;
        }
        client.StartHeartbeat(1);
        account.Start();
    }
    void Lend() {
        memory.Change([](core::NodeMemory& now) { now.devices = {{true, 0, "Graphics card", true, 8192, 6144}}; });
        REQUIRE(client.TakePart({Card()}));
    }
    void End() {
        service.NodeEnds();
        client.StopHeartbeat();
        account.Stop();
        service.Stop();
    }
    ~Node() { End(); }
};

// `cyxwiz-node` beside the test. It ends with the case.
struct Command {
    std::atomic<bool> interrupted{false};
    std::ostringstream out, err;  // to read after the end
    std::future<int> ends;

    explicit Command(const Node& node, std::vector<std::string> arguments = {"sign-in"}) {
        arguments.insert(arguments.end(), {"--node", node.address});
        ends = std::async(std::launch::async, [this, arguments] {
            return cli::Run(arguments, {out, err, [](const std::string&, bool) { return std::optional<std::string>(); },
                                        [this] { return interrupted.load(); }});
        });
    }
    ~Command() { interrupted = true; }
    // -1: it still runs
    int Code(seconds limit = seconds(10)) {
        return ends.wait_for(limit) == std::future_status::ready ? ends.get() : -1;
    }
};

bool Waits(const FakeAccounts& accounts, int code = 1) {
    const int before = accounts.collected;
    return Within(seconds(10), [&] { return accounts.codes == code && accounts.collected > before; });
}

bool Has(const std::string& text, const std::string& part) {
    INFO(text);
    const bool has = text.find(part) != std::string::npos;
    CHECK(has);
    return has;
}

// Nobody asks the service for an answer any more
bool AsksNoMore(const FakeAccounts& accounts) {
    const int before = accounts.collected;
    std::this_thread::sleep_for(milliseconds(2500));
    return accounts.collected == before;
}

}  // namespace

TEST_CASE("The owner allows the machine on the website, and the node is signed in", "[sign_in_with_code]") {
    Servers net;
    TempFile file;
    {
        Node node(net, file.path);
        Command sign_in(node);
        REQUIRE(Waits(net.accounts));
        CHECK_FALSE(node.client.HasAuthToken());
        net.accounts.OwnerSays(true);
        REQUIRE(sign_in.Code() == cli::kDone);
        CHECK(sign_in.err.str().empty());
        Has(sign_in.out.str(), "Open  https://example.test/activate\n");
        Has(sign_in.out.str(), "Code  CODE-1\n\nWaiting for you to allow this machine (10 minutes)...\nSigned in as ada@example.test.\n");
        CHECK(AsksNoMore(net.accounts));

        const auto kept = node.memory.Get();
        CHECK(cyxwiz::JwtSubject(kept.sign_in) == "ada");
        CHECK(kept.machine_account == "ada");
        const auto machines = net.accounts.Machines();
        REQUIRE(machines.size() == 1);
        REQUIRE(machines.contains(kept.machine_id));
        CHECK(machines.at(kept.machine_id).key == kept.machine_key);
        CHECK(machines.at(kept.machine_id).described["hostname"] == "Desk");
        // It is in the account already, with its key: nothing registers it again
        CHECK(node.account.Known());
        CHECK(net.accounts.registered == 0);
        CHECK(net.accounts.renewed_by_key == 0);

        node.Lend();
        // The central server gives the node its id, and the account's list follows
        CHECK(Within(seconds(10), [&] { return net.central.service.offered && net.accounts.Machines().contains("node-1"); }));
    }
    net.central.service.offered = false;
    Node again(net, file.path);
    CHECK(Within(seconds(10), [&] { return net.central.service.offered && again.account.Known(); }));
    CHECK(again.memory.Get().machine_id == "node-1");
    CHECK(net.accounts.Machines().size() == 1);
    CHECK(net.accounts.registered == 0);
}

TEST_CASE("--json gives the code and the end, each on a line of its own", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    const auto lines = [](const Command& command) {
        std::vector<nlohmann::json> all;
        std::istringstream text(command.out.str());
        for (std::string line; std::getline(text, line);) all.push_back(nlohmann::json::parse(line));
        return all;
    };
    {
        Command sign_in(node, {"sign-in", "--json"});
        REQUIRE(Waits(net.accounts));
        net.accounts.OwnerSays(false);
        CHECK(sign_in.Code() == cli::kRefused);
        const auto said = lines(sign_in);
        REQUIRE(said.size() == 2);
        CHECK(said[1]["success"] == false);
        CHECK(said[1]["errorMessage"] == "This machine was refused on the website.");
        Has(sign_in.err.str(), "This machine was refused on the website.");
    }
    Command sign_in(node, {"sign-in", "--json"});
    REQUIRE(Waits(net.accounts, 2));
    net.accounts.OwnerSays(true);
    CHECK(sign_in.Code() == cli::kDone);
    const auto said = lines(sign_in);
    REQUIRE(said.size() == 2);
    CHECK(said[0]["address"] == "https://example.test/activate");
    CHECK(said[0]["code"] == "CODE-2");
    CHECK(said[0]["seconds"] == 600);
    CHECK(said[1]["success"] == true);
    CHECK(said[1]["account"] == "ada@example.test");
    // What only the node knows stays with it
    const auto kept = node.memory.Get();
    for (const std::string& secret : {std::string("secret-2"), kept.sign_in, kept.machine_key}) {
        CHECK(sign_in.out.str().find(secret) == std::string::npos);
    }
}

TEST_CASE("A code that was refused, or ran out, signs nobody in", "[sign_in_with_code]") {
    Servers net;
    SECTION("refused") {
        Node node(net);
        Command sign_in(node);
        REQUIRE(Waits(net.accounts));
        net.accounts.OwnerSays(false);
        CHECK(sign_in.Code() == cli::kRefused);
        Has(sign_in.err.str(), "This machine was refused on the website.");
        CHECK(AsksNoMore(net.accounts));
        CHECK_FALSE(node.client.HasAuthToken());
    }
    SECTION("ran out") {
        net.accounts.code_seconds = 2;
        Node node(net);
        Command sign_in(node);
        CHECK(sign_in.Code() == cli::kRefused);
        Has(sign_in.out.str(), "(1 minute)...");
        Has(sign_in.err.str(), "The code ran out. Run the command again for a new one.");
        CHECK(AsksNoMore(net.accounts));
    }
    SECTION("ran out while nobody answers") {
        net.accounts.code_seconds = 3;
        Node node(net);
        Command sign_in(node);
        REQUIRE(Within(seconds(5), [&] { return net.accounts.collected == 1; }));
        net.accounts.Close();
        CHECK(sign_in.Code() == cli::kRefused);
        Has(sign_in.err.str(), "The code ran out.");
    }
    CHECK(net.accounts.Machines().empty());
}

TEST_CASE("A service that is away for a moment does not end the waiting", "[sign_in_with_code]") {
    Servers net;
    net.accounts.troubles = 4;  // an error of its own, "slower", another page, an answer without words
    Node node(net);
    const auto began = Clock::now();
    Command sign_in(node);
    REQUIRE(Within(seconds(15), [&] { return net.accounts.collected == 5; }));
    CHECK(Clock::now() - began >= seconds(5));  // never faster than the service said
    net.accounts.Close();
    std::this_thread::sleep_for(milliseconds(2500));
    net.accounts.Open();
    net.accounts.OwnerSays(true);
    CHECK(sign_in.Code(seconds(20)) == cli::kDone);
    CHECK(node.client.HasAuthToken());
}

TEST_CASE("A service that gives no code says why", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    const auto ran = [&](std::vector<std::string> arguments) {
        Command sign_in(node, std::move(arguments));
        CHECK(sign_in.Code(seconds(20)) == cli::kRefused);
        return sign_in.err.str();
    };
    for (const int status : {404, 501}) {
        net.accounts.no_codes = status;
        const std::string words =
            "This CyxWiz service has no codes to sign in with. Use your email and password: cyxwiz-node sign-in --password";
        Has(ran({"sign-in"}), words);  // nobody is there to type
        Has(ran({"sign-in", "--json"}), words);
    }
    net.accounts.no_codes = 429;
    Has(ran({"sign-in"}), "Too many codes were asked for. Try again in an hour.");
    net.accounts.no_codes = 403;  // of something before the service
    Has(ran({"sign-in"}), "The CyxWiz service didn't accept it: HTTP 403.");
    net.accounts.no_codes = 500;
    Has(ran({"sign-in"}), "The CyxWiz service had a problem (HTTP 500).");
    net.accounts.Close();
    Has(ran({"sign-in"}), "Can't reach the CyxWiz service at 127.0.0.1");
    CHECK(net.accounts.collected == 0);
}

TEST_CASE("Only the newest code signs a node in", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    Command first(node);
    REQUIRE(Waits(net.accounts));
    Command second(node);
    CHECK(first.Code(seconds(3)) == cli::kRefused);
    Has(first.err.str(), "or shows a newer code. This one counts no more.");
    REQUIRE(Waits(net.accounts, 2));
    net.accounts.OwnerSays(true, "bob", "CODE-1");
    std::this_thread::sleep_for(milliseconds(1500));
    CHECK_FALSE(node.client.HasAuthToken());
    net.accounts.OwnerSays(true, "ada", "CODE-2");
    CHECK(second.Code() == cli::kDone);
    CHECK(cyxwiz::JwtSubject(node.memory.Get().sign_in) == "ada");
    CHECK(net.accounts.Machines().size() == 1);
}

TEST_CASE("When nobody waits any more, the code signs nobody in", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    SECTION("Ctrl+C") {
        Command sign_in(node);
        REQUIRE(Waits(net.accounts));
        sign_in.interrupted = true;
        CHECK(sign_in.Code(seconds(1)) == cli::kRefused);
        Has(sign_in.err.str(), "Not signed in.");
    }
    SECTION("a lost connection") {
        // The program is gone, and nobody told the node
        auto channel = grpc::CreateChannel(node.address, grpc::InsecureChannelCredentials());
        auto context = std::make_unique<grpc::ClientContext>();
        auto stub = cyxwiz::daemon::DaemonService::NewStub(channel);
        auto reader = stub->SignInWithCode(context.get(), {});
        cyxwiz::daemon::SignInWithCodeUpdate shown;
        REQUIRE(reader->Read(&shown));
        CHECK(shown.code().code() == "CODE-1");
        REQUIRE(Waits(net.accounts));
        reader.reset();
        context.reset();
        stub.reset();
        channel.reset();
    }
    SECTION("a sign-out") {
        Command sign_in(node);
        REQUIRE(Waits(net.accounts));
        CHECK(Command(node, {"sign-out"}).Code() == cli::kDone);
        CHECK(sign_in.Code(seconds(2)) == cli::kRefused);
    }
    std::this_thread::sleep_for(milliseconds(300));
    net.accounts.OwnerSays(true);
    CHECK(AsksNoMore(net.accounts));
    CHECK_FALSE(node.client.HasAuthToken());
    CHECK(node.memory.Get().machine_key.empty());
    CHECK(net.accounts.Machines().empty());
}

TEST_CASE("The node's end does not wait for the owner", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    Command sign_in(node);
    REQUIRE(Waits(net.accounts));
    const auto began = Clock::now();
    node.End();
    CHECK(Clock::now() - began < seconds(2));
    CHECK(sign_in.Code(seconds(2)) == cli::kRefused);
    Has(sign_in.err.str(), "This node is stopping.");
    CHECK(AsksNoMore(net.accounts));
}

TEST_CASE("An answer that comes too late leaves no machine behind", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    const auto allowed_and_held = [&](Command&, const std::string& owner) {
        REQUIRE(Waits(net.accounts));
        net.accounts.held = true;
        net.accounts.OwnerSays(true, owner);
        REQUIRE(Within(seconds(5), [&] { return net.accounts.Machines().size() == 1; }));
    };
    SECTION("the command was stopped meanwhile") {
        Command sign_in(node);
        allowed_and_held(sign_in, "ada");
        sign_in.interrupted = true;
        CHECK(sign_in.Code(seconds(2)) == cli::kRefused);
        std::this_thread::sleep_for(milliseconds(300));
        net.accounts.held = false;
        CHECK(Within(seconds(5), [&] { return net.accounts.Machines().empty(); }));
        CHECK_FALSE(node.client.HasAuthToken());
    }
    SECTION("the node works for another account by now") {
        Command sign_in(node);
        allowed_and_held(sign_in, "bob");
        REQUIRE(node.client.SignIn(Token("ada")));
        node.Lend();
        net.accounts.held = false;
        CHECK(sign_in.Code() == cli::kRefused);
        Has(sign_in.err.str(), "This one counts no more.");
        CHECK(cyxwiz::JwtSubject(node.memory.Get().sign_in) == "ada");
        REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
        const auto machines = net.accounts.Machines();
        REQUIRE(machines.size() == 1);  // bob's page does not keep it
        CHECK(machines.begin()->second.owner == "ada");
    }
    SECTION("the node is signed in to the same account by now") {
        Command sign_in(node);
        allowed_and_held(sign_in, "ada");
        REQUIRE(node.client.SignIn(Token("ada")));
        node.Lend();
        std::this_thread::sleep_for(milliseconds(500));
        net.accounts.held = false;
        CHECK(sign_in.Code() == cli::kRefused);
        // The machine is there once, and the node has the key that counts
        CHECK(net.accounts.registered == 0);
        CHECK(Within(seconds(10), [&] { return net.central.service.offered && net.accounts.beats > 1; }));
        CHECK(node.client.HasAuthToken());
        const auto machines = net.accounts.Machines();
        REQUIRE(machines.size() == 1);
        CHECK(machines.begin()->second.key == node.memory.Get().machine_key);
    }
}

TEST_CASE("A node that works for an account shows no code", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    REQUIRE(node.client.SignIn(Token("ada")));
    node.Lend();
    Command sign_in(node);
    CHECK(sign_in.Code() == cli::kRefused);
    Has(sign_in.err.str(), "This node works for an account already. To change that, sign it out first: cyxwiz-node sign-out.");
    CHECK(net.accounts.codes == 0);
}

TEST_CASE("A node that lends nothing goes over to the account that allowed it", "[sign_in_with_code]") {
    Servers net;
    Node node(net);
    REQUIRE(node.client.SignIn(Token("ada")));
    REQUIRE(Within(seconds(10), [&] { return node.account.Known(); }));
    Command sign_in(node);
    REQUIRE(Waits(net.accounts));
    net.accounts.OwnerSays(true, "bob");
    REQUIRE(sign_in.Code() == cli::kDone);
    Has(sign_in.out.str(), "Signed in as bob@example.test.");
    CHECK(Within(seconds(5), [&] { return net.accounts.Machines().size() == 1; }));
    const auto machines = net.accounts.Machines();
    REQUIRE(machines.size() == 1);
    CHECK(machines.begin()->second.owner == "bob");
    CHECK(machines.begin()->first == node.memory.Get().machine_id);
    CHECK(net.accounts.registered == 1);  // for ada, before
}
