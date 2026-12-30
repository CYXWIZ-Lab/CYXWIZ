// The window's questions to its node: none of them holds a frame up, a page that
// nobody sees asks nothing, and what the owner asks for has its end.
#include "ipc/node_watch.h"

#include <catch2/catch_test_macros.hpp>
#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

using namespace std::chrono_literals;
using namespace cyxwiz::servernode;
namespace daemon = cyxwiz::daemon;
using core::NodeAction;
using Node = core::NodeAnswers::Node;
using Clock = std::chrono::steady_clock;

namespace {

// Answers what the test says, as slowly as it says
struct FakeNode final : daemon::DaemonService::Service {
    explicit FakeNode(int at = 0) {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:" + std::to_string(at), grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
        REQUIRE(server);
    }
    ~FakeNode() override {
        ends = true;
        server->Shutdown(std::chrono::system_clock::now() + 200ms);
    }
    std::string Address() const { return "127.0.0.1:" + std::to_string(port); }

    void Wait(grpc::ServerContext* context, std::chrono::milliseconds time) const {
        for (const auto until = Clock::now() + time; Clock::now() < until && !ends && !context->IsCancelled();) {
            std::this_thread::sleep_for(5ms);
        }
    }

    grpc::Status GetStatus(grpc::ServerContext* context, const daemon::GetStatusRequest*, daemon::GetStatusResponse* response) override {
        ++statuses;
        Wait(context, slow.load());
        response->mutable_node()->set_state(signed_out ? daemon::NODE_STATE_SIGNED_OUT
                                            : offline  ? daemon::NODE_STATE_OFFLINE
                                                       : daemon::NODE_STATE_ONLINE);
        response->mutable_node()->set_title(offline ? "Offline, by your choice" : "Online, free");
        response->set_uptime_seconds(uptime);
        return grpc::Status::OK;
    }
    grpc::Status GetDevices(grpc::ServerContext*, const daemon::GetDevicesRequest*, daemon::GetDevicesResponse* response) override {
        ++devices;
        response->add_devices()->mutable_choice()->set_device_name("Fast Card");
        return grpc::Status::OK;
    }
    grpc::Status ListJobs(grpc::ServerContext*, const daemon::ListJobsRequest* request, daemon::ListJobsResponse* response) override {
        ++jobs;
        jobs_limit = request->limit();
        if (request->include_completed()) response->add_jobs()->set_id("one");
        return grpc::Status::OK;
    }
    grpc::Status ListModels(grpc::ServerContext*, const daemon::ListModelsRequest*, daemon::ListModelsResponse* response) override {
        ++models;
        response->set_serving(true);
        return grpc::Status::OK;
    }
    grpc::Status SetOffline(grpc::ServerContext* context, const daemon::SetOfflineRequest* request, daemon::SetOfflineResponse* response) override {
        Wait(context, slow_offline.load());
        if (!refusal.empty()) {
            response->set_error_message(refusal);
            return grpc::Status::OK;
        }
        offline = request->offline();
        response->set_success(true);
        return grpc::Status::OK;
    }
    grpc::Status GetConfig(grpc::ServerContext*, const daemon::GetConfigRequest*, daemon::GetConfigResponse* response) override {
        response->set_node_name("Laptop");
        response->set_max_concurrent_jobs(2);
        response->set_log_level("debug");
        response->set_central_server_address("localhost:50051");
        return grpc::Status::OK;
    }
    grpc::Status SetConfig(grpc::ServerContext*, const daemon::SetConfigRequest* request, daemon::SetConfigResponse* response) override {
        settings = *request;
        response->set_success(refusal.empty());
        response->set_error_message(refusal);
        response->set_restart_required(request->has_cyxwiz_server());
        return grpc::Status::OK;
    }
    grpc::Status Restart(grpc::ServerContext*, const daemon::RestartRequest*, daemon::RestartResponse* response) override {
        ++restarts;
        response->set_success(refusal.empty());
        return grpc::Status::OK;
    }
    grpc::Status Shutdown(grpc::ServerContext*, const daemon::ShutdownRequest*, daemon::ShutdownResponse* response) override {
        ++stops;
        response->set_success(refusal.empty());
        response->set_error_message(refusal);
        return grpc::Status::OK;
    }
    grpc::Status SignOut(grpc::ServerContext*, const daemon::SignOutRequest*, daemon::SignOutResponse* response) override {
        signed_out = true;
        response->set_problem(sign_out_problem);
        return grpc::Status::OK;
    }
    grpc::Status SignIn(grpc::ServerContext*, const daemon::SignInRequest* request, daemon::SignInResponse* response) override {
        ++passwords;
        response->set_success(request->password() == "right");
        if (!response->success()) response->set_error_message("The email or the password is wrong.");
        return grpc::Status::OK;
    }
    grpc::Status SignInWithCode(grpc::ServerContext* context, const daemon::SignInWithCodeRequest*,
                                grpc::ServerWriter<daemon::SignInWithCodeUpdate>* writer) override {
        daemon::SignInWithCodeUpdate update;
        if (no_codes) {
            update.mutable_end()->set_no_codes(true);
            update.mutable_end()->set_error_message("This CyxWiz service has no codes to sign in with.");
            writer->Write(update);
            return grpc::Status::OK;
        }
        update.mutable_code()->set_address(code_page);
        update.mutable_code()->set_code("BCDF-GHJK");
        update.mutable_code()->set_seconds(600);
        writer->Write(update);
        while (!allowed && !ends && !context->IsCancelled()) std::this_thread::sleep_for(5ms);
        if (context->IsCancelled()) {
            ++left;
            return grpc::Status::OK;
        }
        if (!allowed) return grpc::Status::OK;
        update.mutable_end()->set_success(true);
        writer->Write(update);
        return grpc::Status::OK;
    }

    int port = 0;
    std::unique_ptr<grpc::Server> server;
    std::atomic<int> statuses{0}, devices{0}, jobs{0}, models{0}, jobs_limit{-1}, passwords{0}, left{0}, restarts{0}, stops{0};
    std::atomic<std::int64_t> uptime{100};
    std::atomic<bool> offline{false}, signed_out{false}, allowed{false}, no_codes{false}, ends{false};
    std::atomic<std::chrono::milliseconds> slow{0ms}, slow_offline{0ms};
    std::string refusal;  // set before it is asked, as the next
    std::string sign_out_problem;
    std::string code_page = "https://cloud.example.com/device";
    daemon::SetConfigRequest settings;
};

// Draws frames, and measures the longest
struct Window {
    explicit Window(ipc::NodeWatch::Start start) : watch(std::in_place, std::move(start)) {}
    explicit Window(const std::string& address) : Window(ipc::NodeWatch::Start{address, {}, {}}) {}

    bool Until(const std::function<bool()>& there, std::chrono::milliseconds limit = 15s) {
        for (const auto end = Clock::now() + limit; Clock::now() < end;) {
            Frame();
            if (there()) return true;
        }
        return false;
    }
    void For(std::chrono::milliseconds time) {
        Until([] { return false; }, time);
    }
    void Frame() {
        const auto before = Clock::now();
        watch->Update(needs);
        longest = std::max(longest, Clock::now() - before);
        std::this_thread::sleep_for(5ms);
    }

    std::optional<ipc::NodeWatch> watch;
    ipc::NodeWatch::Needs needs;
    Clock::duration longest{};
};

}  // namespace

TEST_CASE("A slow node holds no frame up, and closing does not wait for it", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch->Answers().node == Node::Answers; }));
    const auto answered = window.watch->Answers().answered_at;
    CHECK(answered > 0);

    node.slow = 60s;
    REQUIRE(window.Until([&] { return window.watch->Answers().node == Node::Late; }));
    CHECK(window.watch->Answers().answered_at >= answered);  // what it said before is still there
    CHECK(window.watch->Answers().status.node().title() == "Online, free");
    window.watch->Do(NodeAction::GoOffline);
    window.For(300ms);
    CHECK(window.longest < 200ms);

    const auto before = Clock::now();
    window.watch.reset();
    CHECK(Clock::now() - before < 1s);
}

TEST_CASE("The window sees a node come and go", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    const int port = node->port;
    const std::string address = node->Address();
    node.reset();
    Window window(address);
    CHECK(window.watch->Answers().node == Node::Asked);
    REQUIRE(window.Until([&] { return window.watch->Answers().node == Node::None; }));
    CHECK(window.watch->Meetings() == 0);

    node.emplace(port);
    window.needs.devices = true;
    window.needs.jobs = ipc::NodeWatch::Jobs::Last;
    window.needs.models = true;
    REQUIRE(window.Until([&] { return window.watch->Answers().devices && window.watch->Answers().jobs && window.watch->Answers().models; }));
    CHECK(window.watch->Meetings() == 1);
    CHECK(window.watch->Answers().jobs->size() == 1);

    node.reset();
    REQUIRE(window.Until([&] { return window.watch->Answers().node == Node::None; }));
    CHECK_FALSE(window.watch->Answers().devices);  // another node may have others
    CHECK_FALSE(window.watch->Answers().jobs);
    CHECK_FALSE(window.watch->Answers().models);
}

TEST_CASE("Only what the page shows is asked, and nothing for a window that nobody sees", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));
    window.For(200ms);
    CHECK(node.devices + node.jobs + node.models == 0);

    window.needs.jobs = ipc::NodeWatch::Jobs::Last;
    REQUIRE(window.Until([&] { return window.watch->Answers().jobs.has_value(); }));
    CHECK(node.devices == 0);
    CHECK(node.jobs_limit == 20);
    // The page of all jobs does not wait for the next round
    const int before = node.jobs;
    window.needs.jobs = ipc::NodeWatch::Jobs::All;
    REQUIRE(window.Until([&] { return node.jobs > before; }, 1s));
    CHECK(node.jobs_limit == 0);
    CHECK_FALSE(window.watch->Answers().models);
    window.needs.models = true;
    REQUIRE(window.Until([&] { return window.watch->Answers().models && window.watch->Answers().models->serving(); }, 1s));

    window.needs.visible = false;
    window.For(200ms);  // what was asked before
    const int statuses = node.statuses, jobs = node.jobs, models = node.models;
    window.For(3500ms);
    CHECK(node.statuses == statuses);
    CHECK(node.models == models);
    CHECK(node.jobs == jobs);

    window.needs.visible = true;
    CHECK(window.Until([&] { return node.statuses > statuses; }, 2s));
}

TEST_CASE("A new state comes with its devices and its jobs", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    window.needs.devices = true;
    window.needs.jobs = ipc::NodeWatch::Jobs::Last;
    REQUIRE(window.Until([&] { return node.devices == 1 && node.jobs == 1; }));
    window.For(300ms);
    node.offline = true;
    // The next round of both is seconds away; the next status is not
    CHECK(window.Until([&] { return node.devices >= 2 && node.jobs >= 2; }, 2s));
}

TEST_CASE("A button is busy until the node shows what changed", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));
    node.slow_offline = 300ms;
    window.watch->Do(NodeAction::GoOffline);
    CHECK(window.watch->Answers().doing == NodeAction::GoOffline);
    window.watch->Do(NodeAction::GoOnline);  // one thing at a time
    bool gap = false;
    REQUIRE(window.Until([&] {
        const auto& answers = window.watch->Answers();
        const bool shown = answers.status.node().state() == daemon::NODE_STATE_OFFLINE;
        gap = gap || (!answers.doing && !shown);
        return !answers.doing && shown;
    }));
    CHECK_FALSE(gap);
    CHECK(node.offline);

    node.refusal = "Not now.";
    window.watch->Do(NodeAction::GoOnline);
    REQUIRE(window.Until([&] { return !window.watch->Answers().doing; }));
    CHECK(window.watch->Answers().refusal == "Not now.");
    CHECK(node.offline);
}

TEST_CASE("The window starts the node, and says why when it cannot", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    const int port = node->port;
    const std::string address = node->Address();
    node.reset();

    SECTION("it starts") {
        std::promise<void> started;
        Window window({address, {}, [&] { started.set_value(); }});
        CHECK(window.watch->Answers().startable);
        REQUIRE(window.Until([&] { return window.watch->Answers().node == Node::None; }));
        window.watch->Do(NodeAction::StartNode);
        REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
        window.For(200ms);
        CHECK(window.watch->Answers().doing == NodeAction::StartNode);  // it does not answer yet
        node.emplace(port);
        REQUIRE(window.Until([&] { return window.watch->Runs(); }));
        CHECK_FALSE(window.watch->Answers().doing);
    }
    SECTION("it does not") {
        Window window({address, {}, [] { throw std::runtime_error("The node's program is not there."); }});
        REQUIRE(window.Until([&] { return window.watch->Answers().node == Node::None; }));
        window.watch->Do(NodeAction::StartNode);
        REQUIRE(window.Until([&] { return !window.watch->Answers().doing; }));
        CHECK(window.watch->Answers().refusal == "The node's program is not there.");
        node.emplace(port);
        REQUIRE(window.Until([&] { return window.watch->Runs(); }));
        CHECK(window.watch->Answers().refusal.empty());  // it is over
    }
    SECTION("it is another machine's") {
        Window window(address);
        CHECK_FALSE(window.watch->Answers().startable);
        window.watch->Do(NodeAction::StartNode);
        CHECK_FALSE(window.watch->Answers().doing);
    }
}

TEST_CASE("A setting is changed and the others stay", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    std::optional<std::string> refusal;
    bool restart = false;
    const auto change = [&](std::function<void(daemon::SetConfigRequest&)> what) {
        refusal.reset();
        window.watch->ChangeSettings(std::move(what), [&](const std::string& why, bool from_next_start) {
            refusal = why;
            restart = from_next_start;
        });
        REQUIRE(window.Until([&] { return refusal.has_value(); }));
    };
    change([](daemon::SetConfigRequest& settings) { settings.set_max_concurrent_jobs(3); });
    CHECK(refusal->empty());
    CHECK_FALSE(restart);
    CHECK(node.settings.node_name() == "Laptop");
    CHECK(node.settings.max_concurrent_jobs() == 3);
    CHECK(node.settings.log_level() == "debug");
    CHECK(node.settings.central_server_address() == "localhost:50051");
    CHECK_FALSE(node.settings.has_cyxwiz_server());
    change([](daemon::SetConfigRequest& settings) { settings.set_cyxwiz_server("https://cloud.example.com"); });
    CHECK(restart);
    node.refusal = "This address can't be used.";
    change([](daemon::SetConfigRequest& settings) { settings.set_cyxwiz_server("x"); });
    CHECK(*refusal == "This address can't be used.");
}

TEST_CASE("A restart ends with the node that is new", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    const int port = node->port;
    Window window(node->Address());
    const auto& answers = window.watch->Answers();
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));

    SECTION("it cannot") {
        node->refusal = "no";
        window.watch->Restart();
        REQUIRE(window.Until([&] { return !answers.refusal.empty(); }));
        CHECK_FALSE(answers.restarting);
    }
    SECTION("it goes and comes") {
        window.watch->Restart();
        CHECK(answers.restarting);  // at once
        window.For(1200ms);
        CHECK(answers.restarting);  // the old one still answers
        node.reset();
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        CHECK(answers.restarting);
        node.emplace(port);
        REQUIRE(window.Until([&] { return window.watch->Runs() && !answers.restarting; }));
        CHECK(window.watch->Meetings() == 2);
    }
    SECTION("another question ends meanwhile") {
        node->slow_offline = 500ms;
        window.watch->Do(NodeAction::GoOffline);
        window.watch->Restart();
        REQUIRE(window.Until([&] { return node->offline.load() && !answers.doing; }));
        window.For(200ms);
        CHECK(answers.restarting);
        CHECK(answers.refusal.empty());
        node.reset();
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        CHECK(answers.restarting);
    }
    SECTION("it is back before anybody missed it") {
        window.watch->Restart();
        REQUIRE(window.Until([&] { return answers.restarting; }));
        node->uptime = 1;
        REQUIRE(window.Until([&] { return !answers.restarting; }));
        CHECK(window.watch->Meetings() == 2);
    }
}

TEST_CASE("A stop ends when the node is gone, and it can be started again", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    const int port = node->port;
    std::atomic<int> started{0};
    Window window({node->Address(), {}, [&] { ++started; }, {}});
    const auto& answers = window.watch->Answers();
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));

    SECTION("it refuses") {
        node->refusal = "no";
        window.watch->Do(NodeAction::StopNode);
        REQUIRE(window.Until([&] { return !answers.refusal.empty(); }));
        CHECK(answers.refusal == "no");
        CHECK_FALSE(answers.stopping);
    }
    SECTION("it goes") {
        window.watch->Do(NodeAction::StopNode);
        CHECK(answers.stopping);  // at once
        window.watch->Do(NodeAction::StopNode);
        window.For(1200ms);
        CHECK(answers.stopping);  // it still answers: it saves a job
        CHECK(node->stops == 1);
        node.reset();
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        CHECK_FALSE(answers.stopping);
        CHECK(answers.refusal.empty());

        window.watch->Do(NodeAction::StartNode);
        REQUIRE(window.Until([&] { return started > 0; }));
        node.emplace(port);
        REQUIRE(window.Until([&] { return window.watch->Runs(); }));
        CHECK_FALSE(answers.stopping);
    }
    SECTION("it had gone before") {
        node.reset();
        window.watch->Do(NodeAction::StopNode);
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        window.For(200ms);
        CHECK_FALSE(answers.stopping);
        CHECK(answers.refusal.empty());
    }
    SECTION("another one is there before anybody missed it") {
        window.watch->Do(NodeAction::StopNode);
        node->uptime = 1;
        CHECK(window.Until([&] { return !answers.stopping; }));
    }
}

TEST_CASE("Whether the node starts by itself is looked up beside the frames", "[node_watch]") {
    using When = core::StartEntry::When;
    FakeNode node;
    std::atomic<int> looked{0};
    Window window({node.Address(), {}, [] {}, [&] {
                       ++looked;
                       std::this_thread::sleep_for(300ms);  // systemd takes its time
                       return When::AtSignIn;
                   }});
    CHECK(window.watch->Answers().starts == When::ByHand);
    window.watch->LookHowItStarts();
    window.watch->LookHowItStarts();  // one look at a time
    REQUIRE(window.Until([&] { return window.watch->Answers().starts == When::AtSignIn; }));
    CHECK(looked == 1);
    CHECK(window.longest < 200ms);
    window.watch->LookHowItStarts();  // the owner can have changed it since
    CHECK(window.Until([&] { return looked == 2; }));
}

TEST_CASE("What a sign-out left is said until its owner signs in", "[node_watch]") {
    FakeNode node;
    node.sign_out_problem = "The node is signed out, but the sign-in is still in its file.";
    Window window(node.Address());
    const auto& answers = window.watch->Answers();
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));
    // As the settings do it for another server
    window.watch->SignOut([&] { window.watch->Restart(); });
    REQUIRE(window.Until([&] { return answers.restarting; }));
    CHECK(answers.sign_out_problem == node.sign_out_problem);
    node.uptime = 1;
    REQUIRE(window.Until([&] { return !answers.restarting; }));
    CHECK(window.watch->Meetings() == 2);
    CHECK(answers.sign_out_problem == node.sign_out_problem);

    SECTION("it signs in") {
        window.watch->SignInWithPassword("a@example.com", "right");
        CHECK(answers.sign_out_problem.empty());
    }
    SECTION("the next node is signed in") {
        node.signed_out = false;
        node.uptime = 0;
        REQUIRE(window.Until([&] { return window.watch->Meetings() == 3; }));
        CHECK(answers.sign_out_problem.empty());
    }
}

TEST_CASE("The node signs in with a code that the window shows", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    auto& watch = *window.watch;
    watch.SignInWithCode();
    CHECK(watch.SignIn().asked);
    REQUIRE(window.Until([&] { return !watch.SignIn().code.empty(); }));
    CHECK(watch.SignIn().code == "BCDF-GHJK");
    CHECK(watch.SignIn().address == "https://cloud.example.com/device");
    CHECK(watch.SignIn().code_ends - std::time(nullptr) > 590);
    CHECK_FALSE(watch.SignIn().asked);
    CHECK(watch.TakePageToOpen() == "https://cloud.example.com/device");
    CHECK(watch.TakePageToOpen().empty());  // once

    SECTION("allowed") {
        node.allowed = true;
        REQUIRE(window.Until([&] { return watch.SignIn().code.empty(); }));
        CHECK(watch.TakeSignedIn());
        CHECK_FALSE(watch.TakeSignedIn());
        window.For(100ms);
        CHECK(watch.SignIn().problem.empty());
    }
    SECTION("cancelled: the code signs nobody in any more") {
        watch.CancelSignIn();
        CHECK(watch.SignIn().code.empty());
        REQUIRE(window.Until([&] { return node.left == 1; }));
        window.For(100ms);
        CHECK(watch.SignIn().problem.empty());  // the owner's own choice is no problem
        node.allowed = true;
        window.For(100ms);
        CHECK_FALSE(watch.TakeSignedIn());
    }
    SECTION("the window closes: the code ends with it") {
        window.watch.reset();
        const auto end = Clock::now() + 3s;
        while (node.left == 0 && Clock::now() < end) std::this_thread::sleep_for(5ms);
        CHECK(node.left == 1);
    }
    SECTION("the node ends") {
        node.ends = true;
        node.server->Shutdown(std::chrono::system_clock::now());
        REQUIRE(window.Until([&] { return !watch.SignIn().problem.empty(); }));
        CHECK(watch.SignIn().code.empty());
    }
}

TEST_CASE("A code that comes after its sign-in was left shows nowhere", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    auto& watch = *window.watch;
    watch.SignInWithCode();
    std::this_thread::sleep_for(300ms);  // it is here, and no frame took it yet
    watch.ShowPasswordFields(true);
    window.For(100ms);
    CHECK(watch.SignIn().code.empty());
    CHECK(watch.TakePageToOpen().empty());
}

TEST_CASE("Only an address of the web is opened for a code", "[node_watch]") {
    FakeNode node;
    node.code_page = "C:\\Windows\\notepad.exe";
    Window window(node.Address());
    window.watch->SignInWithCode();
    REQUIRE(window.Until([&] { return !window.watch->SignIn().code.empty(); }));
    CHECK(window.watch->SignIn().address == node.code_page);  // it is shown as it came
    CHECK(window.watch->TakePageToOpen().empty());
}

TEST_CASE("An accounts service without codes takes a password", "[node_watch]") {
    FakeNode node;
    node.no_codes = true;
    Window window(node.Address());
    auto& watch = *window.watch;
    watch.SignInWithCode();
    REQUIRE(window.Until([&] { return !watch.SignIn().asked; }));
    CHECK(watch.SignIn().with_password);
    CHECK(watch.SignIn().problem == "This CyxWiz service has no codes to sign in with. Use your email and password.");

    watch.SignInWithPassword("a@example.com", "wrong");
    CHECK(watch.SignIn().problem.empty());
    REQUIRE(window.Until([&] { return !watch.SignIn().asked; }));
    CHECK(watch.SignIn().problem == "The email or the password is wrong.");
    CHECK_FALSE(watch.TakeSignedIn());
    CHECK(watch.SignIn().with_password);

    watch.SignInWithPassword("a@example.com", "right");
    REQUIRE(window.Until([&] { return !watch.SignIn().asked; }));
    CHECK(watch.SignIn().problem.empty());
    CHECK(watch.TakeSignedIn());
}

TEST_CASE("A password does not go to another machine", "[node_watch]") {
    // An address that nothing answers at; a name so that it is not this machine's
    Window window("node.invalid:50054");
    auto& watch = *window.watch;
    CHECK_FALSE(watch.SignIn().password_allowed);
    watch.ShowPasswordFields(true);
    CHECK_FALSE(watch.SignIn().with_password);
    watch.SignInWithPassword("a@example.com", "right");
    CHECK_FALSE(watch.SignIn().asked);
}
