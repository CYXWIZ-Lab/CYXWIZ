// The window's questions to its node: none of them holds a frame up, a page that
// nobody sees asks nothing, and what the owner asks for has its end.
#include "fake_node.h"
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
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

using namespace cyxwiz::servernode;
using core::NodeAction;
using Node = core::NodeAnswers::Node;
using Clock = std::chrono::steady_clock;

namespace {

// Draws frames, and measures the longest
struct Window {
    explicit Window(ipc::NodeWatch::Start start) : watch(std::in_place, std::move(start)) {}
    explicit Window(const std::string& address) : Window(ipc::NodeWatch::Start{address, {}, {}}) {}

    bool Until(const std::function<bool()>& there, std::chrono::milliseconds limit = 60s) {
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
    CHECK(window.longest < 1s);  // who waits for an answer waits 3 s and more; a busy PC takes some time too

    const auto before = Clock::now();
    window.watch.reset();
    CHECK(Clock::now() - before < 4s);  // the order just given has 10 s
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

TEST_CASE("A window that its owner does not work in asks more rarely", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));
    window.needs.focused = false;
    window.For(1500ms);
    const int before = node.statuses;
    window.For(3s);
    CHECK(node.statuses - before <= 1);
    // It is not asked for the first time after a while, but at once
    const int then = node.statuses;
    window.needs.focused = true;
    CHECK(window.Until([&] { return node.statuses > then; }, 1200ms));
}

TEST_CASE("A list that the node does not give says why", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    window.needs.devices = window.needs.models = true;
    window.needs.jobs = ipc::NodeWatch::Jobs::Last;
    const auto& answers = window.watch->Answers();
    const std::string older = "The node that runs here is older than this window. Restart it after the update.";

    SECTION("it never did") {
        node.lists_work = false;
        REQUIRE(window.Until([&] {
            return !answers.devices_problem.empty() && !answers.jobs_problem.empty() && !answers.models_problem.empty();
        }));
        CHECK(answers.models_problem == older);
        CHECK_FALSE(answers.models);
        node.lists_work = true;
        REQUIRE(window.Until([&] { return answers.devices && answers.jobs && answers.models; }));
    }
    SECTION("it did before") {
        REQUIRE(window.Until([&] { return answers.devices && answers.jobs && answers.models; }));
        node.lists_work = false;
        REQUIRE(window.Until([&] {
            return !answers.devices_problem.empty() && !answers.jobs_problem.empty() && !answers.models_problem.empty();
        }));
        CHECK(answers.jobs->size() == 1);  // what it said then stays
        // And it is not asked at every frame, also not by the page of all jobs
        window.needs.jobs = ipc::NodeWatch::Jobs::All;
        window.For(300ms);
        const int jobs = node.jobs, models = node.models;
        window.For(3s);
        CHECK(node.jobs - jobs <= 1);
        CHECK(node.models - models <= 1);
        node.lists_work = true;
    }
    CHECK(window.Until([&] {
        return answers.devices_problem.empty() && answers.jobs_problem.empty() && answers.models_problem.empty();
    }));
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
    std::string problem;
    bool restart = false;
    const auto change = [&](std::function<void(daemon::SetConfigRequest&)> what) {
        refusal.reset();
        window.watch->ChangeSettings(std::move(what), [&](const ipc::NodeWatch::Saved& saved) {
            refusal = saved.refusal;
            problem = saved.problem;
            restart = saved.restart;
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
    CHECK(problem.empty());
    node.problem = "The port for the models is not free.";  // it is saved all the same
    change([](daemon::SetConfigRequest& settings) { settings.set_serve_models(true); });
    CHECK(refusal->empty());
    CHECK(problem == node.problem);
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
    SECTION("it has run for longer than the old one when the window is opened again") {
        window.watch->Restart();
        window.For(200ms);
        window.needs.visible = false;
        window.For(6500ms);
        node->uptime = 101;  // the old one's would be 106 by now
        window.needs.visible = true;
        REQUIRE(window.Until([&] { return !answers.restarting; }));
        CHECK(window.watch->Meetings() == 2);
        CHECK(answers.refusal.empty());
    }
}

TEST_CASE("A stop does not wait for what else was asked", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    Window window(node->Address());
    const auto& answers = window.watch->Answers();
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));
    node->slow_offline = 1s;
    window.watch->Do(NodeAction::GoOffline);
    window.watch->Do(NodeAction::StopNode);
    CHECK(answers.stopping);
    REQUIRE(window.Until([&] { return node->stops == 1; }, 900ms));

    SECTION("the node goes") {
        node.reset();
        REQUIRE(window.Until([&] { return answers.node == Node::None && !answers.doing; }));
        CHECK_FALSE(answers.stopping);
        CHECK(answers.refusal.empty());
    }
}

TEST_CASE("Why the node does not stop stays when the other question ends", "[node_watch]") {
    FakeNode node;
    Window window(node.Address());
    const auto& answers = window.watch->Answers();
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));
    node.slow_offline = 1s;
    window.watch->Do(NodeAction::GoOffline);
    window.For(300ms);  // it is on its way, and is not refused
    node.stop_refusal = "The node trains.";
    window.watch->Do(NodeAction::StopNode);
    REQUIRE(window.Until([&] { return !answers.refusal.empty(); }, 500ms));
    REQUIRE(window.Until([&] { return !answers.doing; }));
    CHECK(node.offline);
    CHECK(answers.refusal == "The node trains.");
}

TEST_CASE("How long a stop and a restart take is judged by what the node says now", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    ipc::NodeWatch::Start start{node->Address(), {}, {}};
    start.start_limit = start.stop_limit = 500ms;
    Window window(std::move(start));
    const auto& answers = window.watch->Answers();
    REQUIRE(window.Until([&] { return window.watch->Runs(); }));

    SECTION("it still answers") {
        window.watch->Do(NodeAction::StopNode);
        REQUIRE(window.Until([&] { return !answers.refusal.empty(); }));
        CHECK(answers.refusal == "The node was told to stop and still answers. Its log says why.");
        CHECK_FALSE(answers.stopping);
        node.reset();  // later than that
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        CHECK(answers.refusal.empty());
    }
    SECTION("it went while the window was minimised") {
        window.watch->Do(NodeAction::StopNode);
        REQUIRE(window.Until([&] { return node->stops == 1; }));
        window.needs.visible = false;
        window.For(200ms);
        node.reset();
        window.For(1s);
        window.needs.visible = true;
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        CHECK_FALSE(answers.stopping);
        CHECK(answers.refusal.empty());
    }
    SECTION("a restart may take as long as a stop and a start") {
        window.watch->Restart();
        window.For(800ms);
        CHECK(answers.restarting);
        CHECK(answers.refusal.empty());
        REQUIRE(window.Until([&] { return !answers.restarting; }));
        CHECK(answers.refusal == "The node was to start again and did not. Its log says why.");
    }
}

TEST_CASE("Each start has its own time", "[node_watch]") {
    std::optional<FakeNode> node(std::in_place);
    const int port = node->port;
    std::atomic<std::chrono::milliseconds> takes{0ms};
    ipc::NodeWatch::Start start{node->Address(), {}, [&] { std::this_thread::sleep_for(takes.load()); }};
    start.start_limit = 1s;
    Window window(std::move(start));
    const auto& answers = window.watch->Answers();

    SECTION("the second one is not judged by the first") {
        node.reset();
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        window.watch->Do(NodeAction::StartNode);
        window.For(100ms);
        node.emplace(port);
        REQUIRE(window.Until([&] { return window.watch->Runs(); }));
        window.For(1200ms);
        node.reset();
        REQUIRE(window.Until([&] { return answers.node == Node::None; }));
        takes = 2500ms;
        window.watch->Do(NodeAction::StartNode);
        window.For(2200ms);
        CHECK(answers.doing == NodeAction::StartNode);
        CHECK(answers.refusal.empty());
    }
    SECTION("a node that is gone has to come back in the time of a start") {
        REQUIRE(window.Until([&] { return window.watch->Runs(); }));
        window.watch->Restart();
        window.For(1200ms);  // it says yes before it goes
        CHECK(answers.restarting);
        node.reset();
        REQUIRE(window.Until([&] { return !answers.restarting; }));
        CHECK(answers.refusal == "The node was to start again and did not. Its log says why.");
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
                       std::this_thread::sleep_for(1500ms);  // systemd takes its time
                       return When::AtSignIn;
                   }});
    CHECK(window.watch->Answers().starts == When::ByHand);
    window.watch->LookHowItStarts();
    window.watch->LookHowItStarts();  // one look at a time
    REQUIRE(window.Until([&] { return window.watch->Answers().starts == When::AtSignIn; }));
    CHECK(looked == 1);
    CHECK(window.longest < 1s);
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
