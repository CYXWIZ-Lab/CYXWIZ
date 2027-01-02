// How the node says it is doing: one state, why, and what its owner can do.
#include <catch2/catch_test_macros.hpp>

#include "core/node_status.h"

#include <ctime>
#include <string>

using namespace cyxwiz::servernode::core;
using Link = ServerLink::State;

namespace {

constexpr std::int64_t kNow = 1'800'000'000;

// Signed in, checked, and the server answers
NodeFacts Working() {
    NodeFacts facts;
    facts.link = {Link::Connected, "", kNow - 60};
    facts.server = "https://cloud.example.com:443";
    facts.signed_in = true;
    facts.device = "Fast Card";
    facts.device_verified = true;
    return facts;
}

bool Says(const std::string& text, const std::string& words) { return text.find(words) != std::string::npos; }

}  // namespace

TEST_CASE("A node that works is online and free", "[node_status]") {
    const auto status = StatusOf(Working(), kNow);
    CHECK(status.state == NodeState::Online);
    CHECK(status.title == "Online and free");
    CHECK(status.next_step.empty());
    CHECK(status.since == kNow - 60);
}

TEST_CASE("A node is free since its last job, not since it went online", "[node_status]") {
    auto facts = Working();
    facts.not_free_until = kNow - 5;
    CHECK(StatusOf(facts, kNow).since == kNow - 5);
    facts.not_free_until = kNow - 600;  // before the server answered again
    CHECK(StatusOf(facts, kNow).since == kNow - 60);
}

TEST_CASE("A server that does not answer is said, with its name and the time", "[node_status]") {
    auto facts = Working();
    facts.link = {Link::NotAnswering, "Deadline Exceeded", kNow - 60};
    const auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::NoConnection);
    CHECK(Says(status.text, "cloud.example.com does not answer since " + ClockTime(kNow - 60, kNow)));
    CHECK(Says(status.text, "tries again by itself"));
    CHECK(status.next_step.empty());
}

TEST_CASE("What only the owner can solve comes with the next step", "[node_status]") {
    auto facts = Working();
    std::string title = "Needs attention", text, step;
    NodeStep kind = NodeStep::None;
    SECTION("no device is checked") {
        facts.device_verified = false;
        facts.device.clear();
        text = "No device of this machine passed its check";
        step = "Check the devices.";
        kind = NodeStep::CheckDevices;
    }
    SECTION("the device jobs would use is not checked") {
        facts.device_verified = false;
        text = "Fast Card, which has not passed its check";
        step = "Check the devices.";
        kind = NodeStep::CheckDevices;
    }
    SECTION("training is switched off") {
        facts.training_allowed = false;
        text = "switched off in the settings";
        step = "Switch it on in the settings.";
        kind = NodeStep::AllowTraining;
    }
    SECTION("the server says no") {
        facts.link = {Link::Refused, "This node is not registered", kNow};
        text = "cloud.example.com refused this node: This node is not registered.";
        step = "If this machine belongs to another account, sign in with that one. The node asks again every minute.";
        kind = NodeStep::OtherAccount;
    }
    SECTION("the server is too old") {
        facts.link = {Link::Refused, "It has to be updated", kNow, true};
        text = "cloud.example.com refused this node: It has to be updated.";
        step = "Whoever runs the server updates it. The node asks again every minute.";
        kind = NodeStep::None;
    }
    SECTION("nobody signed in") {
        facts.signed_in = false;
        facts.link = {};
        title = "Signed out";
        text = "Nobody can reserve this machine";
        step = "Sign in with your CyxWiz account.";
        kind = NodeStep::SignIn;
    }
    SECTION("the sign-in ran out") {
        facts.link = {Link::SignInNeeded, "", kNow};
        title = "Signed out";
        text = "Your sign-in ran out. Nobody can reserve this machine.";
        step = "Sign in again.";
        kind = NodeStep::SignIn;
    }
    SECTION("its owner removed the machine on the website") {
        facts.signed_in = false;
        facts.link = {Link::SignInNeeded, "this machine was removed from its account", kNow};
        title = "Signed out";
        text = "This machine was removed from its account. Nobody can reserve this machine.";
        step = "Sign in again.";
        kind = NodeStep::SignIn;
    }
    SECTION("nobody renews the sign-in now") {
        facts.link = {Link::NoSignInService, "Could not establish connection", kNow};
        title = "No connection";
        text = "the CyxWiz sign-in service does not answer since";
    }
    SECTION("nothing is lent yet") {
        facts.link = {};
        title = "Not set up";
        text = "is not offered to others";
        step = "Choose what you lend, then apply it.";
        kind = NodeStep::ChooseDevices;
    }
    SECTION("nothing is lent yet, and no device was checked") {
        facts.link = {};
        facts.device_verified = false;
        title = "Not set up";
        text = "Jobs only run on devices that passed a check, so that comes first";
        step = "Check the devices.";
        kind = NodeStep::CheckDevices;
    }
    SECTION("a device that was lent before the start fails its check now") {
        facts.link = {};
        facts.devices_problem = "Old card has not passed this machine's checks.";
        title = "Needs attention";
        text = "Old card has not passed this machine's checks.";
        step = "Check the devices, or choose again what you lend.";
        kind = NodeStep::CheckOrChoose;
    }
    SECTION("the program that trains jobs is gone") {
        facts.program_problem = "the program that trains jobs, cyxwiz-node-job, is missing";
        facts.program_next_step = step = "Install the node again.";
        title = "Needs attention";
        text = "Nobody can reserve this machine: the program that trains jobs, cyxwiz-node-job, is missing.";
        kind = NodeStep::None;
    }
    SECTION("the disk has no room for a job") {
        facts.disk_problem = "the disk of this node is full, up to what it keeps free for its owner";
        title = "Needs attention";
        text = "Nobody can reserve this machine: the disk of this node is full, up to what it keeps free for its owner.";
        step = "Make room on the disk with the jobs' data, connect it again if it is away, or name another folder for the data "
               "(CYXWIZ_NODE_DATA_DIR).";
        kind = NodeStep::None;
    }
    const auto status = StatusOf(facts, kNow);
    CHECK(status.title == title);
    INFO(status.text);
    CHECK(Says(status.text, text));
    CHECK_FALSE(Says(status.text, ".."));
    CHECK(status.next_step == step);
    CHECK(status.step == kind);
}

TEST_CASE("What the owner has to put right has no time of its own", "[node_status]") {
    auto facts = Working();  // it is connected since a minute, and that is not when this began
    SECTION("training is switched off") { facts.training_allowed = false; }
    SECTION("no device is checked") { facts.device_verified = false; }
    SECTION("the disk has no room for a job") { facts.disk_problem = "the disk of this node is full"; }
    SECTION("what was lent before cannot be lent now") { facts.devices_problem = "Old card is not there."; }
    const auto status = StatusOf(facts, kNow);
    CHECK(status.title == "Needs attention");
    CHECK(status.since == 0);

    auto refused = Working();
    refused.link = {Link::Refused, "This node is not registered", kNow - 5};
    CHECK(StatusOf(refused, kNow).since == kNow - 5);  // the server's no has one
}

TEST_CASE("A node without a port for its models works on, and says so", "[node_status]") {
    auto facts = Working();
    facts.models_problem = "A port for the models is not free.";
    auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Online);
    CHECK(Says(status.text, "takes their job by itself. It serves no models: A port for the models is not free."));
    CHECK(status.next_step.empty());
    facts.jobs = 1;
    status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Training);
    CHECK(Says(status.text, "It serves no models: "));
}

TEST_CASE("A node whose jobs are not closed in works on, and says so", "[node_status]") {
    auto facts = Working();
    facts.jobs_are_open = true;
    for (const int jobs : {0, 1}) {
        facts.jobs = jobs;
        const auto status = StatusOf(facts, kNow);
        CHECK(status.state == (jobs ? NodeState::Training : NodeState::Online));
        CHECK(Says(status.text, " Jobs are not closed in here (jobs.closed_in): the program that trains them has all of your rights."));
    }
}

TEST_CASE("A node that only tries whether jobs can be closed in says that", "[node_status]") {
    auto facts = Working();
    facts.checking = facts.trying = true;
    facts.check_step = "Card: a job closed in";
    const auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Checking);
    CHECK(Says(status.text, "can be closed in. No job gets in until it knows. Now: Card: a job closed in"));

    facts.reserved_until = kNow + 600;  // a job of whoever has it could not begin
    const auto reserved = StatusOf(facts, kNow);
    CHECK(reserved.state == NodeState::Training);
    CHECK(Says(reserved.text, "waits for a job. The node tries its device first, and no job gets in until that is done."));
}

TEST_CASE("A node says on which device jobs are not closed in, and which it left out", "[node_status]") {
    auto facts = Working();
    facts.open_devices = {"Card"};
    facts.left_out = {"Processor"};
    const auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Online);
    CHECK(Says(status.text, " Jobs on Card are not closed in: they have all the rights of your account on this computer."));
    CHECK(Says(status.text, " Processor is not lent: it passed its check, but does not work closed in."));
}

TEST_CASE("Offline by choice is no missing server, and says so while that is away too", "[node_status]") {
    auto facts = Working();
    facts.offline = true;
    auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Offline);
    CHECK(status.title == "Offline, by your choice");
    CHECK(status.text == "Nobody can reserve this machine until you go online again.");
    facts.link = {Link::NotAnswering, "", kNow - 60};
    status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Offline);
    CHECK(Says(status.text, "does not answer since"));

    facts.link = {Link::Refused, "This node is not registered", kNow};
    CHECK(StatusOf(facts, kNow).state == NodeState::NeedsAttention);  // what needs its owner comes first
    facts.link = {};
    CHECK(StatusOf(facts, kNow).title == "Not set up");
    facts = Working();
    facts.offline = true;
    facts.jobs = 1;
    status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Training);
    CHECK(status.title == "Training for someone");
    CHECK(status.text == "One job is on this machine. You are offline for everybody else. This goes on to its end.");
    // The renter can get more time also now: the end that is said is no promise, and it moves
    facts.reserved_until = kNow + 600;
    CHECK(StatusOf(facts, kNow).text == "One job is on this machine. You are offline for everybody else. The reservation goes on until " +
                                            ClockTime(kNow + 600, kNow) + ", or longer if the renter extends it.");
    facts.reserved_until = kNow + 3600;
    CHECK(Says(StatusOf(facts, kNow).text, "until " + ClockTime(kNow + 3600, kNow) + ", or longer"));
    facts.jobs = 0;
    CHECK(StatusOf(facts, kNow).title == "Reserved for someone");
    CHECK(Says(StatusOf(facts, kNow).text, "This machine waits for a job of whoever reserved it. You are offline for everybody else."));
    facts.reserved_until = kNow - 1;
    CHECK(StatusOf(facts, kNow).title == "Offline, by your choice");
    facts.in_group = true;
    CHECK(Says(StatusOf(facts, kNow).text, "You are offline for everybody else."));
}

TEST_CASE("Online or offline is the owner's choice while others can have the machine", "[node_status]") {
    auto facts = Working();
    const auto choice = [&] { return OfflineChoice(StatusOf(facts, kNow)); };
    CHECK(choice() == true);
    facts.jobs = 1;
    CHECK(choice() == true);
    facts.offline = true;
    CHECK(choice() == false);
    facts.jobs = 0;
    CHECK(choice() == false);
    facts.device_verified = false;  // needs attention: nobody can have it either way
    CHECK_FALSE(choice().has_value());
    facts = Working();
    facts.link = {Link::NotAnswering, "", kNow};
    CHECK_FALSE(choice().has_value());
    CHECK(std::string(OfflineLabel(true)) == "Go offline");
    CHECK(std::string(OfflineLabel(false)) == "Go online");
}

TEST_CASE("A server that was asked and has not answered yet is not called away", "[node_status]") {
    auto facts = Working();
    facts.link = {Link::Connecting, "", kNow};
    const auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Connecting);
    CHECK(status.title == "Connecting");
    CHECK(Says(status.text, "cloud.example.com and waits for its answer"));
    CHECK_FALSE(Says(status.text, "does not answer"));
    CHECK(status.next_step.empty());
    facts.jobs = 1;
    CHECK(StatusOf(facts, kNow).text == "One job is on this machine.");
}

TEST_CASE("The owner's own work takes the machine out of the list, and says so", "[node_status]") {
    auto facts = Working();
    facts.own_use = 87;
    facts.own_program = "Blender";
    CHECK(StatusOf(facts, kNow).state == NodeState::Online);  // not long enough yet
    facts.own_work_since = kNow - 600;
    auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::OwnWork);
    CHECK(status.title == "Busy with your own work");
    CHECK(status.text == "Blender uses the graphics card that you lend. Nobody can reserve this machine meanwhile. The node "
                         "offers it again by itself after 5 quiet minutes.");
    CHECK(status.since == kNow - 600);
    CHECK(status.next_step.empty());
    CHECK(status.notice.empty());
    CHECK(OfflineChoice(status) == true);
    CHECK(HasToStayAwake(status.state));  // it goes back into the list by itself
    facts.own_program.clear();
    CHECK(Says(StatusOf(facts, kNow).text, "Another program of yours uses the graphics card"));
    facts.own_program = "Blender";
    facts.own_use = 0;  // it is closed, and that is not five minutes ago
    CHECK(StatusOf(facts, kNow).text == "Your own programs do not keep the graphics card busy any more. The node offers it again by "
                                        "itself after 5 quiet minutes.");

    // What keeps others away for another reason is said first
    facts.offline = true;
    CHECK(StatusOf(facts, kNow).state == NodeState::Offline);
    facts.offline = false;
    facts.checking = true;
    CHECK(StatusOf(facts, kNow).state == NodeState::Checking);
    facts.checking = false;
    facts.link = {Link::NotAnswering, "", kNow};
    CHECK(StatusOf(facts, kNow).state == NodeState::NoConnection);
}

TEST_CASE("A job beside the owner's own work goes on, and says that it is slower", "[node_status]") {
    auto facts = Working();
    facts.jobs = 1;
    CHECK(StatusOf(facts, kNow).notice.empty());
    facts.own_use = 46;
    facts.own_program = "Blender";
    facts.own_work_since = kNow - 600;
    auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Training);
    CHECK(status.notice == "Blender uses 46% of the graphics card, so this job runs slower. Nothing is stopped, and your "
                           "reputation score stays as it is.");
    facts.jobs = 2;
    CHECK(Says(StatusOf(facts, kNow).notice, "so these jobs run slower"));
    facts.jobs = 0;  // reserved, and no job yet: nothing is slower
    facts.reserved_until = kNow + 600;
    status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Training);
    CHECK(status.notice.empty());
}

TEST_CASE("In a terminal the next step comes with its command", "[node_status]") {
    CHECK(StepInTerminal(NodeStep::CheckDevices, "Check the devices.") == "Check the devices: cyxwiz-node check-devices");
    CHECK(StepInTerminal(NodeStep::SignIn, "Sign in again.") == "Sign in again: cyxwiz-node sign-in");
    CHECK(StepInTerminal(NodeStep::CheckOrChoose, "Check, or choose.") ==
          "Check, or choose: cyxwiz-node check-devices, cyxwiz-node lend DEVICE");
    CHECK(StepInTerminal(NodeStep::AllowTraining, "Switch it on in the settings.") == "Switch it on in the settings.");
    CHECK(StepInTerminal(NodeStep::None, "").empty());
}

TEST_CASE("A check of the devices says what it does now", "[node_status]") {
    auto facts = Working();
    facts.checking = true;
    facts.check_step = "Fast Card (OpenCL): 7 of 23 checks";
    auto status = StatusOf(facts, kNow);
    CHECK(status.state == NodeState::Checking);
    CHECK(status.title == "Checking devices");
    CHECK(Says(status.text, "Now: Fast Card (OpenCL): 7 of 23 checks"));
    facts.signed_in = false;  // the check needs no account
    facts.link = {};
    CHECK(StatusOf(facts, kNow).state == NodeState::Checking);
}

TEST_CASE("Someone's job comes first", "[node_status]") {
    auto facts = Working();
    facts.jobs = 1;
    CHECK(StatusOf(facts, kNow).title == "Training for someone");
    CHECK(StatusOf(facts, kNow).text == "One job is on this machine.");
    facts.jobs = 2;
    CHECK(StatusOf(facts, kNow).text == "2 jobs are on this machine.");

    facts.reserved_until = kNow + 600;
    CHECK(StatusOf(facts, kNow).text == "This machine is reserved until " + ClockTime(kNow + 600, kNow) + " and has 2 jobs.");
    CHECK(StatusOf(facts, kNow).title == "Training for someone");
    CHECK(StatusOf(facts, kNow).reserved_until == kNow + 600);
    facts.jobs = 0;
    CHECK(StatusOf(facts, kNow).state == NodeState::Training);
    CHECK(StatusOf(facts, kNow).title == "Reserved for someone");  // nothing trains yet
    CHECK(Says(StatusOf(facts, kNow).text, "waits for a job"));
    facts.link = {Link::NotAnswering, "", kNow - 60};
    CHECK_FALSE(Says(StatusOf(facts, kNow).text, "The job goes on"));  // there is none
    facts.link = Working().link;
    CHECK_FALSE(StatusOf(facts, kNow).offline);
    facts.offline = true;
    CHECK(StatusOf(facts, kNow).offline);
    facts.offline = false;
    facts.reserved_until = kNow - 1;  // over
    CHECK(StatusOf(facts, kNow).state == NodeState::Online);
    CHECK(StatusOf(facts, kNow).reserved_until == 0);

    facts.jobs = 1;
    facts.link = {Link::NotAnswering, "", kNow - 60};
    CHECK(Says(StatusOf(facts, kNow).text, "The job goes on."));
    CHECK(StatusOf(facts, kNow).next_step.empty());
    facts.link = {Link::NoSignInService, "", kNow - 60};
    CHECK(Says(StatusOf(facts, kNow).text, "The job goes on."));
    CHECK(StatusOf(facts, kNow).next_step.empty());
    facts.link = {Link::SignInNeeded, "", kNow};
    CHECK(StatusOf(facts, kNow).state == NodeState::Training);
    CHECK(StatusOf(facts, kNow).next_step == "Sign in again.");
}

TEST_CASE("A machine in a training group is not free", "[node_status]") {
    auto facts = Working();
    facts.in_group = true;
    CHECK(StatusOf(facts, kNow).state == NodeState::Training);
    CHECK(StatusOf(facts, kNow).title == "Training in a group");
}

TEST_CASE("A computer that others may use has to stay awake", "[node_status]") {
    auto facts = Working();
    CHECK(HasToStayAwake(StatusOf(facts, kNow).state));
    facts.link = {Link::NotAnswering, "", kNow};  // it could not come back asleep
    CHECK(HasToStayAwake(StatusOf(facts, kNow).state));
    facts.link = {Link::Connecting, "", kNow};
    CHECK(HasToStayAwake(StatusOf(facts, kNow).state));

    facts = Working();
    facts.offline = true;
    CHECK_FALSE(HasToStayAwake(StatusOf(facts, kNow).state));
    facts.jobs = 1;  // somebody's, from before the choice
    CHECK(HasToStayAwake(StatusOf(facts, kNow).state));

    facts = Working();
    facts.signed_in = false;
    CHECK_FALSE(HasToStayAwake(StatusOf(facts, kNow).state));
    facts = Working();
    facts.device_verified = false;
    CHECK_FALSE(HasToStayAwake(StatusOf(facts, kNow).state));
}

TEST_CASE("A lent computer on its battery asks for the cable", "[node_status]") {
    auto facts = Working();
    facts.on_battery = true;
    CHECK(Says(StatusOf(facts, kNow).next_step, "Plug this computer in"));
    facts.jobs = 1;
    CHECK(Says(StatusOf(facts, kNow).next_step, "Plug this computer in"));
    facts.link = {Link::SignInNeeded, "", kNow};  // what only the owner can do comes first
    CHECK(StatusOf(facts, kNow).next_step == "Sign in again.");

    facts = Working();
    facts.on_battery = facts.offline = true;
    CHECK_FALSE(Says(StatusOf(facts, kNow).next_step, "Plug"));
}

TEST_CASE("A server is called by its name", "[node_status]") {
    CHECK(ServerName("https://cloud.example.com") == "cloud.example.com");
    CHECK(ServerName("https://cloud.example.com:8443/api") == "cloud.example.com");
    CHECK(ServerName("127.0.0.1:50051") == "127.0.0.1");
    CHECK(ServerName("[::1]:50051") == "[::1]");
    CHECK(ServerName("") == "The server");
}

TEST_CASE("The time of another day has its date", "[node_status]") {
    CHECK(ClockTime(kNow, kNow).size() == 5);
    CHECK(ClockTime(kNow - 86400, kNow).size() > 5);
    CHECK(ClockTime(kNow - 365 * 86400, kNow).size() > 5);
}

TEST_CASE("What lasts is said when it begins and once an hour", "[node_status]") {
    SaidOnce said;
    int lines = 0;
    for (int second = 0; second < 7200; second += 10) lines += said.Say("away", kNow + second);
    CHECK(lines == 2);
    CHECK(said.Say("refused", kNow + 7200));  // other words
    said.Over();
    CHECK(said.Say("refused", kNow + 7201));  // and after it was over
}
