// What the node's window shows in each state, from what a node really answers: a
// laptop with an Intel Iris Xe and an i5-1135G7.
#include "core/model_words.h"
#include "core/node_questions.h"
#include "core/node_status.h"
#include "core/node_window_presentation.h"
#include "core/node_words.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <ctime>

namespace wire = cyxwiz::daemon;
using namespace cyxwiz::servernode::core;

namespace {

// 27 December 2026, 20:58 where this runs
std::int64_t Evening() {
    std::tm time{};
    time.tm_year = 126, time.tm_mon = 11, time.tm_mday = 27, time.tm_hour = 20, time.tm_min = 58, time.tm_isdst = -1;
    return static_cast<std::int64_t>(std::mktime(&time));
}
const std::int64_t kNow = Evening();
constexpr std::uint64_t kGigabyte = 1024ull * 1024 * 1024;

wire::NodeDevice Device(bool gpu, const char* name, bool lent, int total, int given) {
    wire::NodeDevice device;
    auto& choice = *device.mutable_choice();
    choice.set_device_type(gpu ? wire::DEVICE_TYPE_GPU : wire::DEVICE_TYPE_CPU);
    choice.set_device_name(name);
    choice.set_is_enabled(lent);
    if (gpu) {
        choice.set_vram_total_mb(static_cast<std::uint64_t>(total));
        choice.set_vram_allocated_mb(static_cast<std::uint64_t>(given));
        device.set_memory_for_jobs_mb(static_cast<std::uint64_t>(given));
        device.set_path("OpenCL");
        device.set_tokens_per_second(4333.4);
    } else {
        choice.set_cores_total(total);
        choice.set_cores_allocated(given);
    }
    device.set_check(wire::DEVICE_CHECK_PASSED);
    return device;
}

// The facts go through the node's own rules, so that these are its real words
void Set(NodeAnswers& answers, const NodeFacts& facts) {
    const auto status = StatusOf(facts, kNow);
    auto& node = *answers.status.mutable_node();
    node.set_state(static_cast<wire::NodeState>(static_cast<int>(status.state) + 1));
    node.set_title(status.title);
    node.set_text(status.text);
    node.set_next_step(status.next_step);
    node.set_since(status.since);
    node.set_step(static_cast<wire::NodeStep>(status.step));
    node.set_reserved_until(status.reserved_until);
    node.set_offline(status.offline);
    node.set_notice(status.notice);
    answers.status.set_active_jobs(facts.jobs);
}

NodeFacts Working() {
    NodeFacts facts;
    facts.link = {ServerLink::State::Connected, "", kNow - 3600};
    facts.server = "https://cloud.example.com";
    facts.signed_in = true;
    facts.device = "Intel Iris Xe Graphics";
    facts.device_verified = true;
    return facts;
}

NodeJob Ended(const char* name, JobPhase phase, std::int64_t received, std::int64_t took, const char* reason = "") {
    NodeJob job;
    job.id = "job-1";
    job.name = name;
    job.device = "Intel Iris Xe Graphics";
    job.phase = phase;
    job.reason = reason;
    job.received_at = received;
    job.started_at = took > 0 ? received : 0;
    job.ended_at = received + took;
    job.epochs = 20;
    return job;
}

NodeAnswers Laptop(const NodeFacts& facts) {
    NodeAnswers answers;
    answers.node = NodeAnswers::Node::Answers;
    answers.answered_at = kNow;
    answers.status.set_central_server(facts.server);
    answers.status.set_central_server_status(wire::CONNECTION_STATUS_CONNECTED);
    answers.status.set_machine_known(true);
    answers.status.set_machine_name("Office laptop");
    auto& metrics = *answers.status.mutable_metrics();
    metrics.set_cpu_usage(0.31f);
    metrics.set_ram_total_bytes(static_cast<std::uint64_t>(23.7 * kGigabyte));
    metrics.set_ram_used_bytes(static_cast<std::uint64_t>(11.1 * kGigabyte));
    auto& gpu = *metrics.add_gpus();
    gpu.set_name("Intel(R) Iris(R) Xe Graphics");
    gpu.set_usage_3d(0.94f);
    gpu.set_usage_known(true);
    answers.devices.emplace();
    *answers.devices->add_devices() = Device(true, "Intel Iris Xe Graphics", true, 12159, 6048);
    *answers.devices->add_devices() = Device(false, "Intel Core i5-1135G7", false, 8, 6);
    answers.jobs.emplace();
    answers.jobs->push_back(Ended("Flowers, image classifier", JobPhase::Finished, kNow - 70 * 60, 1860));
    answers.jobs->push_back(Ended("Speech commands", JobPhase::Stopped, kNow - 233 * 60, 3600, "The reservation ended."));
    answers.jobs->push_back(Ended("Text model, small", JobPhase::Failed, kNow - 26 * 3600, 0, "Not enough memory."));
    answers.jobs->push_back(Ended("House prices", JobPhase::Finished, kNow - 30 * 3600, 240));
    Set(answers, facts);
    return answers;
}

NodeJob Digits() {
    NodeJob job;
    job.id = "job-7";
    job.name = "Digits classifier";
    job.device = "Intel Iris Xe Graphics";
    job.phase = JobPhase::Training;
    job.epochs = 20;
    job.last = {7, 0.071, 0.981, 0.08, 0.978};
    job.progress = 0.35;
    job.losses = {2.3f, 0.9f, 0.45f, 0.24f, 0.15f, 0.1f, 0.071f};
    job.losses_from = 1;
    job.received_at = kNow - 370;
    job.started_at = kNow - 360;
    return job;
}

std::vector<std::string> Labels(const NodeWindow& window) {
    std::vector<std::string> labels;
    for (const auto& button : window.actions) labels.push_back((button.primary ? "*" : "") + button.label);
    return labels;
}

std::string Fact(const JobNow& job, const std::string& name) {
    for (const auto& [fact, value] : job.facts) {
        if (fact == name) return value;
    }
    return {};
}

bool Says(const std::string& text, const std::string& words) { return text.find(words) != std::string::npos; }

using Strings = std::vector<std::string>;

}  // namespace

TEST_CASE("Online and free", "[window]") {
    const auto window = ShowNode(Laptop(Working()), kNow);
    CHECK(window.runs);
    CHECK_FALSE(window.signed_out);
    CHECK(window.title == "Online and free");
    CHECK(window.tone == WindowTone::Good);
    CHECK(Says(window.text, "Ready for the next job."));
    CHECK(Labels(window) == Strings{"Go offline"});
    CHECK(window.machine == "Office laptop");
    CHECK(window.jobs_mark.empty());
    CHECK(window.devices_mark.empty());
    CHECK(window.notices.empty());
    CHECK(window.jobs.empty());
    CHECK_FALSE(window.check);

    REQUIRE(window.lent.size() == 2);
    CHECK(window.lent[0].name == "Intel Iris Xe Graphics");
    CHECK(window.lent[0].amount == "6,048 MB");
    CHECK(window.lent[1].amount == "Not lent");
    CHECK_FALSE(window.lent[1].lent);

    REQUIRE(window.use.size() == 3);
    CHECK(window.use[0].name == "Graphics");
    CHECK(window.use[0].text == "94%");
    CHECK(window.use[1].text == "31%");
    CHECK(window.use[2].text == "11.1 of 23.7 GB");
    CHECK(std::abs(window.use[2].fraction - 11.1f / 23.7f) < 0.001f);

    REQUIRE(window.ended.size() == 3);  // of four
    CHECK(window.ended[0].name == "Flowers, image classifier");
    CHECK(window.ended[0].when == "Today 19:48");
    CHECK(window.ended[0].took == "31 min");
    CHECK(window.ended[0].result == "Finished");
    CHECK(window.ended[0].tone == WindowTone::Good);
    CHECK(window.ended[1].result == "Stopped: The reservation ended.");
    CHECK(window.ended[1].tone == WindowTone::Caution);
    CHECK(window.ended[2].result == "Failed: Not enough memory.");
    CHECK(window.ended[2].took == "-");  // it never trained
    CHECK(window.ended[2].tone == WindowTone::Bad);
}

TEST_CASE("Only what the machine measures is shown", "[window]") {
    auto answers = Laptop(Working());
    auto& metrics = *answers.status.mutable_metrics();
    metrics.mutable_gpus(0)->set_usage_known(false);  // Linux does not say it
    metrics.clear_ram_total_bytes();
    auto window = ShowNode(answers, kNow);
    REQUIRE(window.use.size() == 1);
    CHECK(window.use[0].name == "Processor");

    metrics.mutable_gpus(0)->set_usage_known(true);
    auto& second = *metrics.add_gpus();
    second.set_name("Fast Card");
    second.set_usage_known(true);
    window = ShowNode(answers, kNow);
    REQUIRE(window.use.size() == 3);
    CHECK(window.use[0].name == "Graphics 1");
    CHECK(window.use[1].name == "Graphics 2");
    CHECK(window.use[1].device == "Fast Card");

    answers.status.clear_metrics();
    answers.devices.reset();
    answers.jobs.reset();
    window = ShowNode(answers, kNow);
    CHECK(window.use.empty());
    CHECK(window.lent.empty());
    CHECK(window.lent_words == "Asking the node...");
    CHECK(window.ended_words == "Asking the node...");  // not the same as "no job yet"
}

TEST_CASE("Training for someone", "[window]") {
    auto facts = Working();
    facts.jobs = 1;
    facts.reserved_until = kNow + 42 * 60;
    auto answers = Laptop(facts);
    answers.jobs->insert(answers.jobs->begin(), Digits());
    auto window = ShowNode(answers, kNow);
    CHECK(window.title == "Training for someone");
    CHECK(window.tone == WindowTone::Running);
    CHECK(window.text == "This machine is reserved until 21:40 and has one job.");
    CHECK(Labels(window) == Strings{"Go offline"});
    CHECK(window.jobs_mark == "1");
    CHECK(window.ended.size() == 3);
    REQUIRE(window.jobs.size() == 1);
    const auto& job = window.jobs.front();
    CHECK(job.name == "Digits classifier");
    CHECK(job.state == "epoch 7 of 20");
    CHECK(job.fraction == 0.35f);
    CHECK(Fact(job, "Time left") == "about 11 min");
    CHECK(Fact(job, "Runs on") == "Intel Iris Xe Graphics");
    CHECK(Fact(job, "Validation accuracy") == "97.8%");
    CHECK(Fact(job, "Reserved until") == "21:40, in 42 min");
    CHECK(job.loss == "0.071");
    REQUIRE(job.curve.size() == 7);
    CHECK(job.curve.front().height == 1.0f);
    CHECK(job.curve.back().epoch == 7);
    CHECK(std::abs(job.curve.back().height - 0.071f / 2.3f) < 0.001f);  // from 0 up, not from the lowest

    // Its owner went offline: the button takes that back
    facts.offline = true;
    Set(answers, facts);
    window = ShowNode(answers, kNow);
    CHECK(Labels(window) == Strings{"Go online"});
    CHECK(window.actions[0].action == NodeAction::GoOnline);
}

TEST_CASE("What a job does not say yet is left out", "[window]") {
    auto facts = Working();
    facts.jobs = 1;
    auto answers = Laptop(facts);
    NodeJob job = Digits();
    job.last = {};
    job.last.epoch = 0;
    job.losses = {};
    job.progress = 0.002;
    job.started_at = kNow - 4;
    answers.jobs = std::vector<NodeJob>{job};
    auto window = ShowNode(answers, kNow);
    REQUIRE(window.jobs.size() == 1);
    CHECK(window.jobs[0].state == "first of 20 epochs");
    CHECK(window.jobs[0].facts.size() == 1);  // the device
    CHECK(window.jobs[0].loss.empty());
    CHECK(window.jobs[0].curve.empty());
    CHECK(window.ended.empty());
    CHECK(Says(window.ended_words, "No job has ended here yet."));

    job.phase = JobPhase::LoadingData;
    job.device.clear();
    job.name.clear();
    answers.jobs = std::vector<NodeJob>{job};
    window = ShowNode(answers, kNow);
    CHECK(window.jobs[0].name == "job-7");
    CHECK(window.jobs[0].state == "loading data");
    CHECK(window.jobs[0].facts.empty());

    // A regression has no accuracy; one curve point is no line
    job = Digits();
    job.last.validation_accuracy = std::numeric_limits<double>::quiet_NaN();
    job.last.validation_loss = 0.0834;
    job.losses = {0.5f, std::numeric_limits<float>::quiet_NaN()};
    answers.jobs = std::vector<NodeJob>{job};
    window = ShowNode(answers, kNow);
    CHECK(Fact(window.jobs[0], "Validation accuracy").empty());
    CHECK(Fact(window.jobs[0], "Validation loss") == "0.083");
    CHECK(window.jobs[0].curve.empty());
}

TEST_CASE("The time left counts what this run did itself", "[window]") {
    auto facts = Working();
    facts.jobs = 1;
    auto answers = Laptop(facts);
    NodeJob job = Digits();  // went on from epoch 10 of 20
    job.losses_from = 11;
    job.losses = {0.3f, 0.2f};
    job.last.epoch = 12;
    job.progress = 0.6;
    job.started_at = kNow - 120;  // two epochs in two minutes: eight more
    answers.jobs = std::vector<NodeJob>{job};
    CHECK(Fact(ShowNode(answers, kNow).jobs[0], "Time left") == "about 8 min");
}

TEST_CASE("Reserved, and no job yet", "[window]") {
    auto facts = Working();
    facts.reserved_until = kNow + 42 * 60;
    const auto window = ShowNode(Laptop(facts), kNow);
    CHECK(window.title == "Reserved for someone");
    CHECK(window.tone == WindowTone::Running);
    CHECK(window.text == "This machine is reserved until 21:40 and waits for a job.");
    CHECK(Labels(window) == Strings{"Go offline"});
    CHECK(window.jobs.empty());
    CHECK(window.jobs_mark.empty());
}

TEST_CASE("Busy with the owner's own work", "[window]") {
    auto facts = Working();
    facts.own_work_since = Evening() - 7 * 3600;
    facts.own_program = "Blender";
    facts.own_use = 87;
    auto answers = Laptop(facts);
    auto& gpu = *answers.status.mutable_metrics()->mutable_gpus(0);
    gpu.set_usage_others(0.87f);
    gpu.set_others_known(true);
    CHECK(ShowNode(answers, kNow).own_use.empty());  // not the card that is lent
    gpu.set_jobs_train_on_it(true);
    auto window = ShowNode(answers, kNow);
    CHECK(window.title == "Busy with your own work");
    CHECK(window.brief == "Your own work");
    CHECK(window.tone == WindowTone::Caution);
    CHECK(window.text == "Blender uses the graphics card that you lend, since 13:58. Nobody can reserve this machine meanwhile. "
                         "The node offers it again by itself after 5 quiet minutes.");
    CHECK(window.text_link == "Settings");
    CHECK(Labels(window) == Strings{"Go offline"});
    CHECK(window.own_use == "Your own programs 87%");
    REQUIRE_FALSE(window.use.empty());
    CHECK(window.use[0].fraction == 0.94f);
    CHECK(window.use[0].own == 0.87f);
    CHECK(window.use[1].own == 0.0f);
    gpu.set_usage_others(0.99f);  // measured at another moment than the whole
    CHECK(ShowNode(answers, kNow).use[0].own == 0.94f);

    // At any other time nobody needs to know what else runs
    Set(answers, Working());
    window = ShowNode(answers, kNow);
    CHECK(window.brief == window.title);
    CHECK(window.text_link.empty());
    CHECK(window.own_use.empty());
    CHECK(window.use[0].own == 0.0f);
}

TEST_CASE("A job beside the owner's own work", "[window]") {
    auto facts = Working();
    facts.jobs = 1;
    facts.own_use = 46;
    facts.own_program = "Blender";
    auto answers = Laptop(facts);
    auto& gpu = *answers.status.mutable_metrics()->mutable_gpus(0);
    gpu.set_usage_others(0.46f);
    gpu.set_others_known(true);
    gpu.set_jobs_train_on_it(true);
    const auto window = ShowNode(answers, kNow);
    CHECK(window.title == "Training for someone");
    REQUIRE(window.notices.size() == 1);
    CHECK(window.notices[0].tone == WindowTone::Caution);
    CHECK(Says(window.notices[0].text, "Blender uses 46% of the graphics card, so this job runs slower."));
    CHECK(window.own_use == "Your own programs 46%");
}

TEST_CASE("Offline by choice", "[window]") {
    auto facts = Working();
    facts.offline = true;
    const auto window = ShowNode(Laptop(facts), kNow);
    CHECK(window.title == "Offline, by your choice");
    CHECK(window.tone == WindowTone::Waiting);
    CHECK(Labels(window) == Strings{"*Go online"});
}

TEST_CASE("Needs attention: a button for each thing its owner can do, and no command", "[window]") {
    auto facts = Working();
    Strings buttons;
    std::string says, mark;
    SECTION("the device is not checked") {
        facts.device_verified = false;
        buttons = {"*Check devices"};
        says = "has not passed its check on this machine";
        mark = "!";
    }
    SECTION("what was lent cannot be lent now") {
        facts.devices_problem = "Intel Iris Xe Graphics has not passed this machine's checks, so no job can train on it.";
        buttons = {"Change what you lend", "*Check devices"};
        says = "no job can train on it";
        mark = "!";
    }
    SECTION("training is switched off") {
        facts.training_allowed = false;
        buttons = {"*Open the settings"};
        says = "switched off in the settings";
    }
    SECTION("the server refuses the node") {
        facts.link = {ServerLink::State::Refused, "This node is registered to another account", kNow};
        buttons = {"Use another account", "*Try now"};
        says = "If this machine belongs to another account, sign in with that one.";
    }
    const auto window = ShowNode(Laptop(facts), kNow);
    CHECK(window.title == "Needs attention");
    CHECK(window.tone == WindowTone::Warning);
    CHECK(Labels(window) == buttons);
    INFO(window.text);
    CHECK(Says(window.text, says));
    CHECK_FALSE(Says(window.text, "cyxwiz-node"));
    CHECK(window.devices_mark == mark);
}

TEST_CASE("Why the last check left no result shows while the devices need one", "[window]") {
    auto facts = Working();
    auto answers = Laptop(facts);
    answers.devices->set_check_problem("The device check was stopped.");
    CHECK(ShowNode(answers, kNow).notices.empty());
    facts.device_verified = false;
    Set(answers, facts);
    const auto window = ShowNode(answers, kNow);
    REQUIRE(window.notices.size() == 1);
    CHECK(window.notices[0].text == "The device check was stopped.");
}

TEST_CASE("Checking the devices", "[window]") {
    auto facts = Working();
    facts.checking = true;
    facts.check_step = "Intel Iris Xe Graphics (OpenCL): 7 of 23 checks";
    auto answers = Laptop(facts);
    answers.devices->set_checking(true);
    answers.devices->set_check_step(facts.check_step);
    auto window = ShowNode(answers, kNow);
    CHECK(window.title == "Checking devices");
    CHECK(window.tone == WindowTone::Running);
    CHECK(Labels(window) == Strings{"Stop"});
    CHECK_FALSE(Says(window.text, "7 of 23"));  // that is below
    REQUIRE(window.check);
    CHECK(window.check->text == "Checking Intel Iris Xe Graphics (OpenCL)");
    CHECK(window.check->count == "7 of 23");
    CHECK(std::abs(window.check->fraction - 7.0f / 23.0f) < 0.001f);

    answers.devices->set_check_step("Intel Iris Xe Graphics (OpenCL): speed");
    window = ShowNode(answers, kNow);
    CHECK(window.check->text == "Measuring Intel Iris Xe Graphics (OpenCL)");
    CHECK(window.check->count.empty());

    answers.devices->set_check_step("");  // it begins
    CHECK(ShowNode(answers, kNow).check->text == "Checking the devices");
}

TEST_CASE("No connection, and connecting", "[window]") {
    auto facts = Working();
    facts.link = {ServerLink::State::NotAnswering, "Deadline Exceeded", kNow - 360};
    auto window = ShowNode(Laptop(facts), kNow);
    CHECK(window.title == "No connection");
    CHECK(window.tone == WindowTone::Caution);
    CHECK(Says(window.text, "cloud.example.com does not answer since 20:52."));
    CHECK(Labels(window) == Strings{"Server settings", "*Try now"});

    facts.link = {ServerLink::State::Connecting, "", kNow};
    window = ShowNode(Laptop(facts), kNow);
    CHECK(window.title == "Connecting");
    CHECK(window.tone == WindowTone::Waiting);
    CHECK(window.actions.empty());
}

TEST_CASE("Signed in, and nothing lent yet", "[window]") {
    auto facts = Working();
    facts.link = {};
    const auto window = ShowNode(Laptop(facts), kNow);
    CHECK(window.title == "Not set up");
    CHECK_FALSE(window.signed_out);
    CHECK(Labels(window) == Strings{"*Choose what you lend"});
    REQUIRE(window.lent.size() == 2);
    CHECK(window.lent[0].amount == "Not lent");  // the node names what it would lend

    facts.device_verified = false;  // a new machine: the check comes first
    const auto fresh = ShowNode(Laptop(facts), kNow);
    CHECK(fresh.title == "Not set up");
    CHECK(Labels(fresh) == Strings{"*Check devices"});
}

TEST_CASE("A machine that the account does not list yet says why", "[window]") {
    auto answers = Laptop(Working());
    answers.status.set_machine_known(false);
    CHECK(ShowNode(answers, kNow).notices.empty());  // it has only just asked
    answers.status.set_machine_problem("This account has too many machines.");
    const auto window = ShowNode(answers, kNow);
    REQUIRE(window.notices.size() == 1);
    CHECK(Says(window.notices[0].text, "too many machines"));
}

TEST_CASE("The window says where the node is when it is closed", "[window]") {
    auto answers = Laptop(Working());
    CHECK(ShowNode(answers, kNow).goes_on == "You can close this window. The node goes on in the background.");
    answers.status.set_has_icon(true);
    CHECK(ShowNode(answers, kNow).goes_on ==
          "You can close this window. The node goes on in the background: its icon is at the clock, among the hidden icons.");
    answers.startable = false;  // of another computer, and so is its clock
    CHECK_FALSE(Says(ShowNode(answers, kNow).goes_on, "clock"));
    answers.node = NodeAnswers::Node::None;
    CHECK(ShowNode(answers, kNow).goes_on.empty());
}

TEST_CASE("No node runs", "[window]") {
    NodeAnswers answers;
    CHECK(ShowNode(answers, kNow).title == "Asking the node");
    CHECK(ShowNode(answers, kNow).actions.empty());
    answers.node = NodeAnswers::Node::None;
    auto window = ShowNode(answers, kNow);
    CHECK_FALSE(window.runs);
    CHECK_FALSE(window.signed_out);
    CHECK(window.title == "The node is not running");
    CHECK(Labels(window) == Strings{"*Start the node"});
    CHECK(window.lent.empty());
    REQUIRE(window.start);  // on every page
    CHECK(window.start->label == "Start");
    CHECK(window.start->action == NodeAction::StartNode);
    CHECK(window.start->enabled);

    answers.doing = NodeAction::StartNode;
    window = ShowNode(answers, kNow);
    CHECK(Labels(window) == Strings{"*Starting..."});
    CHECK_FALSE(window.actions[0].enabled);
    REQUIRE(window.start);
    CHECK(window.start->label == "Starting...");
    CHECK_FALSE(window.start->enabled);
    answers.doing.reset();
    answers.refusal = "The node has no settings file yet.";
    window = ShowNode(answers, kNow);
    REQUIRE(window.notices.size() == 1);
    CHECK(window.notices[0].text == "The node has no settings file yet.");

    // One that this window cannot start
    answers = {};
    answers.node = NodeAnswers::Node::None;
    answers.startable = false;
    window = ShowNode(answers, kNow);
    CHECK(window.title == "The node does not answer");
    CHECK(window.actions.empty());
    CHECK_FALSE(window.start);

    // One that went away while the window was open: nothing old stays
    auto gone = Laptop(Working());
    gone.node = NodeAnswers::Node::None;
    CHECK(ShowNode(gone, kNow).title == "The node is not running");
    CHECK(ShowNode(gone, kNow).ended.empty());
}

TEST_CASE("A restart that the window asked for is no node that went away", "[window]") {
    auto answers = Laptop(Working());
    answers.restarting = true;  // it still answers, on its way out
    CHECK(ShowNode(answers, kNow).title == "The node starts again");
    answers.node = NodeAnswers::Node::None;
    const auto window = ShowNode(answers, kNow);
    CHECK(window.title == "The node starts again");
    CHECK(window.actions.empty());
    CHECK_FALSE(window.runs);
}

TEST_CASE("A node that was told to stop is offered nothing more", "[window]") {
    auto answers = Laptop(Working());
    CHECK_FALSE(ShowNode(answers, kNow).start);  // it runs
    answers.stopping = true;  // it still answers, while it saves a job
    const auto window = ShowNode(answers, kNow);
    CHECK(window.title == "The node stops");
    CHECK(window.actions.empty());
    CHECK_FALSE(window.start);
    CHECK_FALSE(window.runs);
}

TEST_CASE("A slow node keeps what it said, with its time", "[window]") {
    auto answers = Laptop(Working());
    answers.node = NodeAnswers::Node::Late;
    answers.answered_at = kNow - 120;
    const auto window = ShowNode(answers, kNow);
    CHECK(window.title == "Online and free");
    CHECK(window.tone == WindowTone::Caution);
    CHECK(window.late == "The node has not answered since 20:56. This is how it was then.");  // above every page
    CHECK(window.as_of == "as of 20:56");
    CHECK(window.notices.empty());

    answers.node = NodeAnswers::Node::Answers;
    CHECK(ShowNode(answers, kNow).late.empty());
    CHECK(ShowNode(answers, kNow).as_of.empty());
}

TEST_CASE("Times do not go on running from an old answer", "[window]") {
    auto facts = Working();
    facts.jobs = 1;
    facts.reserved_until = kNow + 3600;
    auto answers = Laptop(facts);
    NodeJob job;
    job.id = "job-2";
    job.phase = JobPhase::Training;
    job.started_at = kNow - 600;
    job.epochs = 20;
    job.progress = 0.5;
    answers.jobs = std::vector<NodeJob>{job};
    const auto then = ShowNode(answers, kNow);
    REQUIRE(then.jobs.size() == 1);
    REQUIRE_FALSE(then.jobs[0].facts.empty());

    CHECK(TimeOf(answers, kNow + 1800) == kNow + 1800);
    answers.node = NodeAnswers::Node::Late;
    CHECK(TimeOf(answers, kNow + 1800) == kNow);
    const auto later = ShowNode(answers, kNow + 1800);
    REQUIRE(later.jobs.size() == 1);
    CHECK(later.jobs[0].facts == then.jobs[0].facts);
    answers.answered_at = 0;  // it never did
    CHECK(TimeOf(answers, kNow) == kNow);
}

TEST_CASE("A list that the node does not give", "[window]") {
    const std::string why = "The node that runs here is older than this window. Restart it after the update.";
    auto answers = Laptop(Working());
    answers.devices_problem = answers.jobs_problem = why;
    auto window = ShowNode(answers, kNow);
    REQUIRE(window.notices.size() == 1);  // the same is said once
    CHECK(window.notices[0].text == why + " What you see here is older.");
    CHECK(window.lent.size() == 2);

    answers.devices.reset();
    answers.jobs.reset();
    window = ShowNode(answers, kNow);
    REQUIRE(window.notices.size() == 1);
    CHECK(window.notices[0].text == why);
    CHECK(window.lent_words == "Not known.");  // nobody is asking any more
    CHECK(window.ended_words == "Not known.");
    CHECK(ListWords("", true).empty());
    CHECK(ListWords("", false) == "Asking the node...");
}

TEST_CASE("Before serving is switched off", "[window]") {
    CHECK(AskBeforeServingNothing(0).empty());
    CHECK(Says(AskBeforeServingNothing(1), "The model that this node serves stops answering"));
    CHECK(Says(AskBeforeServingNothing(3), "The 3 models that this node serves stop answering"));
}

TEST_CASE("One thing at a time", "[window]") {
    auto facts = Working();
    facts.link = {ServerLink::State::NotAnswering, "", kNow - 360};
    auto answers = Laptop(facts);
    answers.doing = NodeAction::TryNow;
    const auto window = ShowNode(answers, kNow);
    CHECK(Labels(window) == Strings{"Server settings", "*Asking..."});
    CHECK_FALSE(window.actions[0].enabled);
    CHECK_FALSE(window.actions[1].enabled);
}

TEST_CASE("Signed out", "[window]") {
    auto facts = Working();
    facts.signed_in = false;
    facts.link = {};
    auto answers = Laptop(facts);
    answers.status.set_central_server_status(wire::CONNECTION_STATUS_DISCONNECTED);
    CHECK(ShowNode(answers, kNow).signed_out);

    SignInNow sign_in;
    auto card = ShowSignIn(answers, sign_in, false, kNow);
    CHECK(card.title == "Sign in to lend this machine");
    CHECK(card.server == "cloud.example.com");
    CHECK_FALSE(card.notice);
    CHECK_FALSE(card.shows_code);
    CHECK_FALSE(card.shows_fields);
    CHECK(card.button == "Sign in");
    CHECK(card.button_enabled);
    CHECK(card.other_way == "Use email and password instead");

    sign_in.asked = true;
    card = ShowSignIn(answers, sign_in, false, kNow);
    CHECK(card.button == "Signing in...");
    CHECK_FALSE(card.button_enabled);

    sign_in = {true, false, false, "https://example.test/activate", "BCDF-GHJK", kNow + 560, ""};
    card = ShowSignIn(answers, sign_in, false, kNow);
    CHECK(card.shows_code);
    CHECK(Says(card.code_time, "valid for 9 minutes"));
    CHECK(card.button.empty());

    sign_in = {};
    sign_in.problem = "The code ran out.";
    card = ShowSignIn(answers, sign_in, false, kNow);
    REQUIRE(card.notice);
    CHECK(card.notice->text == "The code ran out.");
    CHECK(card.notice->tone == WindowTone::Bad);
    CHECK(card.button_enabled);

    sign_in = {};
    sign_in.with_password = true;
    card = ShowSignIn(answers, sign_in, false, kNow);
    CHECK(card.shows_fields);
    CHECK_FALSE(card.button_enabled);
    CHECK(ShowSignIn(answers, sign_in, true, kNow).button_enabled);
    CHECK(card.other_way == "Sign in with a code instead");

    // The way to another computer's node is not encrypted
    sign_in = {};
    sign_in.password_allowed = false;
    CHECK(ShowSignIn(answers, sign_in, false, kNow).other_way.empty());
}

TEST_CASE("What was not done shows on every page that can ask for it", "[window]") {
    auto answers = Laptop(Working());
    CHECK(NotDone(answers).empty());
    answers.refusal = "This node cannot start itself again.";
    answers.sign_out_problem = "The sign-in is still in its file.";
    const auto notices = NotDone(answers);
    REQUIRE(notices.size() == 2);
    CHECK(notices[0].text == answers.refusal);
    CHECK(notices[1].text == answers.sign_out_problem);
    CHECK(ShowNode(answers, kNow).notices.size() == 2);
    // Also while it starts again, and on the card after that
    answers.restarting = true;
    CHECK(ShowNode(answers, kNow).notices.size() == 2);
    answers.restarting = false;
    answers.refusal.clear();
    auto card = ShowSignIn(answers, {}, false, kNow);
    REQUIRE(card.notice);
    CHECK(card.notice->text == answers.sign_out_problem);
    SignInNow sign_in;
    sign_in.problem = "The code ran out.";
    card = ShowSignIn(answers, sign_in, false, kNow);
    CHECK(card.notice->text == "The code ran out.");  // the newest thing its owner did
}

TEST_CASE("Nobody loses a job, a reservation or a sign-in without a question", "[window]") {
    using When = StartEntry::When;
    auto facts = Working();
    const auto status = [&] { return StatusOf(facts, kNow); };
    const std::string cost = "Leaving a reservation early lowers this machine's reputation score at the server";
    CHECK(AskBeforeRestart(status(), false).empty());
    CHECK(AskBeforeLendingNothing(status()).empty());
    CHECK(AskBeforeOtherServer(status(), "cloud.example.com") ==
          "The node signs out of cloud.example.com and starts again. Then you sign in at the new server.");
    CHECK_FALSE(Says(AskBeforeSignOut(status(), false), "reputation"));
    CHECK(Says(AskBeforeSignOut(status(), false), "stays chosen for the next sign-in."));
    CHECK(Says(AskBeforeSignOut(status(), true), "for the next sign-in, but for devices on which jobs are not closed in."));
    CHECK(AskBeforeStop(status(), When::ByHand, 0) == "Nobody can reserve this machine until the node is started again.");

    const auto lost = [&] {
        const auto stop = AskBeforeStop(status(), When::ByHand, 0);
        const auto server = AskBeforeOtherServer(status(), "cloud.example.com");
        CHECK(Says(stop, "the person who sent the job is told"));
        CHECK(Says(server, "signs out of cloud.example.com"));
        for (const auto& question : {stop, server, AskBeforeSignOut(status(), false), AskBeforeLendingNothing(status())}) {
            INFO(question);
            CHECK(Says(question, "Somebody uses this machine now"));
            CHECK(Says(question, cost));
            // The way that costs nobody anything, unless it is taken already
            CHECK(Says(question, "go offline instead") == (!facts.offline && question != server));
        }
        return Says(AskBeforeRestart(status(), false), "Somebody uses this machine now");
    };
    facts.jobs = 1;
    CHECK(lost());
    facts.offline = true;
    CHECK(lost());
    facts.offline = false;
    facts.jobs = 0;
    facts.reserved_until = kNow + 600;  // the job is still to come
    CHECK(lost());
    // The server counts a job that ends without a result, and may not miss a node for some seconds
    CHECK(Says(AskBeforeRestart(status(), true), "It lowers this machine's reputation score"));
    CHECK(Says(AskBeforeRestart(status(), false), "It can lower this machine's reputation score"));
    facts.reserved_until = 0;
    facts.in_group = true;
    CHECK(lost());

    facts = Working();
    facts.signed_in = false;
    facts.link = {};
    CHECK(AskBeforeRestart(status(), false).empty());
    CHECK(AskBeforeOtherServer(status(), "cloud.example.com").empty());  // nothing to sign out of
}

TEST_CASE("Who stops the node hears how it comes back", "[window]") {
    using When = StartEntry::When;
    auto facts = Working();
    for (const int jobs : {0, 1}) {
        facts.jobs = jobs;
        const auto node = StatusOf(facts, kNow);
        CHECK_FALSE(Says(AskBeforeStop(node, When::ByHand, 0), "by itself"));
        CHECK(Says(AskBeforeStop(node, When::WithComputer, 0), "The node also starts by itself with the computer."));
        CHECK(Says(AskBeforeStop(node, When::AtSignIn, 0), "The node also starts by itself when you sign in"));
        CHECK(Says(AskBeforeStop(node, {}, 0), "only that one can start it again"));
    }
}

TEST_CASE("A sign-in that ended says why", "[window]") {
    auto facts = Working();
    facts.signed_in = false;
    facts.link = {ServerLink::State::SignInNeeded, "this machine was removed from its account", kNow};
    auto answers = Laptop(facts);
    answers.status.set_central_server_status(wire::CONNECTION_STATUS_AUTH_REQUIRED);
    auto card = ShowSignIn(answers, {}, false, kNow);
    REQUIRE(card.notice);
    CHECK(Says(card.notice->text, "This machine was removed from its account."));

    // While a job trains the overview stays, with the way to the card
    facts.jobs = 1;
    Set(answers, facts);
    const auto window = ShowNode(answers, kNow);
    CHECK_FALSE(window.signed_out);
    CHECK(Labels(window) == Strings{"Go offline", "*Sign in"});
}

TEST_CASE("Numbers and times read as a person writes them", "[words]") {
    CHECK(Grouped(0) == "0");
    CHECK(Grouped(999) == "999");
    CHECK(Grouped(6048) == "6,048");
    CHECK(Grouped(1234567) == "1,234,567");
    CHECK(Took(40) == "40 s");
    CHECK(Took(1860) == "31 min");
    CHECK(Took(7200) == "2 h");
    CHECK(Took(7500) == "2 h 5 min");
    const auto noon = kNow - 8 * 3600 - 58 * 60;
    CHECK(When(noon - 3600, noon) == "Today 11:00");
    CHECK(When(noon - 13 * 3600, noon) == "Yesterday 23:00");
    CHECK(When(noon - 36 * 3600, noon) == "Yesterday 00:00");
    CHECK(When(noon - 72 * 3600, noon) == "24 Dec 12:00");
    CHECK(When(0, noon) == "-");
    CHECK(CodeTime(600) == "10 minutes");
    CHECK(CodeTime(80) == "1 minute");
    CHECK(CodeTime(-5) == "1 minute");
}

TEST_CASE("Only an address of the web is opened in the browser", "[window]") {
    CHECK(OpensInBrowser("https://cloud.example.com/activate"));
    CHECK(OpensInBrowser("http://localhost:8000/activate"));
    for (const char* other : {"", "cloud.example.com/activate", "C:\\Windows\\notepad.exe", "file:///etc/passwd", "ms-settings:"}) {
        CAPTURE(other);
        CHECK_FALSE(OpensInBrowser(other));
    }
}

TEST_CASE("What is known of the server reads the same everywhere", "[words]") {
    wire::GetStatusResponse status;
    CHECK(ServerWords(status).empty());
    status.set_central_server("https://cloud.example.com:443");
    CHECK(ServerWords(status) == "cloud.example.com");
    status.set_central_server_status(wire::CONNECTION_STATUS_CONNECTED);
    CHECK(ServerWords(status) == "cloud.example.com, answers");
    status.set_central_server_status(wire::CONNECTION_STATUS_CONNECTING);
    CHECK(ServerWords(status) == "cloud.example.com, does not answer");
    status.mutable_node()->set_state(wire::NODE_STATE_CONNECTING);
    CHECK(ServerWords(status) == "cloud.example.com, has not answered yet");
}

// ---- the models of the owner's own programs

namespace {

constexpr std::uint64_t kMegabyte = 1024ull * 1024;

wire::ServedModel& Flowers(wire::ListModelsResponse& served) {
    auto& model = *served.add_models();
    model.set_id("model-1");
    model.set_name("Flowers, image classifier");
    model.set_state(wire::MODEL_STATE_ANSWERS);
    model.set_format("cyxmodel");
    model.set_runs_on("Intel Iris Xe Graphics");
    model.set_memory_bytes(412 * kMegabyte);
    model.set_since(kNow - 11 * 3600 - 46 * 60);
    model.set_requests(1284);
    model.set_last_request(kNow - 120);
    model.set_average_ms(8.34);
    model.set_rows_at_once(16);
    auto& input = *model.add_inputs();
    input.set_name("input");
    input.add_shape(1);
    input.add_shape(2);
    return model;
}

wire::ListModelsResponse Serving() {
    wire::ListModelsResponse served;
    served.set_serving(true);
    served.set_address("http://localhost:8082/v1/predict");
    served.set_only_this_machine(true);
    return served;
}

}  // namespace

TEST_CASE("What the node serves, and the memory that models and jobs share", "[models]") {
    auto served = Serving();
    auto& flowers = Flowers(served);
    auto& houses = *served.add_models();
    houses.set_id("model-2");
    houses.set_name("House prices");
    houses.set_state(wire::MODEL_STATE_FAILED);
    houses.set_problem("It uses a plugin node that this node does not have. Serve it from the Engine instead.");
    auto& room = *served.add_rooms();
    room.set_device("Intel Iris Xe Graphics");
    room.set_lent_bytes(6048 * kMegabyte);
    room.set_models_bytes(412 * kMegabyte);
    room.set_jobs_bytes(2900 * kMegabyte);
    room.set_jobs(1);

    auto page = ShowModels(served, true, kNow);
    CHECK(page.text == "Programs on this computer can ask these models. Other computers cannot.");
    CHECK(page.address == "http://localhost:8082/v1/predict");
    CHECK(page.empty.empty());
    REQUIRE(page.models.size() == 2);
    const auto& one = page.models[0];
    CHECK(one.name == "Flowers, image classifier");
    CHECK(one.tone == WindowTone::Good);
    CHECK(one.state == "answers since 09:12");
    CHECK(one.problem.empty());
    CHECK(one.facts == std::vector<std::pair<std::string, std::string>>{{"Format", "CyxWiz model"},
                                                                        {"Runs on", "Intel Iris Xe Graphics"},
                                                                        {"Memory", "about 412 MB"},
                                                                        {"Requests", "1,284, the last one 2 min ago"},
                                                                        {"Time for one", "8.3 ms on average"}});
    CHECK(one.memory_hint == "Reckoned: the model itself, and what a request needs besides, of up to 16 rows at once.");
    CHECK_FALSE(one.example.empty());
    const auto& other = page.models[1];
    CHECK(other.tone == WindowTone::Bad);
    CHECK(other.state == "could not be loaded");
    CHECK(other.problem == houses.problem());
    CHECK(other.facts.empty());
    CHECK(other.example.empty());

    REQUIRE(page.memory.size() == 1);
    const auto& shared = page.memory[0];
    CHECK(shared.device == "Intel Iris Xe Graphics, 6,048 MB");
    CHECK(shared.models.words == "Your models 412 MB");
    CHECK(shared.jobs.words == "The job that trains 2,900 MB");
    CHECK(shared.free.words == "Free 2,736 MB");
    CHECK(std::abs(shared.models.fraction + shared.jobs.fraction + shared.free.fraction - 1.0f) < 0.001f);

    room.set_jobs(2);
    CHECK(ShowModels(served, true, kNow).memory[0].jobs.words == "The 2 jobs 2,900 MB");
    room.set_jobs(0);
    room.set_jobs_bytes(0);
    CHECK(ShowModels(served, true, kNow).memory[0].jobs.words.empty());

    // One that nobody asked yet, one that loads, and an address that others reach
    flowers.set_requests(0);
    page = ShowModels(served, true, kNow);
    CHECK(page.models[0].facts.back() == std::pair<std::string, std::string>{"Requests", "none yet"});
    flowers.set_state(wire::MODEL_STATE_LOADING);
    served.set_only_this_machine(false);
    page = ShowModels(served, true, kNow);
    CHECK(page.models[0].state == "loads");
    CHECK(page.models[0].tone == WindowTone::Waiting);
    CHECK(page.models[0].example.empty());
    CHECK_FALSE(Says(page.text, "Other computers cannot"));
}

TEST_CASE("No model is served", "[models]") {
    auto page = ShowModels(Serving(), true, kNow);
    CHECK(page.text == "No model is served here.");
    CHECK(page.address.empty());
    CHECK(page.models.empty());
    CHECK(page.memory.empty());
    CHECK(page.empty ==
          "The node can train for others at the same time. Only programs on this computer can ask your models.");
    CHECK(page.first.empty());

    page = ShowModels({}, true, kNow);
    CHECK(page.text == "Serving models is switched off in the settings.");
    CHECK(page.first == "Switch on \"Serve models\" in the settings first.");

    wire::ListModelsResponse kept_from_it;  // it is switched on
    kept_from_it.set_problem("A port for the models is not free: 8082, the one programs use (network.http_api_port).");
    page = ShowModels(kept_from_it, true, kNow);
    CHECK(page.text == "This node serves no models: " + kept_from_it.problem());
    CHECK(Says(page.first, "Choose another port in the settings"));
}

TEST_CASE("The example is a command that works as it is", "[models]") {
    auto served = Serving();
    auto& model = Flowers(served);
    model.set_name("Ada's model");
    const std::string address = served.address();
    const std::string json = " -Method Post -ContentType 'application/json; charset=utf-8' -Body ";
    CHECK(ExampleCommand(model, address, true) ==
          "Invoke-RestMethod " + address + json + R"('{"model": "Ada''s model", "input": [[0,0]]}')");
    CHECK(ExampleCommand(model, address, false) ==
          "curl -s " + address + R"( -H 'Content-Type: application/json' -d '{"model": "Ada'\''s model", "input": [[0,0]]}')");

    // A picture is not written out: the shell makes it
    model.set_name("Flowers");
    auto& input = *model.mutable_inputs(0);
    input.clear_shape();
    for (const int size : {1, 224, 224, 3}) input.add_shape(size);
    CHECK(ExampleCommand(model, address, true) ==
          "Invoke-RestMethod " + address + json +
              R"(('{"model": "Flowers", "input": [' + '0,' * 150527 + '0' + '], "shape": [1,224,224,3]}'))");
    CHECK(ExampleCommand(model, address, false) ==
          R"({ printf %s '{"model": "Flowers", "input": ['; yes 0 | head -n 150528 | paste -sd , -; )"
          R"(printf %s '], "shape": [1,224,224,3]}'; } | curl -s )" +
              address + " -H 'Content-Type: application/json' -d @-");

    // Two inputs, by their names
    auto& mask = *model.add_inputs();
    mask.set_name("mask");
    mask.set_example(1);
    mask.add_shape(1);
    mask.add_shape(3);
    CHECK(Says(ExampleCommand(model, address, true), R"("inputs": {"input": {"values": [' + '0,' * 150527 + '0' + '], )"
                                                     R"("shape": [1,224,224,3]}, "mask": [[1,1,1]]}}')"));

    // A language model reads a text
    model.clear_inputs();
    model.add_inputs()->set_name("prompt");
    CHECK(ExampleCommand(model, address, false) ==
          "curl -s http://localhost:8082/v1/completions -H 'Content-Type: application/json' -d "
          R"('{"model": "Flowers", "prompt": "Once upon a time", "max_tokens": 32}')");
    model.set_state(wire::MODEL_STATE_FAILED);
    CHECK(ExampleCommand(model, address, false).empty());
}

TEST_CASE("Who stops the node hears that its models stop answering, at no cost", "[models][window]") {
    auto facts = Working();
    const auto node = StatusOf(facts, kNow);
    const auto words = AskBeforeStop(node, StartEntry::When::ByHand, 2);
    CHECK(words == "Nobody can reserve this machine until the node is started again. The 2 models that it serves stop answering "
                   "your programs.");
    CHECK(Says(AskBeforeStop(node, StartEntry::When::ByHand, 1), "The model that it serves stops answering your programs."));
    CHECK_FALSE(Says(AskBeforeStop(node, StartEntry::When::ByHand, 0), "model"));
    CHECK_FALSE(Says(AskBeforeStopModel("Flowers"), "reputation"));

    auto answers = Laptop(facts);
    CHECK(ShowNode(answers, kNow).models_mark.empty());
    answers.status.set_active_deployments(2);
    CHECK(ShowNode(answers, kNow).models_mark == "2");
}
