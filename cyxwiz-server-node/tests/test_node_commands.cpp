// cyxwiz-node: what each command asks the node, what it prints, and the code it
// ends with, against a node that answers what the case says.
#include "cli/node_commands.h"

#include <catch2/catch_test_macros.hpp>
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <ctime>
#include <mutex>
#include <sstream>

namespace daemon = cyxwiz::daemon;
using namespace cyxwiz::servernode;

namespace {

struct Node final : daemon::DaemonService::Service {
    daemon::GetStatusResponse status;
    daemon::GetDevicesResponse devices;
    daemon::ListJobsResponse jobs;
    std::vector<daemon::LogEntry> log, later;
    std::string refusal;       // of whatever is asked next
    int checks_left = 0;       // answers until the device check is over
    daemon::SetAllocationsRequest lent;
    daemon::DisconnectFromCentralRequest leaving;
    daemon::SignInRequest sign_in;
    daemon::ListJobsRequest jobs_asked;
    daemon::GetLogsRequest log_asked;
    std::string stopped_job;
    std::vector<daemon::SignInWithCodeUpdate> code_way;  // what it says to a sign-in with a code
    int left = 0, signed_out = 0, check_stopped = 0;
    std::atomic<bool> gone{false};
    std::string address;
    std::unique_ptr<grpc::Server> server;

    Node() {
        status.mutable_node()->set_state(daemon::NODE_STATE_ONLINE);
        status.mutable_node()->set_title("Online and free");
        status.mutable_node()->set_text("Ready for the next job.");
        status.set_central_server("https://cloud.example.com:443");
        status.set_central_server_status(daemon::CONNECTION_STATUS_CONNECTED);
        Add(true, "Intel(R) Iris(R) Xe Graphics", true, 8128, 6048, daemon::DEVICE_CHECK_PASSED, "OpenCL", 4333.4);
        Add(false, "11th Gen Intel(R) Core(TM) i5-1135G7", false, 8, 6, daemon::DEVICE_CHECK_NOT_CHECKED, "", 0);
        int port = 0;
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
        address = "127.0.0.1:" + std::to_string(port);
    }
    void ShowsCode(int seconds) {
        auto* code = code_way.emplace_back().mutable_code();
        code->set_address("https://example.test/activate");
        code->set_code("BCDF-GHJK");
        code->set_seconds(seconds);
    }
    void HasNoCodes() {
        auto* end = code_way.emplace_back().mutable_end();
        end->set_no_codes(true);
        end->set_error_message("This CyxWiz service has no codes to sign in with.");
    }
    void Add(bool gpu, const std::string& name, bool enabled, int total, int given, daemon::DeviceCheckResult check,
             const std::string& path, double speed) {
        auto* device = devices.add_devices();
        auto* choice = device->mutable_choice();
        choice->set_device_type(gpu ? daemon::DEVICE_TYPE_GPU : daemon::DEVICE_TYPE_CPU);
        choice->set_device_name(name);
        choice->set_is_enabled(enabled);
        gpu ? choice->set_vram_total_mb(static_cast<std::uint64_t>(total)) : choice->set_cores_total(total);
        gpu ? choice->set_vram_allocated_mb(static_cast<std::uint64_t>(given)) : choice->set_cores_allocated(given);
        device->set_check(check);
        device->set_path(path);
        device->set_tokens_per_second(speed);
    }
    daemon::JobInfo& AddJob(const std::string& name, daemon::JobStatus how, const std::string& reason = "") {
        auto* job = jobs.add_jobs();
        job->set_id("job-" + std::to_string(jobs.jobs_size()));
        job->set_model_name(name);
        job->set_status(how);
        job->set_reason(reason);
        job->set_total_epochs(20);
        job->set_current_epoch(7);
        const auto now = static_cast<std::int64_t>(std::time(nullptr));
        job->set_received_at(now - 1900);
        job->set_started_at(now - 1860);
        if (how != daemon::JOB_STATUS_RUNNING) job->set_ended_at(now);
        return *job;
    }
    template <typename Response>
    grpc::Status Answer(Response* response) {
        response->set_success(refusal.empty());
        response->set_error_message(refusal);
        return grpc::Status::OK;
    }
    grpc::Status GetStatus(grpc::ServerContext*, const daemon::GetStatusRequest*, daemon::GetStatusResponse* out) override {
        if (gone) return {grpc::StatusCode::UNAVAILABLE, "gone"};
        *out = status;
        return grpc::Status::OK;
    }
    grpc::Status GetDevices(grpc::ServerContext*, const daemon::GetDevicesRequest*, daemon::GetDevicesResponse* out) override {
        *out = devices;
        if (checks_left > 0) {
            out->set_checking(true);
            out->set_check_step("Card (OpenCL): " + std::to_string(24 - checks_left) + " of 23 checks");
            if (--checks_left == 0) devices.mutable_devices(1)->set_check(daemon::DEVICE_CHECK_PASSED);
        }
        return grpc::Status::OK;
    }
    grpc::Status CheckDevices(grpc::ServerContext*, const daemon::CheckDevicesRequest* in, daemon::CheckDevicesResponse* out) override {
        check_stopped += in->stop();
        return Answer(out);
    }
    grpc::Status Pause(grpc::ServerContext*, const daemon::PauseRequest* in, daemon::PauseResponse* out) override {
        if (refusal.empty()) status.mutable_node()->set_title(in->paused() ? "Paused by you" : "Online and free");
        return Answer(out);
    }
    grpc::Status SetAllocations(grpc::ServerContext*, const daemon::SetAllocationsRequest* in,
                                daemon::SetAllocationsResponse* out) override {
        lent = *in;
        out->set_connected_to_central(true);
        return Answer(out);
    }
    grpc::Status DisconnectFromCentral(grpc::ServerContext*, const daemon::DisconnectFromCentralRequest* in,
                                       daemon::DisconnectFromCentralResponse* out) override {
        ++left;
        leaving = *in;
        return Answer(out);
    }
    grpc::Status ListJobs(grpc::ServerContext*, const daemon::ListJobsRequest* in, daemon::ListJobsResponse* out) override {
        jobs_asked = *in;
        for (const auto& job : jobs.jobs()) {
            if (!in->include_completed() && job.ended_at() > 0) continue;
            if (in->limit() == 0 || out->jobs_size() < in->limit()) *out->add_jobs() = job;
        }
        return grpc::Status::OK;
    }
    grpc::Status CancelJob(grpc::ServerContext*, const daemon::CancelJobRequest* in, daemon::CancelJobResponse* out) override {
        stopped_job = in->job_id();
        return Answer(out);
    }
    grpc::Status GetLogs(grpc::ServerContext*, const daemon::GetLogsRequest* in, daemon::GetLogsResponse* out) override {
        log_asked = *in;
        for (const auto& line : log) *out->add_entries() = line;
        return grpc::Status::OK;
    }
    grpc::Status StreamLogs(grpc::ServerContext* context, const daemon::StreamLogsRequest*,
                            grpc::ServerWriter<daemon::LogEntry>* writer) override {
        for (const auto& line : later) writer->Write(line);
        while (!context->IsCancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return grpc::Status::OK;
    }
    grpc::Status SignIn(grpc::ServerContext*, const daemon::SignInRequest* in, daemon::SignInResponse* out) override {
        sign_in = *in;
        return Answer(out);
    }
    grpc::Status SignInWithCode(grpc::ServerContext*, const daemon::SignInWithCodeRequest*,
                                grpc::ServerWriter<daemon::SignInWithCodeUpdate>* writer) override {
        for (const auto& update : code_way) writer->Write(update);
        return gone ? grpc::Status(grpc::StatusCode::UNAVAILABLE, "gone") : grpc::Status::OK;
    }
    grpc::Status SignOut(grpc::ServerContext*, const daemon::SignOutRequest*, daemon::SignOutResponse* out) override {
        ++signed_out;
        out->set_problem(refusal);
        return grpc::Status::OK;
    }
    grpc::Status Shutdown(grpc::ServerContext*, const daemon::ShutdownRequest*, daemon::ShutdownResponse* out) override {
        gone = true;
        return Answer(out);
    }
};

struct Result {
    int code;
    std::string out, err;
};

Result Ran(const Node* node, std::vector<std::string> arguments, std::vector<std::string> typed = {},
           std::function<bool()> interrupted = [] { return false; }) {
    if (node) {
        arguments.insert(arguments.begin(), {"--node", node->address});
    }
    std::ostringstream out, err;
    size_t next = 0;
    const int code = cli::Run(arguments, {out, err,
                                          [&](const std::string&, bool) -> std::optional<std::string> {
                                              return next < typed.size() ? std::optional(typed[next++]) : std::nullopt;
                                          },
                                          std::move(interrupted)});
    return {code, out.str(), err.str()};
}

bool Has(const std::string& text, const std::string& part) {
    INFO(text);
    const bool has = text.find(part) != std::string::npos;
    CHECK(has);
    return has;
}

}  // namespace

TEST_CASE("status says what the window says, and what is lent", "[commands]") {
    Node node;
    node.AddJob("Flowers", daemon::JOB_STATUS_COMPLETED);
    const auto shown = Ran(&node, {"status"});
    CHECK(shown.code == cli::kDone);
    Has(shown.out, "Online and free\n  Ready for the next job.\n");
    Has(shown.out, "Server     cloud.example.com, answers\n");
    Has(shown.out, "Lending    Intel(R) Iris(R) Xe Graphics, 6,048 MB\n");
    Has(shown.out, "Last job   Flowers: Finished (");
    Has(shown.out, ", 31 min)");
    CHECK(shown.err.empty());

    node.status.mutable_node()->set_next_step("Sign in again.");
    node.devices.mutable_devices(0)->mutable_choice()->set_is_enabled(false);
    const auto idle = Ran(&node, {"status"});
    Has(idle.out, "  Sign in again.\n");
    Has(idle.out, "Lending    nothing\n");

    node.status.set_central_server_status(daemon::CONNECTION_STATUS_REFUSED);
    Has(Ran(&node, {"status"}).out, "cloud.example.com, refuses this node\n");
    node.status.set_central_server_status(daemon::CONNECTION_STATUS_CONNECTING);
    Has(Ran(&node, {"status"}).out, "cloud.example.com, does not answer\n");

    // Signed out: the choice stays for the next sign-in, and nobody has the use of it
    node.status.mutable_node()->set_state(daemon::NODE_STATE_SIGNED_OUT);
    node.status.mutable_node()->set_next_step("Sign in with your CyxWiz account.");
    node.devices.mutable_devices(0)->mutable_choice()->set_is_enabled(true);
    const auto out = Ran(&node, {"status"});
    Has(out.out, "  Sign in with your CyxWiz account: cyxwiz-node sign-in\n");
    Has(out.out, "Chosen     Intel(R) Iris(R) Xe Graphics, 6,048 MB\n");
}

TEST_CASE("--json is the node's whole answer", "[commands]") {
    Node node;
    node.AddJob("Flowers", daemon::JOB_STATUS_FAILED, "The device ran out of memory.");
    const auto status = nlohmann::json::parse(Ran(&node, {"status", "--json"}).out);
    CHECK(status["node"]["title"] == "Online and free");
    CHECK(status["node"]["state"] == "NODE_STATE_ONLINE");
    const auto devices = nlohmann::json::parse(Ran(&node, {"--json", "devices"}).out);
    CHECK(devices["devices"][1]["choice"]["isEnabled"] == false);  // also what is false or 0
    const auto jobs = nlohmann::json::parse(Ran(&node, {"jobs", "--json"}).out);
    CHECK(jobs["jobs"][0]["reason"] == "The device ran out of memory.");
}

TEST_CASE("devices lists each with its check, its speed and what is lent", "[commands]") {
    Node node;
    const auto shown = Ran(&node, {"devices"});
    CHECK(shown.code == cli::kDone);
    Has(shown.out, "1   Intel(R) Iris(R) Xe Graphics           Checked (OpenCL)   4,333 tokens/s   6,048 MB\n");
    Has(shown.out, "2   11th Gen Intel(R) Core(TM) i5-1135G7   Not checked        -                no\n");

    node.devices.mutable_devices(0)->set_check(daemon::DEVICE_CHECK_FAILED);
    node.devices.mutable_devices(0)->set_problem("The result of MatMul was wrong.");
    const auto failed = Ran(&node, {"devices"});
    Has(failed.out, "Failed its check");
    Has(failed.out, "Intel(R) Iris(R) Xe Graphics: The result of MatMul was wrong.\n");
}

TEST_CASE("lend changes one device and sends the whole choice", "[commands]") {
    Node node;
    SECTION("the processor, some of its threads") {
        const auto done = Ran(&node, {"lend", "cpu", "--threads", "4"});
        CHECK(done.err == "");
        CHECK(done.code == cli::kDone);
        REQUIRE(node.lent.allocations_size() == 2);
        CHECK(node.lent.allocations(0).is_enabled());
        CHECK(node.lent.allocations(0).vram_allocated_mb() == 6048);
        CHECK(node.lent.allocations(1).is_enabled());
        CHECK(node.lent.allocations(1).cores_allocated() == 4);
        CHECK(node.lent.jwt_token().empty());  // the node's own sign-in
        Has(done.out, "4 of 8 threads");
    }
    SECTION("a part of its name, in several words") {
        CHECK(Ran(&node, {"lend", "iris(r)", "xe", "--memory=2000"}).code == cli::kDone);
        CHECK(node.lent.allocations(0).vram_allocated_mb() == 2000);
        CHECK_FALSE(node.lent.allocations(1).is_enabled());
    }
    SECTION("a number in its name") {
        node.devices.mutable_devices(0)->mutable_choice()->set_device_name("NVIDIA GeForce RTX 3090");
        CHECK(Ran(&node, {"lend", "3090"}).code == cli::kDone);
        CHECK(node.lent.allocations(0).is_enabled());
    }
    SECTION("its number") {
        CHECK(Ran(&node, {"lend", "2"}).code == cli::kDone);
        CHECK(node.lent.allocations(1).cores_allocated() == 6);  // what the node proposes
    }
    SECTION("one of two not any more") {
        node.devices.mutable_devices(1)->mutable_choice()->set_is_enabled(true);
        const auto done = Ran(&node, {"lend", "gpu", "off"});
        CHECK(done.code == cli::kDone);
        CHECK_FALSE(node.lent.allocations(0).is_enabled());
        CHECK(node.lent.allocations(1).is_enabled());
        CHECK(node.left == 0);
    }
    SECTION("the last one: the node leaves") {
        const auto done = Ran(&node, {"lend", "gpu", "off"});
        CHECK(done.code == cli::kDone);
        CHECK(node.left == 1);
        CHECK(node.lent.allocations().empty());
        REQUIRE(node.leaving.allocations_size() == 2);  // what the node remembers from then on
        CHECK_FALSE(node.leaving.allocations(0).is_enabled());
        CHECK_FALSE(node.leaving.allocations(1).is_enabled());
    }
    SECTION("the node says no") {
        node.refusal = "Sign in before you lend this machine.";
        const auto refused = Ran(&node, {"lend", "gpu"});
        CHECK(refused.code == cli::kRefused);
        CHECK(refused.err == "Sign in before you lend this machine.\n");
        CHECK(refused.out.empty());
    }
}

TEST_CASE("A mistake is said, asks the node for nothing, and ends with 2", "[commands]") {
    Node node;
    node.Add(true, "Intel(R) UHD Graphics 630", false, 4096, 3072, daemon::DEVICE_CHECK_PASSED, "OpenCL", 0);
    const std::vector<std::pair<std::vector<std::string>, std::string>> mistakes = {
        {{"lend"}, "Which device?"},
        {{"lend", "gpu"}, "Several devices fit"},
        {{"lend", "radeon"}, "No device of this machine is called \"radeon\""},
        {{"lend", "9"}, "There is no device 9"},
        {{"lend", "cpu", "--memory", "100"}, "--memory is for a graphics card"},
        {{"lend", "1", "--threads", "2"}, "--threads is for the processor"},
        {{"lend", "1", "--memory", "9000"}, "has 8,128 MB"},
        {{"lend", "cpu", "--threads", "9"}, "has 8 threads"},
        {{"lend", "cpu", "--threads", "0"}, "whole number, 1 or more"},
        {{"lend", "cpu", "--threads", "4x"}, "whole number, 1 or more"},
        {{"lend", "cpu", "off", "--threads", "4"}, "off goes without"},
        {{"jobs", "--last"}, "--last needs a value"},
        {{"logs", "--level", "loud"}, "--level is debug, info, warning or error"},
        {{"status", "--now"}, "status has no option --now"},
        {{"status", "now"}, "status does not take \"now\""},
        {{"stop", "--now=yes"}, "--now takes no value"},
        {{"halt"}, "There is no command \"halt\""},
        {{"status", "--quick"}, "There is no option --quick"}};
    for (const auto& [arguments, words] : mistakes) {
        const auto result = Ran(&node, arguments);
        INFO(arguments.front() << ": " << result.err);
        CHECK(result.code == cli::kWrongUse);
        Has(result.err, words);
        CHECK(result.out.empty());
    }
    CHECK(node.lent.allocations().empty());
    CHECK_FALSE(node.gone);
    CHECK(Ran(nullptr, {}).code == cli::kWrongUse);
    const auto help = Ran(nullptr, {"help"});
    CHECK(help.code == cli::kDone);
    Has(help.out, "check-devices");
}

TEST_CASE("jobs says how each one ended, and why", "[commands]") {
    Node node;
    node.AddJob("Digits", daemon::JOB_STATUS_RUNNING);
    node.AddJob("Speech commands", daemon::JOB_STATUS_CANCELLED, "The reservation ended.");
    node.AddJob("", daemon::JOB_STATUS_FAILED, "It needs 9.2 GB, you lend 5.9 GB.").set_started_at(0);
    const auto shown = Ran(&node, {"jobs", "--last", "3"});
    CHECK(node.jobs_asked.limit() == 3);
    CHECK(node.jobs_asked.include_completed());
    Has(shown.out, "Digits            31 min   Training, epoch 7 of 20\n");
    Has(shown.out, "Speech commands   31 min   Stopped: The reservation ended.\n");
    Has(shown.out, "job-3             -        Failed: It needs 9.2 GB, you lend 5.9 GB.\n");
    node.jobs.Clear();
    CHECK(Ran(&node, {"jobs"}).out == "No job yet.\n");
}

TEST_CASE("logs prints the last lines, and follows until Ctrl+C", "[commands]") {
    Node node;
    daemon::LogEntry line;
    line.set_timestamp(std::time(nullptr));
    line.set_level("warning");
    line.set_message("The disk is nearly full");
    node.log = {line};
    line.set_message("and now it is full");
    node.later = {line};
    const auto shown = Ran(&node, {"logs", "--level", "warning"});
    CHECK(node.log_asked.level_filter() == "warning");
    Has(shown.out, "Warning   The disk is nearly full\n");
    CHECK(shown.out.find("and now") == std::string::npos);

    const auto start = std::chrono::steady_clock::now();
    const auto followed = Ran(&node, {"logs", "--follow", "--json"}, {}, [&] {
        return std::chrono::steady_clock::now() - start > std::chrono::seconds(1);
    });
    CHECK(followed.code == cli::kDone);
    CHECK(std::count(followed.out.begin(), followed.out.end(), '\n') == 2);  // one line each, for a script
    CHECK(nlohmann::json::parse(followed.out.substr(followed.out.find('\n')))["message"] == "and now it is full");
}

TEST_CASE("pause and resume show the state they led to", "[commands]") {
    Node node;
    Has(Ran(&node, {"pause"}).out, "Paused by you\n");
    Has(Ran(&node, {"resume"}).out, "Online and free\n");
    node.refusal = "There is nothing to pause.";
    CHECK(Ran(&node, {"pause"}).code == cli::kRefused);
}

TEST_CASE("check-devices waits for the result", "[commands]") {
    Node node;
    node.checks_left = 3;
    const auto shown = Ran(&node, {"check-devices"});
    CHECK(shown.code == cli::kDone);
    CHECK(shown.out.find("  Card (OpenCL)\n") == shown.out.rfind("  Card (OpenCL)\n"));  // once, not for each test
    Has(shown.out, "Checked (");
    CHECK(shown.out.find("Not checked") == std::string::npos);

    node.devices.set_check_problem("The device check was stopped.");
    const auto stopped = Ran(&node, {"check-devices"});
    CHECK(stopped.code == cli::kRefused);
    CHECK(stopped.err == "The device check was stopped.\n");
    CHECK(node.check_stopped == 0);
    CHECK(Ran(&node, {"check-devices", "--stop"}).code == cli::kDone);
    CHECK(node.check_stopped == 1);
    node.checks_left = 1000;  // Ctrl+C: a script must not go on as if it had passed
    CHECK(Ran(&node, {"check-devices"}, {}, [] { return true; }).code == cli::kRefused);
}

TEST_CASE("sign-in shows a code, and then who allowed it", "[commands]") {
    Node node;
    node.ShowsCode(600);
    auto* end = node.code_way.emplace_back().mutable_end();
    end->set_success(true);
    end->set_account("ada@example.test");
    const auto done = Ran(&node, {"sign-in"});
    CHECK(done.code == cli::kDone);
    CHECK(done.out ==
          "Open  https://example.test/activate\n"
          "Code  BCDF-GHJK\n"
          "\n"
          "Waiting for you to allow this machine (10 minutes)...\n"
          "Signed in as ada@example.test.\n"
          "Online and free\n"
          "  Ready for the next job.\n");
    CHECK(node.sign_in.email().empty());  // it asked for no password

    end->set_success(false);
    end->set_error_message("This machine was refused on the website.");
    const auto refused = Ran(&node, {"sign-in"});
    CHECK(refused.code == cli::kRefused);
    CHECK(refused.err == "This machine was refused on the website.\n");

    node.code_way.pop_back();
    node.gone = true;  // in the middle of it
    CHECK(Ran(&node, {"sign-in"}).code == cli::kNoNode);
    // Nothing secret crosses: another machine is no wrong use, there is only no node
    CHECK(Ran(nullptr, {"sign-in", "--node", "nobody.invalid:50054"}).code == cli::kNoNode);
}

TEST_CASE("Where a service has no codes, sign-in goes on with the password", "[commands]") {
    Node node;
    node.HasNoCodes();
    const auto done = Ran(&node, {"sign-in"}, {"ada@example.test", "a secret"});
    CHECK(done.code == cli::kDone);
    CHECK(node.sign_in.password() == "a secret");
    Has(done.out, "This CyxWiz service has no codes to sign in with. It takes your email and password.\n"
                  "Your CyxWiz account at cloud.example.com\n");

    node.sign_in.Clear();
    const std::string instead = "This CyxWiz service has no codes to sign in with. "
                                "Use your email and password: cyxwiz-node sign-in --password\n";
    const auto nobody = Ran(&node, {"sign-in"});  // to type
    CHECK(nobody.code == cli::kRefused);
    CHECK(nobody.err == instead);
    const auto script = Ran(&node, {"sign-in", "--json"}, {"ada@example.test", "a secret"});
    CHECK(script.code == cli::kRefused);
    CHECK(script.err == instead);
    CHECK(node.sign_in.email().empty());
}

TEST_CASE("sign-in --password asks for it, and only on the node's own machine", "[commands]") {
    Node node;
    const auto done = Ran(&node, {"sign-in", "--password"}, {"ada@example.test", "a secret"});
    CHECK(done.code == cli::kDone);
    CHECK(node.sign_in.email() == "ada@example.test");
    CHECK(node.sign_in.password() == "a secret");
    Has(done.out, "Your CyxWiz account at cloud.example.com\n");
    Has(done.out, "Signed in as ada@example.test.\n");
    CHECK(done.out.find("a secret") == std::string::npos);

    node.sign_in.Clear();
    CHECK(Ran(&node, {"sign-in", "--password"}, {}).code == cli::kWrongUse);  // nobody is there to type
    CHECK(Ran(&node, {"sign-in", "--password"}, {"ada@example.test", ""}).code == cli::kWrongUse);
    CHECK(Ran(&node, {"sign-in", "--password=a secret"}).code == cli::kWrongUse);  // every user of the machine could read it
    CHECK(Ran(nullptr, {"sign-in", "--password", "--node", "10.0.0.5:50054"}, {"ada@example.test", "a secret"}).code == cli::kWrongUse);
    const auto stopped = Ran(&node, {"sign-in", "--password"}, {"ada@example.test", "a sec"}, [] { return true; });  // Ctrl+C
    CHECK(stopped.code == cli::kRefused);
    CHECK(stopped.err == "Not signed in.\n");
    CHECK(node.sign_in.email().empty());

    node.refusal = "That password doesn't match this email. Try again, or reset it on the website.";
    const auto refused = Ran(&node, {"sign-in", "--password"}, {"ada@example.test", "wrong"});
    CHECK(refused.code == cli::kRefused);
    CHECK(refused.err == node.refusal + "\n");
}

TEST_CASE("sign-out says when the sign-in is still on the disk", "[commands]") {
    Node node;
    CHECK(Ran(&node, {"sign-out"}).code == cli::kDone);
    node.refusal = "The sign-in is still in its file.";
    CHECK(Ran(&node, {"sign-out"}).code == cli::kRefused);
    CHECK(node.signed_out == 2);
}

TEST_CASE("stop-job takes the one that runs, and asks when there are two", "[commands]") {
    Node node;
    CHECK(Ran(&node, {"stop-job"}).err == "No job runs here.\n");
    node.AddJob("Earlier", daemon::JOB_STATUS_COMPLETED);
    node.AddJob("Digits", daemon::JOB_STATUS_RUNNING);
    CHECK(Ran(&node, {"stop-job"}).code == cli::kDone);
    CHECK(node.stopped_job == "job-2");
    node.AddJob("Second", daemon::JOB_STATUS_RUNNING);
    node.stopped_job.clear();
    const auto which = Ran(&node, {"stop-job"});
    CHECK(which.code == cli::kWrongUse);
    Has(which.err, "job-3  Second");
    CHECK(node.stopped_job.empty());
    CHECK(Ran(&node, {"stop-job", "job-3"}).code == cli::kDone);
    CHECK(node.stopped_job == "job-3");
}

TEST_CASE("stop leaves a job alone unless it is told", "[commands]") {
    Node node;
    node.status.mutable_node()->set_state(daemon::NODE_STATE_TRAINING);
    node.status.mutable_node()->set_text("This machine is reserved until 21:40.");
    const auto refused = Ran(&node, {"stop"});
    CHECK(refused.code == cli::kRefused);
    Has(refused.err, "This machine is reserved until 21:40.\n");
    CHECK_FALSE(node.gone);
    const auto stopped = Ran(&node, {"stop", "--now"});
    CHECK(stopped.code == cli::kDone);
    CHECK(stopped.out == "The node has stopped.\n");
}

TEST_CASE("Without a node every command ends with 3", "[commands]") {
    for (const char* command : {"status", "devices", "jobs", "logs", "pause", "stop", "check-devices"}) {
        const auto result = Ran(nullptr, {command, "--node", "127.0.0.1:1"});
        INFO(command << ": " << result.err);
        CHECK(result.code == cli::kNoNode);
        CHECK(result.err.find("No node runs") != std::string::npos);
    }
}

TEST_CASE("Numbers and times read as a person writes them", "[commands]") {
    CHECK(cli::Grouped(0) == "0");
    CHECK(cli::Grouped(999) == "999");
    CHECK(cli::Grouped(6048) == "6,048");
    CHECK(cli::Grouped(1234567) == "1,234,567");
    CHECK(cli::Took(40) == "40 s");
    CHECK(cli::Took(1860) == "31 min");
    CHECK(cli::Took(7200) == "2 h");
    CHECK(cli::Took(7500) == "2 h 5 min");
    std::tm noon{};
    noon.tm_year = 126, noon.tm_mon = 11, noon.tm_mday = 27, noon.tm_hour = 12, noon.tm_isdst = -1;
    const auto now = static_cast<std::int64_t>(std::mktime(&noon));
    CHECK(cli::When(now - 3600, now) == "Today 11:00");
    CHECK(cli::When(now - 13 * 3600, now) == "Yesterday 23:00");
    CHECK(cli::When(now - 36 * 3600, now) == "Yesterday 00:00");
    CHECK(cli::When(now - 72 * 3600, now) == "24 Dec 12:00");
    CHECK(cli::When(0, now) == "-");
}
