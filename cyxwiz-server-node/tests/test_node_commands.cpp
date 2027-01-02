// cyxwiz-node: what each command asks the node, what it prints, and the code it
// ends with, against a node that answers what the case says.
#include "cli/node_commands.h"
#include "core/node_status.h"
#include "core/start_by_hand.h"

#include <catch2/catch_test_macros.hpp>
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>

namespace wire = cyxwiz::daemon;
using namespace cyxwiz::servernode;
namespace fs = std::filesystem;

namespace {

struct Node final : wire::DaemonService::Service {
    wire::GetStatusResponse status;
    wire::GetDevicesResponse devices;
    wire::ListJobsResponse jobs;
    std::vector<wire::LogEntry> log, later;
    bool stops = false;        // after the last line of `later`
    std::string refusal;       // of whatever is asked next
    wire::GetConfigResponse config;
    wire::SetConfigRequest settings;  // of the last change
    std::string settings_problem;
    std::uint64_t path_has_mb = 8128;  // of the card's memory
    int checks_left = 0;       // answers until the device check is over
    wire::SetAllocationsRequest lent;
    wire::DisconnectFromCentralRequest leaving;
    wire::SignInRequest sign_in;
    wire::ListJobsRequest jobs_asked;
    wire::GetLogsRequest log_asked;
    std::string stopped_job, stopped_model;
    wire::ListModelsResponse models;
    std::vector<wire::SignInWithCodeUpdate> code_way;  // what it says to a sign-in with a code
    int left = 0, signed_out = 0, check_stopped = 0;
    std::atomic<bool> gone{false};
    std::string address;
    std::unique_ptr<grpc::Server> server;

    Node() {
        status.mutable_node()->set_state(wire::NODE_STATE_ONLINE);
        status.mutable_node()->set_title("Online and free");
        status.mutable_node()->set_text("Ready for the next job.");
        status.set_central_server("https://cloud.example.com:443");
        status.set_central_server_status(wire::CONNECTION_STATUS_CONNECTED);
        Add(true, "Intel(R) Iris(R) Xe Graphics", true, 8128, 6048, wire::DEVICE_CHECK_PASSED, "OpenCL", 4333.4);
        Add(false, "11th Gen Intel(R) Core(TM) i5-1135G7", false, 8, 6, wire::DEVICE_CHECK_NOT_CHECKED, "", 0);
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
    void Add(bool gpu, const std::string& name, bool enabled, int total, int given, wire::DeviceCheckResult check,
             const std::string& path, double speed) {
        auto* device = devices.add_devices();
        auto* choice = device->mutable_choice();
        choice->set_device_type(gpu ? wire::DEVICE_TYPE_GPU : wire::DEVICE_TYPE_CPU);
        choice->set_device_name(name);
        choice->set_is_enabled(enabled);
        gpu ? choice->set_vram_total_mb(static_cast<std::uint64_t>(total)) : choice->set_cores_total(total);
        gpu ? choice->set_vram_allocated_mb(static_cast<std::uint64_t>(given)) : choice->set_cores_allocated(given);
        if (gpu) device->set_memory_for_jobs_mb(choice->vram_allocated_mb());
        device->set_check(check);
        device->set_path(path);
        device->set_tokens_per_second(speed);
    }
    wire::JobInfo& AddJob(const std::string& name, wire::JobStatus how, const std::string& reason = "") {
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
        if (how != wire::JOB_STATUS_RUNNING) job->set_ended_at(now);
        return *job;
    }
    template <typename Response>
    grpc::Status Answer(Response* response) {
        response->set_success(refusal.empty());
        response->set_error_message(refusal);
        return grpc::Status::OK;
    }
    grpc::Status GetStatus(grpc::ServerContext*, const wire::GetStatusRequest*, wire::GetStatusResponse* out) override {
        if (gone) return {grpc::StatusCode::UNAVAILABLE, "gone"};
        *out = status;
        return grpc::Status::OK;
    }
    grpc::Status GetDevices(grpc::ServerContext*, const wire::GetDevicesRequest*, wire::GetDevicesResponse* out) override {
        *out = devices;
        if (checks_left > 0) {
            out->set_checking(true);
            out->set_check_step("Card (OpenCL): " + std::to_string(24 - checks_left) + " of 23 checks");
            if (--checks_left == 0) devices.mutable_devices(1)->set_check(wire::DEVICE_CHECK_PASSED);
        }
        return grpc::Status::OK;
    }
    grpc::Status CheckDevices(grpc::ServerContext*, const wire::CheckDevicesRequest* in, wire::CheckDevicesResponse* out) override {
        check_stopped += in->stop();
        return Answer(out);
    }
    grpc::Status SetOffline(grpc::ServerContext*, const wire::SetOfflineRequest* in, wire::SetOfflineResponse* out) override {
        if (refusal.empty()) status.mutable_node()->set_title(in->offline() ? "Offline, by your choice" : "Online and free");
        return Answer(out);
    }
    grpc::Status GetConfig(grpc::ServerContext*, const wire::GetConfigRequest*, wire::GetConfigResponse* out) override {
        *out = config;
        return grpc::Status::OK;
    }
    grpc::Status SetConfig(grpc::ServerContext*, const wire::SetConfigRequest* in, wire::SetConfigResponse* out) override {
        settings = *in;
        out->set_problem(settings_problem);
        return Answer(out);
    }
    grpc::Status SetAllocations(grpc::ServerContext*, const wire::SetAllocationsRequest* in,
                                wire::SetAllocationsResponse* out) override {
        lent = *in;
        for (int i = 0; refusal.empty() && i < in->allocations_size(); ++i) {
            auto* device = devices.mutable_devices(i);
            *device->mutable_choice() = in->allocations(i);
            device->set_memory_for_jobs_mb(std::min(in->allocations(i).vram_allocated_mb(), path_has_mb));
        }
        out->set_connected_to_central(true);
        return Answer(out);
    }
    grpc::Status DisconnectFromCentral(grpc::ServerContext*, const wire::DisconnectFromCentralRequest* in,
                                       wire::DisconnectFromCentralResponse* out) override {
        ++left;
        leaving = *in;
        return Answer(out);
    }
    grpc::Status ListJobs(grpc::ServerContext*, const wire::ListJobsRequest* in, wire::ListJobsResponse* out) override {
        jobs_asked = *in;
        for (const auto& job : jobs.jobs()) {
            if (!in->include_completed() && job.ended_at() > 0) continue;
            if (in->limit() == 0 || out->jobs_size() < in->limit()) *out->add_jobs() = job;
        }
        return grpc::Status::OK;
    }
    grpc::Status CancelJob(grpc::ServerContext*, const wire::CancelJobRequest* in, wire::CancelJobResponse* out) override {
        stopped_job = in->job_id();
        return Answer(out);
    }
    grpc::Status ListModels(grpc::ServerContext*, const wire::ListModelsRequest*, wire::ListModelsResponse* out) override {
        *out = models;
        return grpc::Status::OK;
    }
    grpc::Status StopModel(grpc::ServerContext*, const wire::StopModelRequest* in, wire::StopModelResponse* out) override {
        stopped_model = in->model();
        out->set_memory_bytes(412ull << 20);
        return Answer(out);
    }
    grpc::Status GetLogs(grpc::ServerContext*, const wire::GetLogsRequest* in, wire::GetLogsResponse* out) override {
        log_asked = *in;
        for (const auto& line : log) *out->add_entries() = line;
        return grpc::Status::OK;
    }
    grpc::Status StreamLogs(grpc::ServerContext* context, const wire::StreamLogsRequest*,
                            grpc::ServerWriter<wire::LogEntry>* writer) override {
        for (const auto& line : later) writer->Write(line);
        while (!stops && !context->IsCancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return grpc::Status::OK;
    }
    grpc::Status SignIn(grpc::ServerContext*, const wire::SignInRequest* in, wire::SignInResponse* out) override {
        sign_in = *in;
        return Answer(out);
    }
    grpc::Status SignInWithCode(grpc::ServerContext*, const wire::SignInWithCodeRequest*,
                                grpc::ServerWriter<wire::SignInWithCodeUpdate>* writer) override {
        for (const auto& update : code_way) writer->Write(update);
        return gone ? grpc::Status(grpc::StatusCode::UNAVAILABLE, "gone") : grpc::Status::OK;
    }
    grpc::Status SignOut(grpc::ServerContext*, const wire::SignOutRequest*, wire::SignOutResponse* out) override {
        ++signed_out;
        out->set_problem(refusal);
        return grpc::Status::OK;
    }
    grpc::Status Shutdown(grpc::ServerContext*, const wire::ShutdownRequest*, wire::ShutdownResponse* out) override {
        gone = true;
        return Answer(out);
    }
};

// What the system starts by itself, without one
struct Entry final : core::StartWithComputer {
    core::StartEntry entry;
    int written = 0, removed = 0, started = 0;
    std::string refusal;
    std::function<void()> start = [] {};
    fs::path programs;

    core::StartEntry Now() override { return entry; }
    void On(const core::NodeStart& how) override {
        if (!refusal.empty()) throw std::runtime_error(refusal);
        if (entry.start == how && entry.when == core::StartEntry::When::AtSignIn) return;
        ++written;
        entry = {core::StartEntry::When::AtSignIn, how, "", ""};
    }
    std::string Off() override {
        ++removed;
        entry = {};
        return "Something else stays on.";
    }
    void StartNow() override {
        ++started;
        start();
    }
};

struct Result {
    int code;
    std::string out, err;
};

Result Ran(const Node* node, std::vector<std::string> arguments, std::vector<std::string> typed = {},
           std::function<bool()> interrupted = [] { return false; }, Entry* entry = nullptr) {
    if (node) {
        arguments.insert(arguments.begin(), {"--node", node->address});
    }
    std::ostringstream out, err;
    size_t next = 0;
    const int code = cli::Run(arguments, {out, err,
                                          [&](const std::string&, bool) -> std::optional<std::string> {
                                              return next < typed.size() ? std::optional(typed[next++]) : std::nullopt;
                                          },
                                          std::move(interrupted), entry, entry ? entry->programs : fs::path()});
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
    node.AddJob("Flowers", wire::JOB_STATUS_COMPLETED);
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

    node.status.mutable_node()->set_notice("Blender uses 46% of the graphics card.");
    Has(Ran(&node, {"status"}).out, "  Blender uses 46% of the graphics card.\n  Sign in again.\n");
    node.status.mutable_node()->clear_notice();

    node.status.set_central_server_status(wire::CONNECTION_STATUS_REFUSED);
    Has(Ran(&node, {"status"}).out, "cloud.example.com, refuses this node\n");
    node.status.set_central_server_status(wire::CONNECTION_STATUS_CONNECTING);
    Has(Ran(&node, {"status"}).out, "cloud.example.com, does not answer\n");

    // Signed out: the choice stays for the next sign-in, and nobody has the use of it
    node.status.mutable_node()->set_state(wire::NODE_STATE_SIGNED_OUT);
    node.status.mutable_node()->set_next_step("Sign in with your CyxWiz account.");
    node.status.mutable_node()->set_step(wire::NODE_STEP_SIGN_IN);
    node.devices.mutable_devices(0)->mutable_choice()->set_is_enabled(true);
    const auto out = Ran(&node, {"status"});
    Has(out.out, "  Sign in with your CyxWiz account: cyxwiz-node sign-in\n");
    Has(out.out, "Chosen     Intel(R) Iris(R) Xe Graphics, 6,048 MB\n");
}

TEST_CASE("--json is the node's whole answer", "[commands]") {
    Node node;
    node.AddJob("Flowers", wire::JOB_STATUS_FAILED, "The device ran out of memory.");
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

    node.devices.mutable_devices(0)->set_check(wire::DEVICE_CHECK_FAILED);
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
    SECTION("more than jobs can use of it") {
        node.path_has_mb = 7000;
        const auto done = Ran(&node, {"lend", "gpu", "--memory", "8000"});
        CHECK(node.lent.allocations(0).vram_allocated_mb() == 8000);  // the choice, whatever the path has today
        Has(done.out, "Lending Intel(R) Iris(R) Xe Graphics, 7,000 MB\nJobs use it through OpenCL, which has no more.\n");
        Has(Ran(&node, {"devices"}).out, "7,000 MB");
        Has(Ran(&node, {"status"}).out, "7,000 MB");
        const auto less = Ran(&node, {"lend", "gpu", "--memory", "4000"});
        Has(less.out, "4,000 MB\n");
        CHECK(less.out.find("Jobs use it") == std::string::npos);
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

TEST_CASE("A device that does not work closed in is lent by its owner's word only", "[commands][closed_in]") {
    Node node;
    auto& card = *node.devices.mutable_devices(0);
    card.mutable_choice()->set_is_enabled(false);
    SECTION("no path of it works") {
        card.clear_path();
        card.set_open_path("CUDA");
        card.set_open_because("no card");
        const auto shown = Ran(&node, {"devices"});
        Has(shown.out, "Checked, does not work closed in");
        Has(shown.out, "  Intel(R) Iris(R) Xe Graphics: CUDA does not work closed in: no card\n");
        const auto refused = Ran(&node, {"lend", "gpu"});
        CHECK(refused.code == cli::kRefused);
        Has(refused.err, "Intel(R) Iris(R) Xe Graphics passed its check, but does not work closed in: no card\n");
        Has(refused.err, "runs with all the rights of your account on this computer.");
        Has(refused.err, "If so: cyxwiz-node lend DEVICE --not-closed-in\n");
        CHECK(node.lent.allocations().empty());

        const auto done = Ran(&node, {"lend", "gpu", "--not-closed-in"});
        CHECK(done.code == cli::kDone);
        REQUIRE(node.lent.allocations_size() == 2);
        CHECK(node.lent.allocations(0).is_enabled());
        CHECK(node.lent.allocations(0).not_closed_in());
        CHECK_FALSE(node.lent.allocations(1).not_closed_in());
        Has(done.out, "Jobs on Intel(R) Iris(R) Xe Graphics are not closed in: they have all the rights of your account on this computer.\n");
        card.set_path("CUDA");
        const auto now = Ran(&node, {"devices"});
        Has(now.out, "Checked (CUDA), not closed in");
        Has(now.out, "  Jobs on Intel(R) Iris(R) Xe Graphics are not closed in");
        // Whatever else is lent
        Has(Ran(&node, {"lend", "cpu"}).out, "Jobs on Intel(R) Iris(R) Xe Graphics are not closed in");
        CHECK(node.lent.allocations(0).not_closed_in());
        const auto still = Ran(&node, {"lend", "gpu"});
        CHECK(still.code == cli::kRefused);
        Has(still.err, "It stays lent as it is. Jobs on Intel(R) Iris(R) Xe Graphics are not closed in");
        Has(still.err, "To lend it no more: cyxwiz-node lend DEVICE off\n");
    }
    SECTION("another path works: closed in again without the word") {
        card.set_closed_in_path("OpenCL");
        card.set_open_path("CUDA");
        card.mutable_choice()->set_not_closed_in(true);
        CHECK(Ran(&node, {"lend", "gpu", "--memory", "4000"}).code == cli::kDone);
        CHECK_FALSE(node.lent.allocations(0).not_closed_in());
        Has(Ran(&node, {"devices"}).out, "Checked (OpenCL) ");
        card.set_closed_in_tried(true);
        Has(Ran(&node, {"devices"}).out, "Checked (OpenCL, closed in)");
        CHECK(Ran(&node, {"lend", "gpu", "--not-closed-in"}).code == cli::kDone);
        CHECK(node.lent.allocations(0).not_closed_in());
    }
    SECTION("nobody needs the word") {
        card.set_closed_in_path("OpenCL");
        card.set_closed_in_tried(true);
        const auto refused = Ran(&node, {"lend", "gpu", "--not-closed-in"});
        CHECK(refused.code == cli::kRefused);
        Has(refused.err, "Jobs on Intel(R) Iris(R) Xe Graphics are closed in, through OpenCL.");
        card.set_closed_in_tried(false);
        Has(Ran(&node, {"lend", "gpu", "--not-closed-in"}).err, "Nothing is known against closing jobs in on Intel(R) Iris(R)");
        card.clear_closed_in_path();
        Has(Ran(&node, {"lend", "gpu", "--not-closed-in"}).err, "This node closes no jobs in, so Intel(R) Iris(R)");
        CHECK(node.lent.allocations().empty());
        CHECK(Ran(&node, {"lend", "gpu", "off", "--not-closed-in"}).code == cli::kWrongUse);
    }
}

TEST_CASE("Where threads cannot be limited, the processor is lent with all of them", "[commands]") {
    Node node;
    node.devices.set_uses_all_threads(true);
    node.devices.mutable_devices(1)->mutable_choice()->set_cores_allocated(8);
    const auto part = Ran(&node, {"lend", "cpu", "--threads", "4"});
    CHECK(part.code == cli::kWrongUse);
    CHECK(part.err == "This system cannot limit a program's threads, so the processor is lent with all 8 threads or not at all.\n");
    CHECK(node.lent.allocations().empty());

    const auto all = Ran(&node, {"lend", "cpu"});
    CHECK(all.code == cli::kDone);
    CHECK(node.lent.allocations(1).cores_allocated() == 8);
    Has(all.out, "i5-1135G7, all 8 threads\n");
    CHECK(Ran(&node, {"lend", "cpu", "--threads", "8"}).code == cli::kDone);
}

TEST_CASE("A mistake is said, asks the node for nothing, and ends with 2", "[commands]") {
    Node node;
    node.Add(true, "Intel(R) UHD Graphics 630", false, 4096, 3072, wire::DEVICE_CHECK_PASSED, "OpenCL", 0);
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
        {{"set"}, "set takes offer-while-in-use yes"},
        {{"set", "offer-while-in-use"}, "set takes offer-while-in-use yes"},
        {{"set", "offer-while-in-use", "maybe"}, "set takes offer-while-in-use yes"},
        {{"set", "name", "Laptop"}, "set takes offer-while-in-use yes"},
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
    CHECK(node.settings.ByteSizeLong() == 0);
    CHECK_FALSE(node.gone);
    CHECK(Ran(nullptr, {}).code == cli::kWrongUse);
    const auto help = Ran(nullptr, {"help"});
    CHECK(help.code == cli::kDone);
    Has(help.out, "check-devices");
}

TEST_CASE("jobs says how each one ended, and why", "[commands]") {
    Node node;
    node.AddJob("Digits", wire::JOB_STATUS_RUNNING);
    node.AddJob("Speech commands", wire::JOB_STATUS_CANCELLED, "The reservation ended.");
    node.AddJob("", wire::JOB_STATUS_FAILED, "It needs 9.2 GB, you lend 5.9 GB.").set_started_at(0);
    const auto shown = Ran(&node, {"jobs", "--last", "3"});
    CHECK(node.jobs_asked.limit() == 3);
    CHECK(node.jobs_asked.include_completed());
    Has(shown.out, "Digits            31 min   Training, epoch 7 of 20\n");
    Has(shown.out, "Speech commands   31 min   Stopped: The reservation ended.\n");
    Has(shown.out, "job-3             -        Failed: It needs 9.2 GB, you lend 5.9 GB.\n");
    node.jobs.Clear();
    CHECK(Ran(&node, {"jobs"}).out == "No job yet.\n");
}

TEST_CASE("models lists what the node serves, and stops one", "[commands]") {
    Node node;
    Has(Ran(&node, {"models"}).out, "This node serves no models: that is switched off in its settings.");
    node.models.set_problem("A port for the models is not free: 8082, the one programs use (network.http_api_port).");
    Has(Ran(&node, {"models"}).out, "This node serves no models: A port for the models is not free");
    node.models.clear_problem();
    node.models.set_serving(true);
    Has(Ran(&node, {"models"}).out, "Deploy > Deploy to Server Node");

    node.models.set_address("http://localhost:8082/v1/predict");
    const auto now = static_cast<std::int64_t>(std::time(nullptr));
    auto& flowers = *node.models.add_models();
    flowers.set_id("model-1");
    flowers.set_name("Flowers, image classifier");
    flowers.set_state(wire::MODEL_STATE_ANSWERS);
    flowers.set_since(now);
    flowers.set_runs_on("Intel Iris Xe Graphics");
    flowers.set_memory_bytes(412ull << 20);
    flowers.set_requests(1284);
    flowers.set_last_request(now - 120);
    flowers.set_average_ms(8.3);
    auto& houses = *node.models.add_models();
    houses.set_name("House prices");
    houses.set_state(wire::MODEL_STATE_FAILED);
    houses.set_problem("It uses a plugin node that this node does not have. Serve it from the Engine instead.");

    const auto list = Ran(&node, {"models"});
    CHECK(list.code == cli::kDone);
    Has(list.out, "  Model                       State                 Runs on                  Memory         Requests   Time\n");
    Has(list.out, "  Flowers, image classifier   answers since " + core::ClockTime(now, now) +
                      "   Intel Iris Xe Graphics   about 412 MB   1,284      8.3 ms\n");
    // The reason runs on, and no column gets wider by it
    Has(list.out, "  House prices                not loaded            It uses a plugin node that this node does not have. Serve it "
                  "from the Engine instead.\n");
    Has(list.out, "Address for programs on this computer: http://localhost:8082/v1/predict\n");
    const auto all = nlohmann::json::parse(Ran(&node, {"models", "--json"}).out);
    CHECK(all["models"][0]["requests"] == "1284");

    const auto stopped = Ran(&node, {"models", "stop", "Flowers, image classifier"});
    CHECK(stopped.code == cli::kDone);
    CHECK(node.stopped_model == "Flowers, image classifier");
    CHECK(stopped.out == "Stopped, with 412 MB free again.\n");
    Ran(&node, {"models", "stop", "House", "prices"});  // a name without its quotes
    CHECK(node.stopped_model == "House prices");
    node.refusal = "No model \"x\" is served here.";
    const auto refused = Ran(&node, {"models", "stop", "x"});
    CHECK(refused.code == cli::kRefused);
    Has(refused.err, "No model \"x\" is served here.");
    CHECK(Ran(&node, {"models", "stop"}).code == cli::kWrongUse);
    CHECK(Ran(&node, {"models", "start"}).code == cli::kWrongUse);
}

TEST_CASE("logs prints the last lines, and follows until Ctrl+C", "[commands]") {
    Node node;
    wire::LogEntry line;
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

    node.log.push_back(line);
    const auto lines = Ran(&node, {"logs", "--json"});
    CHECK(std::count(lines.out.begin(), lines.out.end(), '\n') == 2);  // the same without --follow
    CHECK(nlohmann::json::parse(lines.out.substr(0, lines.out.find('\n')))["message"] == "The disk is nearly full");
}

TEST_CASE("logs --follow says when the node has stopped", "[commands]") {
    Node node;
    wire::LogEntry line;
    line.set_level("info");
    line.set_message("The node stops");
    node.later = {line};
    node.stops = true;
    const auto followed = Ran(&node, {"logs", "--follow"});
    Has(followed.out, "The node stops\n");
    CHECK(followed.code == cli::kNoNode);  // a script must not take that for its own Ctrl+C
}

TEST_CASE("Ctrl+C ends logs --follow also after a line that cannot be read", "[commands]") {
    Node node;
    wire::LogEntry line;
    line.set_message("caf\xE9.log");  // no UTF-8, so no message for whoever reads it
    node.later = {line};
    const auto start = std::chrono::steady_clock::now();
    CHECK(Ran(&node, {"logs", "--follow"}, {}, [&] {
        return std::chrono::steady_clock::now() - start > std::chrono::seconds(1);
    }).code == cli::kDone);
}

TEST_CASE("offline and online show the state they led to", "[commands]") {
    Node node;
    Has(Ran(&node, {"offline"}).out, "Offline, by your choice\n");
    Has(Ran(&node, {"online"}).out, "Online and free\n");
    node.refusal = "Nobody can reserve it as it is.";
    CHECK(Ran(&node, {"offline"}).code == cli::kRefused);
}

TEST_CASE("set changes one setting and leaves the others", "[commands]") {
    Node node;
    node.config.set_node_name("Laptop");
    node.config.set_central_server_address("localhost:50051");
    node.config.set_max_concurrent_jobs(3);
    node.config.set_log_level("debug");
    const auto older = Ran(&node, {"set", "offer-while-in-use", "yes"});
    CHECK(older.code == cli::kRefused);
    Has(older.err, "The node that runs is an older version");
    CHECK(node.settings.ByteSizeLong() == 0);

    node.config.set_offered_while_in_use(false);
    const auto shown = Ran(&node, {"set", "offer-while-in-use", "yes"});
    CHECK(shown.code == cli::kDone);
    CHECK(shown.out == "Saved. This machine is offered to others while you use its graphics card too.\n");
    wire::SetConfigRequest expected;
    expected.set_node_name("Laptop");
    expected.set_central_server_address("localhost:50051");
    expected.set_max_concurrent_jobs(3);
    expected.set_log_level("debug");
    expected.set_offered_while_in_use(true);
    CHECK(node.settings.SerializeAsString() == expected.SerializeAsString());

    CHECK(Ran(&node, {"set", "offer-while-in-use", "no"}).out ==
          "Saved. This machine is offered to others only while you do not use its graphics card.\n");
    node.settings_problem = "This system does not tell the node.";
    CHECK(Ran(&node, {"set", "offer-while-in-use", "no"}).out == "Saved. This system does not tell the node.\n");
    REQUIRE(node.settings.has_offered_while_in_use());
    CHECK_FALSE(node.settings.offered_while_in_use());
    node.refusal = "The settings file cannot be written.";
    CHECK(Ran(&node, {"set", "offer-while-in-use", "no"}).code == cli::kRefused);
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
    node.AddJob("Earlier", wire::JOB_STATUS_COMPLETED);
    node.AddJob("Digits", wire::JOB_STATUS_RUNNING);
    const auto refused = Ran(&node, {"stop-job"});
    CHECK(refused.code == cli::kRefused);
    Has(refused.err, "Stopping somebody's job lowers this machine's reputation score");
    Has(refused.err, "cyxwiz-node stop-job job-2 --now\n");
    CHECK(node.stopped_job.empty());
    CHECK(Ran(&node, {"stop-job", "--now"}).code == cli::kDone);
    CHECK(node.stopped_job == "job-2");
    node.AddJob("Second", wire::JOB_STATUS_RUNNING);
    node.stopped_job.clear();
    const auto which = Ran(&node, {"stop-job"});
    CHECK(which.code == cli::kWrongUse);
    Has(which.err, "job-3  Second");
    CHECK(node.stopped_job.empty());
    CHECK(Ran(&node, {"stop-job", "job-3", "--now"}).code == cli::kDone);
    CHECK(node.stopped_job == "job-3");
}

TEST_CASE("Nobody loses the machine by a command without --now", "[commands]") {
    Node node;
    node.status.mutable_node()->set_state(wire::NODE_STATE_TRAINING);
    node.status.mutable_node()->set_text("This machine is reserved until 21:40.");
    const std::vector<std::vector<std::string>> all{{"stop"}, {"sign-out"}, {"lend", "gpu", "off"}};
    for (auto command : all) {
        const auto refused = Ran(&node, command);
        INFO(command.front() << ": " << refused.err);
        CHECK(refused.code == cli::kRefused);
        Has(refused.err, "This machine is reserved until 21:40.\n");
        Has(refused.err, "Leaving a reservation early lowers this machine's reputation score");
        Has(refused.err, "cyxwiz-node offline\n");  // the way that costs nobody anything
        Has(refused.err, "--now\n");
    }
    CHECK_FALSE(node.gone);
    CHECK(node.signed_out + node.left == 0);
    node.status.mutable_node()->set_offline(true);
    CHECK(Ran(&node, {"stop"}).err.find("cyxwiz-node offline") == std::string::npos);
    // Another device stays: whoever is here keeps the machine
    CHECK(Ran(&node, {"lend", "cpu", "--threads", "4"}).code == cli::kDone);
    CHECK(Ran(&node, {"lend", "gpu", "off"}).code == cli::kDone);

    CHECK(Ran(&node, {"lend", "cpu", "off", "--now"}).code == cli::kDone);
    CHECK(node.left == 1);
    CHECK(Ran(&node, {"sign-out", "--now"}).code == cli::kDone);
    CHECK(node.signed_out == 1);
    const auto stopped = Ran(&node, {"stop", "--now"});
    CHECK(stopped.code == cli::kDone);
    CHECK(stopped.out == "The node has stopped.\n");
}

TEST_CASE("Without a node every command ends with 3", "[commands]") {
    for (const char* command : {"status", "devices", "jobs", "logs", "offline", "stop", "check-devices"}) {
        const auto result = Ran(nullptr, {command, "--node", "127.0.0.1:1"});
        INFO(command << ": " << result.err);
        CHECK(result.code == cli::kNoNode);
        CHECK(result.err.find("No node runs") != std::string::npos);
    }
    // Of another machine nobody knows here how it is started
    const auto elsewhere = Ran(nullptr, {"status", "--node", "nobody.invalid:50054"});
    CHECK(elsewhere.code == cli::kNoNode);
    Has(elsewhere.err, "No node answers at nobody.invalid:50054.");
    CHECK(elsewhere.err.find("this machine") == std::string::npos);
}

// ===== service: the node starts with the computer =====

namespace {

// The folder a command is typed in
struct TypedIn {
    fs::path path = fs::temp_directory_path() / ("cyxwiz-node-commands-" + std::to_string(std::random_device{}()));
    fs::path before = fs::current_path();
    TypedIn() {
        fs::create_directories(path / "bin");
        path = fs::canonical(path);
        std::ofstream(path / "bin" / core::kNodeProgram) << "x";
        fs::current_path(path);
    }
    ~TypedIn() {
        fs::current_path(before);
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    void Settings(const std::string& text) const { std::ofstream(path / "server_config.yaml") << text; }
};

// The node of `node`, started from `folder` as somebody did by hand
void StartedByHand(Node& node, const TypedIn& folder, const std::vector<std::string>& more = {}) {
    folder.Settings("node:\n  name: x\n");
    auto* started = node.status.mutable_started();
    started->set_program((folder.path / "bin" / core::kNodeProgram).string());
    started->set_folder(folder.path.string());
    started->add_arguments("--config=" + (folder.path / "server_config.yaml").string());
    for (const auto& argument : more) started->add_arguments(argument);
    (*started->mutable_environment())["CYXWIZ_NODE_DATA_DIR"] = "/data";
}

const std::function<bool()> kNobody = [] { return false; };
using When = core::StartEntry::When;

}  // namespace

TEST_CASE("status says whether the node starts by itself", "[commands][service]") {
    Node node;
    Entry entry;
    Has(Ran(&node, {"status"}, {}, kNobody, &entry).out, "Starts    only by hand\n");
    CHECK(nlohmann::json::parse(Ran(&node, {"status", "--json"}, {}, kNobody, &entry).out).at("starts") == "byHand");
    entry.entry.when = When::WithComputer;
    Has(Ran(&node, {"status"}, {}, kNobody, &entry).out, "Starts    with the computer\n");
    entry.entry.when = When::AtSignIn;
    Has(Ran(&node, {"status"}, {}, kNobody, &entry).out, "Starts    when you sign in ");
    const auto answer = nlohmann::json::parse(Ran(&node, {"status", "--json"}, {}, kNobody, &entry).out);
    CHECK(answer.at("starts") == "atSignIn");
    CHECK(answer.at("node").at("title") == "Online and free");
    entry.entry.when = When::ByHand;
    entry.entry.problem = "Its program is not there: x";
    Has(Ran(&node, {"status"}, {}, kNobody, &entry).out, "Starts    only by hand. What is wrong: cyxwiz-node service\n");

    CHECK(Ran(&node, {"status"}).out.find("Starts") == std::string::npos);  // a system without such a place
}

TEST_CASE("service on: the entry starts the node as the one that runs", "[commands][service]") {
    TypedIn folder;
    Node node;
    Entry entry;
    StartedByHand(node, folder, {"--server=https://cloud.example.com", "--group-coordinator=a:1", "--group-ticket-file=t"});
    const auto on = Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    INFO(on.err);
    CHECK(on.code == cli::kDone);
    Has(on.out, "The node starts when you sign in ");
    Has(on.out, " and goes online by itself.\n");
    Has(on.out, "Without its training group");
    Has(on.out, "Settings               " + (folder.path / "server_config.yaml").string() + "\n");
    Has(on.out, "Options                --server=https://cloud.example.com\n");
    Has(on.out, "CYXWIZ_NODE_DATA_DIR   /data\n");
    CHECK(entry.started == 0);  // it runs
    CHECK(entry.entry.start.program == folder.path / "bin" / core::kNodeProgram);
    CHECK(entry.entry.start.folder == folder.path);
    CHECK(entry.entry.start.arguments ==
          std::vector<std::string>{"--config=" + (folder.path / "server_config.yaml").string(), "--server=https://cloud.example.com"});

    CHECK(Ran(&node, {"service", "on"}, {}, kNobody, &entry).code == cli::kDone);
    CHECK(entry.written == 1);  // twice changes nothing

    // It runs with other options now: so does the next one
    node.status.mutable_started()->mutable_arguments()->DeleteSubrange(1, 3);
    CHECK(Ran(&node, {"service", "on"}, {}, kNobody, &entry).code == cli::kDone);
    CHECK(entry.entry.start.arguments.size() == 1);

    node.status.mutable_node()->set_state(wire::NODE_STATE_SIGNED_OUT);
    node.status.mutable_node()->set_title("Signed out");
    node.status.mutable_node()->set_next_step("Sign in with your CyxWiz account.");
    node.status.mutable_node()->set_step(wire::NODE_STEP_SIGN_IN);
    Has(Ran(&node, {"service", "on"}, {}, kNobody, &entry).out,
        "\n  Signed out. Sign in with your CyxWiz account: cyxwiz-node sign-in\n");

    entry.refusal = "systemd does not answer.";
    const auto refused = Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    CHECK(refused.code == cli::kRefused);
    CHECK(refused.err == "systemd does not answer.\n");
}

TEST_CASE("service on starts the node when none runs", "[commands][service]") {
    TypedIn folder;
    Node node;
    Entry entry;
    entry.programs = folder.path / "bin";
    entry.start = [&] { node.gone = false; };
    node.gone = true;

    folder.Settings("node:\n  name: x\nlogging: [\n");
    const auto broken = Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    CHECK(broken.code == cli::kRefused);
    Has(broken.err, "could not read its settings");
    Has(broken.err, "line ");
    CHECK(entry.written + entry.started == 0);

    folder.Settings("node:\n  name: x\n");
    const auto on = Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    INFO(on.err);
    CHECK(on.code == cli::kDone);
    CHECK(on.out.rfind("The node starts...\nThe node starts when you sign in ", 0) == 0);
    CHECK(entry.written == 1);
    CHECK(entry.started == 1);
    CHECK(entry.entry.start.program == folder.path / "bin" / core::kNodeProgram);
    CHECK(entry.entry.start.folder == folder.path);
    CHECK(core::SettingsFile(entry.entry.start) == folder.path / "server_config.yaml");

    // Typed in another folder, with other settings, the entry that is right stays
    node.gone = true;
    fs::create_directories(folder.path / "other");
    std::ofstream(folder.path / "other" / "server_config.yaml") << "node:\n  name: y\n";
    fs::current_path(folder.path / "other");
    const auto json = Ran(&node, {"service", "on", "--json"}, {}, kNobody, &entry);
    CHECK(json.code == cli::kDone);
    const auto answer = nlohmann::json::parse(json.out);
    CHECK(answer.at("starts") == "atSignIn");
    CHECK(answer.at("runs") == true);
    CHECK(answer.at("folder") == folder.path.string());
    CHECK(entry.written == 1);
    CHECK(entry.started == 2);

    // Its settings are gone: those that are found here take their place
    node.gone = true;
    fs::remove(folder.path / "server_config.yaml");
    CHECK(Ran(&node, {"service", "on"}, {}, kNobody, &entry).code == cli::kDone);
    CHECK(core::SettingsFile(entry.entry.start) == folder.path / "other" / "server_config.yaml");
    fs::current_path(folder.path);
}

TEST_CASE("service on: a node that does not answer, and one that is not there", "[commands][service]") {
    TypedIn folder;
    Node node;
    Entry entry;
    entry.programs = folder.path / "bin";
    node.gone = true;
    folder.Settings("logging:\n  file: logs/node.log\n");
    int asked = 0;
    const auto waits = Ran(&node, {"service", "on"}, {}, [&] { return ++asked > 1; }, &entry);
    CHECK(waits.code == cli::kRefused);
    CHECK(entry.started == 1);

    entry.entry = {};
    fs::remove(folder.path / "bin" / core::kNodeProgram);
    const auto no_program = Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    CHECK(no_program.code == cli::kRefused);
    Has(no_program.err, "The node's program is not there: ");
    CHECK(entry.written == 1);
}

TEST_CASE("service off leaves the node alone", "[commands][service]") {
    TypedIn folder;
    Node node;
    Entry entry;
    StartedByHand(node, folder);
    Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    const auto off = Ran(&node, {"service", "off"}, {}, kNobody, &entry);
    CHECK(off.code == cli::kDone);
    CHECK(off.out == "The node does not start with this computer any more.\n  Something else stays on.\n"
                     "  It runs on until you stop it: cyxwiz-node stop\n");
    CHECK(entry.removed == 1);
    CHECK_FALSE(node.gone);

    node.gone = true;
    const auto alone = Ran(&node, {"service"}, {}, kNobody, &entry);  // needs no node
    CHECK(alone.code == cli::kDone);
    CHECK(alone.out == "The node does not start with this computer.\n  Switch it on with: cyxwiz-node service on\n");
    const auto answer = nlohmann::json::parse(Ran(&node, {"service", "--json"}, {}, kNobody, &entry).out);
    CHECK(answer.at("starts") == "byHand");
    CHECK(answer.at("runs") == false);
}

TEST_CASE("service says what is wrong with an entry", "[commands][service]") {
    Node node;
    Entry entry;
    entry.entry.start = {"/gone/cyxwiz-server-daemon", "/gone", {}, {}};
    entry.entry.problem = "Its program is not there: /gone/cyxwiz-server-daemon";
    const auto wrong = Ran(&node, {"service"}, {}, kNobody, &entry);
    Has(wrong.out, "The node does not start with this computer. Its program is not there: /gone/cyxwiz-server-daemon\n"
                   "  Put it right with: cyxwiz-node service on\n");
    entry.entry = {When::AtSignIn, entry.entry.start, "", "Only then."};
    Has(Ran(&node, {"service"}, {}, kNobody, &entry).out, "by itself.\n  Only then.\n");
}

TEST_CASE("service is for this machine, and for a node that can say how it was started", "[commands][service]") {
    Node node;
    Entry entry;
    entry.programs = "/nowhere";
    CHECK(Ran(&node, {"service", "maybe"}, {}, kNobody, &entry).code == cli::kWrongUse);
    CHECK(Ran(&node, {"service", "on", "off"}, {}, kNobody, &entry).code == cli::kWrongUse);
    const auto elsewhere = Ran(nullptr, {"service", "on", "--node", "192.0.2.7:50054"}, {}, kNobody, &entry);
    CHECK(elsewhere.code == cli::kWrongUse);
    Has(elsewhere.err, "on the node's own machine");
    const auto older = Ran(&node, {"service", "on"}, {}, kNobody, &entry);
    CHECK(older.code == cli::kRefused);
    Has(older.err, "older than this command");
    CHECK(Ran(&node, {"service"}).code == cli::kRefused);  // a system without such a place
    CHECK(entry.written + entry.removed + entry.started == 0);
}

namespace {

// Why the node was not started; empty: it was
std::string NotStarted(const TypedIn& folder, Entry& entry) {
    try {
        core::StartInBackground(folder.path / "bin", &entry);
        return {};
    } catch (const std::runtime_error& e) {
        return e.what();
    }
}

}  // namespace

TEST_CASE("The window starts the node as its entry does, or for this time", "[service]") {
    TypedIn folder;
    Entry entry;
    const auto program = folder.path / "bin" / core::kNodeProgram;
    // A program that ends at once
#ifdef _WIN32
    fs::copy_file(fs::path(std::getenv("SystemRoot")) / "System32" / "where.exe", program, fs::copy_options::overwrite_existing);
#else
    fs::copy_file("/bin/false", program, fs::copy_options::overwrite_existing);
#endif
    // Without a settings file too: the node writes one of its own
    CHECK(NotStarted(folder, entry).find("ended as soon as it started. Its log says why: ") != std::string::npos);
    CHECK(entry.started == 0);

    // An entry that has a problem starts nothing
    folder.Settings("logging:\n  file: logs/node.log\n");
    const auto start = core::HowItWouldRun(folder.path / "bin");
    CHECK(core::SettingsFile(start) == folder.path / "server_config.yaml");
    entry.entry = {When::AtSignIn, start, "Its folder is not there.", ""};
    CHECK_FALSE(NotStarted(folder, entry).empty());
    CHECK(entry.started == 0);

    entry.entry.problem.clear();
    CHECK(core::StartInBackground(folder.path / "bin", &entry) == folder.path / "logs" / "node.log");
    CHECK(entry.started == 1);
    CHECK(entry.written == 0);

    folder.Settings("logging: [\n");
    CHECK(NotStarted(folder, entry).find("could not read its settings") != std::string::npos);
    CHECK(entry.started == 1);
    fs::remove(program);
    entry.entry = {};
    CHECK(NotStarted(folder, entry).find("The node's program is not there: ") == 0);
}
