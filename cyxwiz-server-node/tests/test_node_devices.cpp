// The list of devices that the window and the commands show, the part of the
// processor that is lent, and the check of the devices while the node runs.
#include "core/node_devices.h"

#include "core/child_process.h"
#include "core/own_programs.h"
#include "core/processor.h"
#include "device_check.h"
#include "job_limits.h"

#include <catch2/catch_test_macros.hpp>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <random>
#include <thread>
#include <utility>

using namespace cyxwiz::servernode;
using namespace cyxwiz::servernode::core;
using cyxwiz::DeviceKind;
using cyxwiz::DeviceType;

namespace {

cyxwiz::MachineRouteCapability Path(DeviceType type, int id, const std::string& name, DeviceKind kind, bool certified,
                                    double tokens = 0.0, const std::string& error = "") {
    cyxwiz::MachineRouteCapability path;
    path.route.type = type;
    path.route.device_id = id;
    path.route.display_name = name;
    path.route.device_kind = kind;
    path.route.device_kind_known = true;
    path.route.certified = certified;
    if (!certified) path.route.failure.observed_fact = "The result of MatMul was wrong.";
    if (tokens > 0.0 || !error.empty()) {
        path.benchmark.emplace();
        path.benchmark->ok = error.empty();
        path.benchmark->error = error;
        path.benchmark->tokens_per_second = tokens;
        path.benchmark_current = true;
    }
    return path;
}

ChosenDevice Card(const std::string& name, int id = 0, std::uint64_t memory = 8000) {
    return {true, id, name, false, memory};
}
const ChosenDevice kProcessor{false, 0, "Core i5"};

bool Within(std::chrono::seconds limit, const std::function<bool()>& done) {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (!done()) {
        if (std::chrono::steady_clock::now() > until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

}  // namespace

TEST_CASE("A job gets no more of a card than its path has, and the choice stays", "[devices]") {
    // Two cards of one name; jobs use the second through OpenCL, or else oneAPI
    SetNodeDeviceMemory({{DeviceType::OPENCL, 0, std::uint64_t{5000} << 20, "Iris Xe", true},
                         {DeviceType::OPENCL, 1, std::uint64_t{7000} << 20, "Iris Xe", true},
                         {DeviceType::ONEAPI, 1, std::uint64_t{6000} << 20, "Iris Xe", true}});
    const auto both = [](std::uint64_t memory_mb) {
        return DescribeDevices({Card("Iris Xe", 0), Card("Iris Xe", 1)}, 8,
                               {{true, 0, "Iris Xe", true, 8000, memory_mb}, {true, 1, "Iris Xe", true, 8000, memory_mb}}, {});
    };
    CHECK(both(7800)[1].memory_for_jobs_mb == 7800);  // nothing in use yet
    SetLentPaths({{DeviceType::OPENCL, 0, true, 7800, 0}, {DeviceType::OPENCL, 1, true, 7800, 1}, {DeviceType::ONEAPI, 1, true, 7800, 1}});
    CHECK(both(2500)[1].memory_for_jobs_mb == 2500);
    CHECK(both(7800)[0].memory_for_jobs_mb == 5000);
    CHECK(both(7800)[1].memory_for_jobs_mb == 7000);
    CHECK(both(7800)[1].choice.memory_lent_mb == 7800);
    SetLentPaths({});
    SetNodeDeviceMemory({});
}

TEST_CASE("Each device says whether it passed, how fast it is and what is lent", "[devices]") {
    cyxwiz::MachineCapability machine;
    machine.routes = {Path(DeviceType::CPU, 0, "Intel", DeviceKind::CPU, true, 830.0),
                      Path(DeviceType::ONEAPI, 0, "Iris Xe", DeviceKind::GPU, true, 8265.0),
                      Path(DeviceType::OPENCL, 0, "Iris_Xe", DeviceKind::GPU, true, 4333.0)};
    SECTION("nothing chosen yet: what the node would lend") {
        const auto devices = DescribeDevices({Card("Iris Xe"), kProcessor}, 8, {}, machine);
        REQUIRE(devices.size() == 2);
        CHECK(devices[0].check == NodeDevice::Check::Passed);
        CHECK(devices[0].path == "OpenCL");  // what jobs take, not the fastest number
        CHECK(devices[0].tokens_per_second == 4333.0);
        CHECK_FALSE(devices[0].choice.lent);
        CHECK(devices[0].choice.memory_lent_mb == 6000);
        CHECK(devices[1].path == "CPU");
        CHECK(devices[1].tokens_per_second == 830.0);
        CHECK(devices[1].threads_total == 8);
        CHECK(devices[1].choice.cores_lent == (CanLimitThreads() ? 6 : 8));
    }
    SECTION("the owner's choice, also for a processor that has another name today") {
        const std::vector<ChosenDevice> chosen = {{true, 3, "Iris Xe", true, 8000, 2500, 0, 2}, {false, 0, "Old name", true, 0, 0, 4, 1}};
        const auto devices = DescribeDevices({Card("Iris Xe"), kProcessor}, 8, chosen, machine);
        CHECK(devices[0].choice.lent);
        CHECK(devices[0].choice.memory_lent_mb == 2500);
        CHECK(devices[0].choice.priority == 2);
        CHECK(devices[0].choice.device_id == 0);  // its number today
        CHECK(devices[1].choice.lent);
        CHECK(devices[1].choice.cores_lent == 4);
        CHECK(devices[1].choice.name == "Core i5");
    }
    SECTION("two cards of one name keep their places") {
        const std::vector<ChosenDevice> chosen = {Card("Iris Xe", 0), {true, 1, "Iris Xe", true, 8000, 1000}};
        const auto devices = DescribeDevices({Card("Iris Xe", 0), Card("Iris Xe", 1)}, 8, chosen, machine);
        CHECK_FALSE(devices[0].choice.lent);
        CHECK(devices[1].choice.lent);
        CHECK(devices[1].check == NodeDevice::Check::NotChecked);  // the machine has one path only
    }
}

TEST_CASE("A device that failed says why", "[devices]") {
    cyxwiz::MachineCapability machine;
    SECTION("its check") {
        machine.routes = {Path(DeviceType::OPENCL, 0, "Card", DeviceKind::GPU, false)};
        const auto devices = DescribeDevices({Card("Card"), kProcessor}, 8, {}, machine);
        CHECK(devices[0].check == NodeDevice::Check::Failed);
        CHECK(devices[0].problem == "The result of MatMul was wrong.");
        CHECK(devices[0].path.empty());
        CHECK(devices[1].check == NodeDevice::Check::NotChecked);
    }
    SECTION("the training test after it") {
        machine.routes = {Path(DeviceType::OPENCL, 0, "Card", DeviceKind::GPU, true, 0.0, "It ended with code 5.")};
        const auto devices = DescribeDevices({Card("Card")}, 8, {}, machine);
        CHECK(devices[0].check == NodeDevice::Check::Failed);
        CHECK(devices[0].problem == "It ended with code 5.");
    }
    SECTION("not while another way to it works") {
        machine.routes = {Path(DeviceType::CUDA, 0, "Card", DeviceKind::GPU, false),
                          Path(DeviceType::OPENCL, 0, "Card", DeviceKind::GPU, true, 100.0)};
        const auto devices = DescribeDevices({Card("Card")}, 8, {}, machine);
        CHECK(devices[0].check == NodeDevice::Check::Passed);
        CHECK(devices[0].problem.empty());
        CHECK(devices[0].path == "OpenCL");
        std::swap(machine.routes[0], machine.routes[1]);
        CHECK(DescribeDevices({Card("Card")}, 8, {}, machine)[0].check == NodeDevice::Check::Passed);
    }
}

TEST_CASE("Each device says whether jobs on it can be closed in", "[devices][closed_in]") {
    cyxwiz::MachineCapability machine;
    machine.routes = {Path(DeviceType::CPU, 0, "Intel", DeviceKind::CPU, true, 830.0),
                      Path(DeviceType::CUDA, 0, "Card", DeviceKind::GPU, true, 9000.0),
                      Path(DeviceType::OPENCL, 0, "Card", DeviceKind::GPU, true, 4333.0)};
    std::vector<ChosenDevice> chosen = {{true, 0, "Card", true, 8000, 6000}, {false, 0, "Core i5", false, 0, 0, 6}};
    const auto describe = [&](const PathTrials* trials) {
        return DescribeDevices({Card("Card"), kProcessor}, 8, chosen, machine, trials);
    };
    SECTION("this node closes no job in") {
        const auto card = describe(nullptr)[0];
        CHECK(card.path == "CUDA");
        CHECK(card.closed_in_path == "");
        CHECK(card.open_path == "");
    }
    SECTION("all of it works") {
        const PathTrials trials = {{"arrayfire_cuda:0", "", ""}};
        chosen[0].not_closed_in = true;  // from a time when it did not
        const auto card = describe(&trials)[0];
        CHECK(card.closed_in_path == "CUDA");
        CHECK(card.closed_in_tried);
        CHECK(card.open_path == "");
        CHECK_FALSE(card.choice.not_closed_in);
        CHECK(card.choice.lent);
    }
    SECTION("nobody tried") {
        const PathTrials trials;
        const auto card = describe(&trials)[0];
        CHECK(card.closed_in_path == "CUDA");
        CHECK_FALSE(card.closed_in_tried);  // and so nobody says that it is
        CHECK(card.open_path == "");
    }
    SECTION("only the better path does not") {
        const PathTrials trials = {{"arrayfire_cuda:0", "", "no card"}};
        auto card = describe(&trials)[0];
        CHECK(card.path == "OpenCL");
        CHECK(card.tokens_per_second == 4333.0);
        CHECK(card.closed_in_path == "OpenCL");
        CHECK_FALSE(card.closed_in_tried);
        CHECK(card.open_path == "CUDA");
        CHECK(card.open_because == "no card");
        CHECK(card.choice.lent);
        chosen[0].not_closed_in = true;
        card = describe(&trials)[0];
        CHECK(card.path == "CUDA");
        CHECK(card.tokens_per_second == 9000.0);
        CHECK(card.closed_in_path == "OpenCL");  // what "Close them in" would come to
        CHECK(card.choice.not_closed_in);
    }
    SECTION("none works: it is not lent, and the rest is as it was") {
        const PathTrials trials = {{"arrayfire_cuda:0", "", "no card"}, {"arrayfire_opencl:0", "", "no card either"}};
        auto devices = describe(&trials);
        CHECK(devices[0].check == NodeDevice::Check::Passed);
        CHECK(devices[0].path == "");
        CHECK(devices[0].closed_in_path == "");
        CHECK(devices[0].open_path == "CUDA");
        CHECK_FALSE(devices[0].choice.lent);
        CHECK(devices[0].choice.memory_lent_mb == 6000);
        CHECK(devices[1].closed_in_path == "CPU");
        chosen[0].not_closed_in = true;
        devices = describe(&trials);
        CHECK(devices[0].choice.lent);
        CHECK(devices[0].path == "CUDA");
    }
}

TEST_CASE("Two compute libraries list a card, and the machine has it once", "[devices]") {
    const std::uint64_t memory = std::uint64_t{8000} << 20;
    const auto cards = CardsOf({{DeviceType::CPU, 0, memory, "Core i5", false},
                                {DeviceType::CUDA, 0, memory, "NVIDIA_GeForce_GTX_1050_Ti", true},
                                {DeviceType::CUDA, 1, memory, "NVIDIA_GeForce_GTX_1050_Ti", true},
                                {DeviceType::OPENCL, 0, memory, "NVIDIA GeForce GTX 1050 Ti", true},
                                {DeviceType::OPENCL, 1, memory, "NVIDIA GeForce GTX 1050 Ti", true},
                                {DeviceType::OPENCL, 2, memory, "Iris Xe", true},
                                {DeviceType::OPENCL, 3, memory, "pthread-Core i5", false}});
    REQUIRE(cards.size() == 3);
    CHECK(cards[1].name == "NVIDIA_GeForce_GTX_1050_Ti");
    CHECK(cards[1].device_id == 1);
    CHECK(cards[2].name == "Iris Xe");
    CHECK(cards[2].memory_total_mb == 8000);
    CHECK(CardsOf({}).empty());

    // The choice made when the system named it goes on when a library names it
    const auto devices = DescribeDevices({cards[2], cards[0]}, 8, {{true, 0, "NVIDIA GeForce GTX 1050 Ti", true, 8000, 1000}}, {});
    CHECK_FALSE(devices[0].choice.lent);
    CHECK(devices[1].choice.lent);
}

TEST_CASE("The card that is lent is found among those of the machine", "[devices]") {
    std::vector<GPUMetrics> cards(3);
    cards[0].name = "Intel(R) UHD Graphics 630";
    cards[1].name = cards[2].name = "Fast Card";
    for (size_t i = 0; i < cards.size(); ++i) cards[i].counted_as = "luid_" + std::to_string(i);
    // Chosen on a machine that had them in another order, and one more
    const std::vector<ChosenDevice> chosen = {Card("Fast Card"), Card("Gone Card"), Card("Fast Card"),
                                              Card("Intel(R) UHD Graphics 630"), kProcessor};
    const auto lent = [&](size_t device, bool gpu = true) { return LentCard({DeviceType::OPENCL, 0, gpu, 0, device}, chosen, cards); };
    CHECK(lent(0) == "luid_1");
    CHECK(lent(1).empty());
    CHECK(lent(2) == "luid_2");
    CHECK(lent(3) == "luid_0");
    CHECK(lent(4, false).empty());  // the processor
    CHECK(lent(5).empty());
    CHECK(LentCard({DeviceType::OPENCL, 0, true, 0, 0}, chosen, {}).empty());
}

namespace {

// How many of the processor's threads another program may use
int ThreadsOf(std::uint32_t program) {
#ifdef _WIN32
    const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, program);
    DWORD_PTR its = 0, all = 0;
    GetProcessAffinityMask(process, &its, &all);
    CloseHandle(process);
    return std::popcount(static_cast<std::uint64_t>(its));
#elif defined(__linux__)
    cpu_set_t its;
    sched_getaffinity(static_cast<pid_t>(program), sizeof(its), &its);
    return CPU_COUNT(&its);
#else
    return static_cast<int>(program);  // no such limit there
#endif
}

}  // namespace

TEST_CASE("The node keeps to the threads that are lent", "[processor]") {
    CHECK_FALSE(ProcessorName().empty());
    const int all = ProcessorThreads();
    REQUIRE(all >= 1);
    if (!CanLimitThreads()) {
        CHECK_FALSE(UseThreads(1).empty());
        return;
    }
    if (all < 2) return;
    CHECK(UseThreads(1) == "");
    CHECK(ProcessorThreads() == all);  // the machine has as many as before
    CHECK(UsedThreads() == 1);
    {
        // So does a program that trains one of its jobs already
        CHECK(UseThreads(0) == "");
        cyxwiz::core::ChildProgramStart start;
#ifdef _WIN32
        start.program = std::getenv("ComSpec");
        start.arguments = {"/d", "/c", "ping -n 60 127.0.0.1 >nul"};
#else
        start.program = "/bin/sleep";
        start.arguments = {"60"};
#endif
        std::string error;
        const auto program = cyxwiz::core::ChildProgram::Start(start, error);
        INFO(error);
        REQUIRE(program);
        const OwnProgram job(program->Id());
        CHECK(ThreadsOf(program->Id()) == all);
        CHECK(UseThreads(1) == "");
        CHECK(ThreadsOf(program->Id()) == 1);
    }
    CHECK(UseThreads(1) == "");  // it has ended
    CHECK(UseThreads(all - 1) == "");  // more again
    CHECK(UsedThreads() == all - 1);
    CHECK(UseThreads(0) == "");
    CHECK(UsedThreads() == all);
    CHECK(UseThreads(all + 5) == "");
    CHECK(UsedThreads() == all);
}

namespace {

struct Checks {
    std::filesystem::path folder =
        std::filesystem::temp_directory_path() / ("cyxwiz-device-check-" + std::to_string(std::random_device{}()));
    int results = 0;
    int alone = 0;  // what follows from results, without a check
    std::atomic<int> ended{0};
    bool ended_open = false;  // jobs may come again when that is told
    bool kept_out = false;  // no job got in while the new results were taken over
#ifdef _WIN32
    DeviceCheck check{std::getenv("ComSpec"), folder, [this](bool measured) { Results(measured); }, [this] { Ended(); }};
    static std::vector<std::string> Shell(const std::string& script) { return {"/d", "/c", script}; }
    static std::string Wait(int seconds) { return "ping -n " + std::to_string(seconds + 1) + " 127.0.0.1 >nul"; }
#else
    DeviceCheck check{"/bin/sh", folder, [this](bool measured) { Results(measured); }, [this] { Ended(); }};
    static std::vector<std::string> Shell(const std::string& script) { return {"-c", script}; }
    static std::string Wait(int seconds) { return "sleep " + std::to_string(seconds); }
#endif
    std::function<void()> then;
    void Results(bool measured) {
        ++(measured ? results : alone);
        kept_out = JobLimits().checking_devices;
        if (then) then();
    }
    void Ended() {
        ended_open = !JobLimits().checking_devices;
        ++ended;
    }
    bool Ends(int checks = 1) {
        return Within(std::chrono::seconds(20), [&] { return ended == checks && !check.Now().running; });
    }
    ~Checks() {
        check.Stop();
        Within(std::chrono::seconds(20), [&] { return !check.Now().running; });
        std::error_code ec;
        std::filesystem::remove_all(folder, ec);
    }
};
std::string MayStart() { return {}; }

}  // namespace

TEST_CASE("The devices are checked while the node runs, and no job gets in", "[device_check]") {
    Checks run;
    run.check.SetSteps({Checks::Shell("echo Card: 7 of 23 checks&& " + Checks::Wait(1)), Checks::Shell("echo Card: speed")});
    CHECK_FALSE(JobLimits().checking_devices);
    REQUIRE(run.check.Start(MayStart) == "");
    CHECK(JobLimits().checking_devices);
    CHECK(run.check.Start(MayStart) == "The devices are being checked already.");
    CHECK(Within(std::chrono::seconds(10), [&] { return run.check.Now().now == "Card: 7 of 23 checks"; }));
    REQUIRE(run.Ends());
    CHECK(run.results == 1);
    CHECK(run.kept_out);
    CHECK(run.ended_open);
    CHECK(run.check.Now().problem.empty());
    CHECK(std::filesystem::exists(run.folder / "device-check.log"));  // each step's words stay
    CHECK(std::filesystem::exists(run.folder / "device-speed.log"));
    REQUIRE(run.check.Start(MayStart) == "");  // and again
    REQUIRE(run.Ends(2));
    CHECK(run.results == 2);
}

TEST_CASE("A device check that is not wanted, stopped or broken changes nothing", "[device_check]") {
    Checks run;
    SECTION("a job is there") {
        CHECK(run.check.Start([] { return std::string("A job is on this machine."); }) == "A job is on this machine.");
        CHECK_FALSE(JobLimits().checking_devices);
        CHECK_FALSE(run.check.Now().running);
    }
    SECTION("stopped") {
        run.check.SetSteps({Checks::Shell(Checks::Wait(30))});
        REQUIRE(run.check.Start(MayStart) == "");
        run.check.Stop();
        REQUIRE(run.Ends());
        CHECK(run.check.Now().problem == "The device check was stopped.");
    }
    SECTION("it could not check: its own last words") {
        run.check.SetSteps({Checks::Shell("echo The probe is missing&& exit 2"), Checks::Shell("echo never")});
        REQUIRE(run.check.Start(MayStart) == "");
        REQUIRE(run.Ends());
        CHECK(run.check.Now().problem == "The probe is missing");
    }
    CHECK(run.results == 0);
}

TEST_CASE("What follows from a check can be wanted alone", "[device_check]") {
    Checks run;
    run.check.SetSteps({Checks::Shell("echo never")});
    std::atomic<bool> goes_on{false};
    run.then = [&] {
        run.check.Say("Card: a job closed in");
        Within(std::chrono::seconds(20), [&] { return goes_on || run.check.Stopping(); });
    };
    CHECK(run.check.Start([] { return std::string("A job is on this machine."); }, false) == "A job is on this machine.");
    REQUIRE(run.check.Start(MayStart, false) == "");
    CHECK(JobLimits().checking_devices);
    CHECK(Within(std::chrono::seconds(10), [&] { return run.check.Now().now == "Card: a job closed in"; }));
    SECTION("it ends") {
        goes_on = true;
        REQUIRE(run.Ends());
        CHECK(run.check.Now().problem.empty());
    }
    SECTION("its owner stops it") {
        run.check.Stop();
        REQUIRE(run.Ends());
        CHECK(run.check.Now().problem == "The device check was stopped.");
    }
    CHECK(run.kept_out);
    CHECK(run.ended_open);
    CHECK(run.alone == 1);
    CHECK(run.results == 0);
    CHECK_FALSE(std::filesystem::exists(run.folder / "device-check.log"));
}

TEST_CASE("No device passed: that is a result too", "[device_check]") {
    Checks run;
    run.check.SetSteps({Checks::Shell("exit 1"), Checks::Shell("exit 1")});
    REQUIRE(run.check.Start(MayStart) == "");
    REQUIRE(run.Ends());
    CHECK(run.results == 1);
    CHECK(run.check.Now().problem.empty());
}
