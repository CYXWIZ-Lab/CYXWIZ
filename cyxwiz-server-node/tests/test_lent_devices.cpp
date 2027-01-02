// What the owner lends decides which path a job trains on: only a checked path,
// only on a lent device, with the memory the owner gives.
#include "core/lent_devices.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>

using namespace cyxwiz::servernode::core;
using cyxwiz::DeviceKind;
using cyxwiz::DeviceType;
using cyxwiz::RouteQualificationRecord;

namespace {

RouteQualificationRecord Route(DeviceType type, int id, const std::string& name, DeviceKind kind, double median_ms = 0.0,
                               bool certified = true) {
    RouteQualificationRecord route;
    route.type = type;
    route.device_id = id;
    route.display_name = name;
    route.device_kind = kind;
    route.device_kind_known = kind != DeviceKind::Unknown;
    route.certified = certified;
    route.benchmark_median_iteration_ms = median_ms;
    return route;
}

// Two real machines, as their own device checks wrote them: ArrayFire's names
// have underscores, and oneAPI does not say that its second device is a processor.
const std::vector<RouteQualificationRecord> kLaptop = {
    Route(DeviceType::CPU, 0, "Intel", DeviceKind::CPU, 40.0),
    Route(DeviceType::ONEAPI, 0, "Intel(R) Iris(R) Xe Graphics", DeviceKind::GPU, 2.0),
    Route(DeviceType::ONEAPI, 1, "11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz", DeviceKind::Unknown, 9.0),
    Route(DeviceType::OPENCL, 0, "Intel(R)_Iris(R)_Xe_Graphics", DeviceKind::GPU, 5.0),
    Route(DeviceType::OPENCL, 1, "11th_Gen_Intel(R)_Core(TM)_i5-1135G7 @ 2.40GHz", DeviceKind::CPU, 8.0)};
const std::vector<RouteQualificationRecord> kTwoCards = {
    Route(DeviceType::CPU, 0, "Intel", DeviceKind::CPU),
    Route(DeviceType::CUDA, 0, "NVIDIA_GeForce_GTX_1050_Ti", DeviceKind::GPU),
    Route(DeviceType::OPENCL, 0, "NVIDIA_GeForce_GTX_1050_Ti", DeviceKind::GPU),
    Route(DeviceType::OPENCL, 1, "Intel(R)_UHD_Graphics_630", DeviceKind::GPU),
    Route(DeviceType::OPENCL, 2, "Intel(R)_Core(TM)_i7-8750H_CPU_@ 2.20GHz", DeviceKind::CPU)};

OfferedDevice Card(const std::string& name, bool lent, std::uint64_t total = 4096, std::uint64_t given = 3072) {
    return {true, name, lent, total, given};
}
OfferedDevice Processor(bool lent) { return {false, "11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz", lent, 0, 0}; }

std::string Paths(const LentChoice& choice) {
    std::string all;
    for (const auto& path : choice.paths) {
        all += (all.empty() ? "" : " ") + std::to_string(static_cast<int>(path.type)) + ":" + std::to_string(path.device_id);
    }
    return all;
}
std::string Named(std::initializer_list<std::pair<DeviceType, int>> paths) {
    std::string all;
    for (const auto& [type, id] : paths) {
        all += (all.empty() ? "" : " ") + std::to_string(static_cast<int>(type)) + ":" + std::to_string(id);
    }
    return all;
}

}  // namespace

TEST_CASE("A job trains only on what is lent", "[lent]") {
    SECTION("the card alone: OpenCL, and oneAPI last") {
        const auto choice = ResolveLentDevices({Card("Intel(R) Iris(R) Xe Graphics", true), Processor(false)}, kLaptop);
        CHECK(choice.refusal == "");
        CHECK(Paths(choice) == Named({{DeviceType::OPENCL, 0}, {DeviceType::ONEAPI, 0}}));
        REQUIRE(choice.best[0]);
        CHECK(choice.best[0]->type == DeviceType::OPENCL);
        CHECK_FALSE(choice.best[1]);
    }
    SECTION("the processor alone: its faster path, never the card") {
        const auto choice = ResolveLentDevices({Card("Intel(R) Iris(R) Xe Graphics", false), Processor(true)}, kLaptop);
        CHECK(choice.refusal == "");
        CHECK(Paths(choice) == Named({{DeviceType::OPENCL, 1}, {DeviceType::CPU, 0}, {DeviceType::ONEAPI, 1}}));
    }
    SECTION("both: the card comes first") {
        const auto choice = ResolveLentDevices({Card("Intel(R) Iris(R) Xe Graphics", true), Processor(true)}, kLaptop);
        CHECK(choice.paths.front().type == DeviceType::OPENCL);
        CHECK(choice.paths.front().gpu);
        CHECK(choice.best[1]->type == DeviceType::OPENCL);
        CHECK(choice.best[1]->device_id == 1);
    }
    SECTION("one of two cards, whatever the order of the list") {
        const auto intel =
            ResolveLentDevices({Card("Intel(R) UHD Graphics 630", true), Card("NVIDIA GeForce GTX 1050 Ti", false)}, kTwoCards);
        CHECK(Paths(intel) == Named({{DeviceType::OPENCL, 1}}));
        const auto nvidia =
            ResolveLentDevices({Card("Intel(R) UHD Graphics 630", false), Card("NVIDIA GeForce GTX 1050 Ti", true)}, kTwoCards);
        CHECK(Paths(nvidia) == Named({{DeviceType::CUDA, 0}, {DeviceType::OPENCL, 0}}));
    }
}

TEST_CASE("Cards that a name does not tell apart", "[lent]") {
    SECTION("two of one kind: by their order") {
        const std::vector<RouteQualificationRecord> twins = {
            Route(DeviceType::CUDA, 1, "NVIDIA_RTX_A2000", DeviceKind::GPU), Route(DeviceType::CUDA, 0, "NVIDIA_RTX_A2000", DeviceKind::GPU)};
        CHECK(Paths(ResolveLentDevices({Card("NVIDIA RTX A2000", false), Card("NVIDIA RTX A2000", true)}, twins)) ==
              Named({{DeviceType::CUDA, 1}}));
    }
    SECTION("a driver that names the chip: the one left over") {
        const std::vector<RouteQualificationRecord> chip = {
            Route(DeviceType::OPENCL, 0, "gfx1032", DeviceKind::GPU), Route(DeviceType::OPENCL, 1, "Intel(R)_UHD_Graphics_630", DeviceKind::GPU)};
        CHECK(Paths(ResolveLentDevices({Card("AMD Radeon RX 6600", true), Card("Intel(R) UHD Graphics 630", false)}, chip)) ==
              Named({{DeviceType::OPENCL, 0}}));
    }
    SECTION("a list without the machine's other card: never that card's path") {
        // Windows from before this list was whole send the lent devices only
        CHECK(Paths(ResolveLentDevices({Card("Intel(R) UHD Graphics 630", true)}, kTwoCards)) ==
              Named({{DeviceType::OPENCL, 1}}));
        const std::vector<RouteQualificationRecord> mixed = {
            Route(DeviceType::CUDA, 0, "NVIDIA_GeForce_GTX_1050_Ti", DeviceKind::GPU),
            Route(DeviceType::OPENCL, 0, "NVIDIA_GeForce_GTX_1050_Ti", DeviceKind::GPU),
            Route(DeviceType::OPENCL, 1, "gfx1032", DeviceKind::GPU)};
        CHECK(ResolveLentDevices({Card("AMD Radeon RX 6600", true)}, mixed).paths.empty());
        // The other card has one path only, and CUDA or oneAPI names it or the lent one
        const std::vector<RouteQualificationRecord> no_opencl_for_nvidia = {
            Route(DeviceType::CUDA, 0, "NVIDIA_GeForce_GTX_1050_Ti", DeviceKind::GPU),
            Route(DeviceType::OPENCL, 0, "Intel(R)_UHD_Graphics_630", DeviceKind::GPU)};
        CHECK(Paths(ResolveLentDevices({Card("NVIDIA GeForce GTX 1050 Ti", true)}, no_opencl_for_nvidia)) ==
              Named({{DeviceType::CUDA, 0}}));
        const std::vector<RouteQualificationRecord> intel_on_oneapi = {
            Route(DeviceType::ONEAPI, 0, "Intel(R) UHD Graphics 770", DeviceKind::GPU),
            Route(DeviceType::OPENCL, 0, "gfx1032", DeviceKind::GPU)};
        CHECK(Paths(ResolveLentDevices({Card("AMD Radeon RX 6600", true)}, intel_on_oneapi)) ==
              Named({{DeviceType::OPENCL, 0}}));
    }
    SECTION("two unknown names: no guess") {
        const std::vector<RouteQualificationRecord> chips = {
            Route(DeviceType::OPENCL, 0, "gfx1032", DeviceKind::GPU), Route(DeviceType::OPENCL, 1, "gfx1100", DeviceKind::GPU)};
        const auto choice = ResolveLentDevices({Card("AMD Radeon RX 6600", true), Card("AMD Radeon RX 7900", false)}, chips);
        CHECK(choice.paths.empty());
        CHECK(choice.refusal.find("AMD Radeon RX 6600 has not passed") == 0);
    }
}

TEST_CASE("A choice that cannot work is refused with its reason", "[lent]") {
    CHECK(ResolveLentDevices({Card("Intel(R) Iris(R) Xe Graphics", false), Processor(false)}, kLaptop).refusal.find("No device is chosen") == 0);
    CHECK(ResolveLentDevices({}, kLaptop).refusal.find("No device is chosen") == 0);
    CHECK(ResolveLentDevices({Processor(true)}, {}).next_step == "Check the devices, or do not lend it.");
    CHECK(ResolveLentDevices({Card("Intel(R) Iris(R) Xe Graphics", true, 4096, 0)}, kLaptop).refusal == "None of the memory of Intel(R) Iris(R) Xe Graphics is lent.");

    // One lent device without a checked path refuses the whole choice
    auto routes = kTwoCards;
    routes[3].certified = false;
    const auto choice =
        ResolveLentDevices({Card("NVIDIA GeForce GTX 1050 Ti", true), Card("Intel(R) UHD Graphics 630", true)}, routes);
    CHECK(choice.refusal.find("Intel(R) UHD Graphics 630 has not passed") == 0);
    CHECK(choice.paths.empty());
    CHECK_FALSE(choice.best[0]);
}

TEST_CASE("A path that stops the training benchmark takes no job", "[lent]") {
    // The laptop's own result: oneAPI on the processor passed the check, then crashed the benchmark
    cyxwiz::MachineCapability machine;
    for (const auto& route : kLaptop) {
        cyxwiz::MachineRouteCapability path;
        path.route = route;
        path.benchmark.emplace();
        path.benchmark->ok = !(route.type == DeviceType::ONEAPI && route.device_id == 1);
        path.benchmark_current = true;
        machine.routes.push_back(path);
    }
    const std::vector<OfferedDevice> processor = {Card("Intel(R) Iris(R) Xe Graphics", false), Processor(true)};
    CHECK(Paths(ResolveLentDevices(processor, PathsForJobs(machine))) == Named({{DeviceType::OPENCL, 1}, {DeviceType::CPU, 0}}));

    // A result of an older version says nothing about this one, and no result is no fault
    machine.routes[2].benchmark_current = false;
    CHECK(PathsForJobs(machine)[2].certified);
    machine.routes[2].benchmark.reset();
    CHECK(PathsForJobs(machine)[2].certified);
}

TEST_CASE("A path that does not work closed in is used by its owner's word only", "[lent][closed_in]") {
    const PathTrials cuda = {{"arrayfire_cuda:0", "", "no card"}, {"arrayfire_opencl:0", "", ""}};
    const PathTrials both = {{"arrayfire_cuda:0", "", "no card"}, {"arrayfire_opencl:0", "", "no card either"}};
    const PathTrials opencl = {{"arrayfire_cuda:0", "", ""}, {"arrayfire_opencl:0", "", "no card"}};
    const auto card = [](bool not_closed_in) {
        auto device = Card("NVIDIA GeForce GTX 1050 Ti", true);
        device.not_closed_in = not_closed_in;
        return device;
    };
    const auto open = [](const LentChoice& choice) {
        return std::count_if(choice.paths.begin(), choice.paths.end(), [](const LentPath& path) { return path.open; });
    };
    SECTION("the card goes on through its other path") {
        const auto choice = ResolveLentDevices({card(false), Processor(false)}, kTwoCards, cuda);
        CHECK(choice.refusal == "");
        CHECK(Paths(choice) == Named({{DeviceType::OPENCL, 0}}));
        CHECK(open(choice) == 0);
        CHECK_FALSE(choice.only_open[0]);
    }
    SECTION("and through the better one by its owner's word, which opens that one alone") {
        const auto choice = ResolveLentDevices({card(true), Processor(true)}, kTwoCards, cuda);
        CHECK(Paths(choice) == Named({{DeviceType::CUDA, 0}, {DeviceType::OPENCL, 0}, {DeviceType::OPENCL, 2}, {DeviceType::CPU, 0}}));
        CHECK(open(choice) == 1);  // a job that takes OpenCL is closed in as before
        SetLentPaths(choice.paths);
        CHECK(LentOpen(DeviceType::CUDA, 0));
        CHECK_FALSE(LentOpen(DeviceType::OPENCL, 0));
        CHECK_FALSE(LentOpen(DeviceType::CPU, 0));
        CHECK_FALSE(LentOpen(DeviceType::OPENCL, 1));  // not lent
        EndLentOpen();
        CHECK_FALSE(LentOpen(DeviceType::CUDA, 0));
        CHECK(GetLentPaths()->size() == 4);
        SetLentPaths({});
        EndLentOpen();
        CHECK_FALSE(GetLentPaths());
    }
    SECTION("without a path that works it is not lent") {
        const auto choice = ResolveLentDevices({card(false), Processor(true)}, kTwoCards, both);
        CHECK(choice.refusal == "NVIDIA GeForce GTX 1050 Ti passed its check, but does not work closed in.");
        CHECK(choice.paths.empty());
        CHECK(choice.only_open[0]);
        CHECK_FALSE(choice.only_open[1]);
        CHECK(Paths(ResolveLentDevices({card(true)}, kTwoCards, both)) == Named({{DeviceType::CUDA, 0}, {DeviceType::OPENCL, 0}}));
    }
    SECTION("its word changes nothing while the best path works closed in") {
        const auto choice = ResolveLentDevices({card(true)}, kTwoCards, opencl);
        CHECK(Paths(choice) == Named({{DeviceType::CUDA, 0}}));
        CHECK(open(choice) == 0);
    }
    SECTION("a path that nobody tried counts as one that works") {
        CHECK(Paths(ResolveLentDevices({card(false)}, kTwoCards)) == Named({{DeviceType::CUDA, 0}, {DeviceType::OPENCL, 0}}));
    }
}

TEST_CASE("What was tried counts for that device, driver and build", "[lent][closed_in]") {
    cyxwiz::MachineCapability machine;
    machine.environment.cyxwiz_build = "1.0.8";
    for (const auto& route : kTwoCards) machine.routes.push_back({route, {}, false});
    auto& cuda = machine.routes[1].route;
    cuda.physical_fingerprint = "uuid:one";
    cuda.driver_version = "560.1";
    PathTrials remembered;
    Remember(remembered, machine, cuda, "no card");
    Remember(remembered, machine, machine.routes[2].route, "");
    Remember(remembered, machine, cuda, "still no card");  // the last one counts
    CHECK(remembered.size() == 2);
    const auto why = [&] {
        const auto trials = TrialsOf(machine, remembered);
        const auto* trial = TrialOf(trials, DeviceType::CUDA, 0);
        return trial ? trial->why : "nobody tried";
    };
    CHECK(why() == "still no card");
    CHECK(TrialOf(remembered, DeviceType::OPENCL, 1) == nullptr);
    SECTION("another driver") { cuda.driver_version = "561.0"; }
    SECTION("another card") { cuda.physical_fingerprint = "uuid:two"; }
    SECTION("another build of the node") { machine.environment.cyxwiz_build = "1.0.9"; }
    SECTION("a job could not begin there") { Forget(remembered, DeviceType::CUDA, 0); }
    CHECK(why() == "nobody tried");
}

TEST_CASE("The memory that is lent is the limit, as far as the path has it", "[lent]") {
    // Windows counts another total for a shared-memory card than its driver
    constexpr std::uint64_t kGigabyte = 1024ull * 1024 * 1024;
    SetNodeDeviceMemory({{DeviceType::OPENCL, 0, 8 * kGigabyte}});
    CHECK(LentDeviceBytes(DeviceType::OPENCL, 0) == 8 * kGigabyte);  // nothing chosen yet

    const auto lend = [](std::uint64_t memory_mb) {
        const auto choice = ResolveLentDevices({Card("Intel(R) Iris(R) Xe Graphics", true, 16000, memory_mb)}, kLaptop);
        REQUIRE(choice.refusal == "");
        SetLentPaths(choice.paths);
        return LentDeviceBytes(DeviceType::OPENCL, 0);
    };
    CHECK(lend(4096) == 4 * kGigabyte);
    CHECK(lend(16000) == 8 * kGigabyte);
    CHECK(NodeDeviceBytes(DeviceType::OPENCL, 0) == 8 * kGigabyte);
    CHECK(LentDeviceBytes(DeviceType::CUDA, 0) == 0);  // not known
    SetLentPaths({});
    SetNodeDeviceMemory({});
}

TEST_CASE("The central server knows a path by its device type", "[lent]") {
    CHECK(AllocationTypeOf(DeviceType::CPU) == kAllocCpu);
    CHECK(AllocationTypeOf(DeviceType::CUDA) == kAllocCuda);
    CHECK(AllocationTypeOf(DeviceType::OPENCL) == kAllocOpenCl);
    CHECK(AllocationTypeOf(DeviceType::ONEAPI) == kAllocOpenCl);  // until the protocol has oneAPI
    CHECK(AllocationTypeOf(DeviceType::METAL) == kAllocMetal);
    CHECK(AllocationTypeOf(DeviceType::VULKAN) == kAllocNone);
}
