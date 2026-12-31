// The computer does not go to sleep by itself while the node holds it awake, and the
// node knows when it runs on its battery.
#include <catch2/catch_test_macros.hpp>

#include "core/stay_awake.h"

#include <fstream>
#include <random>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <powrprof.h>
#endif

using namespace cyxwiz::servernode::core;
namespace fs = std::filesystem;

namespace {

// Another program may hold this computer awake too, so what the system says when
// nothing is asked is compared with, never expected.
#ifdef _WIN32
bool SystemStaysAwake() {
    ULONG state = 0;
    REQUIRE(CallNtPowerInformation(SystemExecutionState, nullptr, 0, &state, sizeof(state)) == 0);
    return (state & ES_SYSTEM_REQUIRED) != 0;
}
#endif

struct Supplies {
    fs::path folder = fs::temp_directory_path() / ("cyxwiz-supplies-" + std::to_string(std::random_device{}()));
    Supplies() { fs::create_directories(folder); }
    ~Supplies() {
        std::error_code ec;
        fs::remove_all(folder, ec);
    }
    void Add(const std::string& name, std::initializer_list<std::pair<const char*, const char*>> files) const {
        fs::create_directories(folder / name);
        for (const auto& [file, text] : files) std::ofstream(folder / name / file) << text << "\n";
    }
};

}  // namespace

TEST_CASE("The computer stays awake until the node lets go", "[stay_awake]") {
    StayAwake awake;
    CHECK_FALSE(awake.On());
    CHECK(awake.Set(false));
    if (!awake.Set(true)) {
        SKIP("this system has nobody to ask");
    }
    CHECK(awake.On());
    CHECK(awake.Set(true));  // once is enough
#ifdef _WIN32
    CHECK(SystemStaysAwake());
#endif
    CHECK(awake.Set(false));
    CHECK_FALSE(awake.On());
    CHECK(awake.Set(true));  // and again
}

#ifdef _WIN32
TEST_CASE("Nothing is left when the node ends", "[stay_awake]") {
    const bool before = SystemStaysAwake();
    {
        StayAwake awake;
        REQUIRE(awake.Set(true));
        CHECK(SystemStaysAwake());
    }
    CHECK(SystemStaysAwake() == before);
}
#endif

TEST_CASE("A laptop without its cable runs on its battery", "[stay_awake]") {
    const Supplies supplies;
    SECTION("a computer without a battery does not") {
        CHECK_FALSE(OnBattery(supplies.folder));
        CHECK_FALSE(OnBattery(supplies.folder / "not-there"));
    }
    SECTION("the cable is out") {
        supplies.Add("AC", {{"type", "Mains"}, {"online", "0"}});
        supplies.Add("BAT0", {{"type", "Battery"}, {"status", "Discharging"}});
        CHECK(OnBattery(supplies.folder));
    }
    SECTION("the cable is in") {
        supplies.Add("AC", {{"type", "Mains"}, {"online", "1"}});
        supplies.Add("BAT0", {{"type", "Battery"}, {"status", "Charging"}});
        CHECK_FALSE(OnBattery(supplies.folder));
    }
    SECTION("a full battery beside a cable that gives too little") {
        supplies.Add("AC", {{"type", "USB"}, {"online", "1"}});
        supplies.Add("BAT0", {{"type", "Battery"}, {"status", "Discharging"}});
        CHECK_FALSE(OnBattery(supplies.folder));
    }
    SECTION("the battery of a mouse does not count") {
        supplies.Add("hidpp_battery_0", {{"type", "Battery"}, {"scope", "Device"}, {"status", "Discharging"}});
        CHECK_FALSE(OnBattery(supplies.folder));
    }
}
