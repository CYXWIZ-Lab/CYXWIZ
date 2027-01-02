// Whether this computer's owner uses the card that the node lends: read from the counters of
// Windows, and judged over minutes.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/card_use.h"
#include "core/own_work.h"

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

using namespace cyxwiz::servernode::core;
using Catch::Approx;

namespace {

const std::string kCard = "luid_0x00000000_0x0000C787_", kOtherCard = "luid_0x00000000_0x0000CBFD_";

EngineUse Line(int process, const std::string& card, int engine, const std::string& type, double percent) {
    return {"pid_" + std::to_string(process) + "_" + card + "phys_0_eng_" + std::to_string(engine) + "_engtype_" + type, percent};
}

CardUse Uses(float others, float node = 0.0f) {
    CardUse use;
    use.others = others;
    use.node = node;
    return use;
}

// A look every ten seconds for so long. Returns the time after it
std::int64_t Go(OwnWork& work, std::int64_t now, std::int64_t seconds, const CardUse& use) {
    for (const auto end = now + seconds; now < end; now += 10) work.Saw(use, now);
    return now;
}

constexpr std::int64_t kNow = 1'800'000'000;

}  // namespace

TEST_CASE("The use of a card is told apart by program", "[own_work]") {
    const std::vector<EngineUse> lines = {
        Line(7, kCard, 0, "3D", 40.0),  Line(8, kCard, 0, "3D", 12.0), Line(9, kCard, 0, "3D", 30.0),
        Line(8, kCard, 3, "", 20.0),    // NVIDIA's computing engine
        Line(8, kOtherCard, 0, "3D", 95.0)};
    const auto use = UseOf(lines, kCard, {7});
    CHECK(use.all == Approx(0.82f));
    CHECK(use.node == Approx(0.40f));
    CHECK(use.others == Approx(0.42f));
    CHECK(use.busiest == 8);  // 12 and 20, against 30
    CHECK(UseOf(lines, kOtherCard, {7}).others == Approx(0.95f));
    CHECK(UseOf(lines, kOtherCard, {8}).others == 0.0f);
    CHECK(UseOf(lines, kOtherCard, {8}).busiest == 0);
    CHECK(UseOf({}, kCard, {7}).all == 0.0f);
    // The node's jobs train in programs of their own
    CHECK(UseOf(lines, kCard, {7, 9}).node == Approx(0.70f));
    CHECK(UseOf(lines, kCard, {7, 9}).others == Approx(0.20f));
}

TEST_CASE("A video, a copy and an impossible number are no work", "[own_work]") {
    std::vector<EngineUse> lines = {Line(8, kCard, 0, "3D", 9.0), Line(8, kCard, 1, "VideoDecode", 80.0),
                                    Line(8, kCard, 2, "Copy", 70.0), Line(8, kCard, 5, "VideoProcessing", 60.0),
                                    Line(8, kCard, 6, "NVENC_1", 65.0)};
    auto use = UseOf(lines, kCard, {7});
    CHECK(use.all == Approx(0.80f));  // the Task Manager shows it all the same
    CHECK(use.others == Approx(0.09f));

    // Seen on 31 December 2026, for a program that had just started
    lines.push_back(Line(9, kCard, 0, "3D", 18053983454039.0));
    lines.push_back(Line(9, kCard, 0, "3D", -3.0));
    lines.push_back({"no name of an engine", 50.0});
    use = UseOf(lines, kCard, {7});
    CHECK(use.others == Approx(0.09f));
    CHECK(use.busiest == 8);
    CHECK(UseOf({Line(8, kCard, 0, "3D", 100.4)}, kCard, {7}).others == 1.0f);
    CHECK(UseOf({Line(8, kCard, 0, "3D", 180.0)}, kCard, {7}).others == 1.0f);  // a long computation, counted at its end
}

TEST_CASE("Three minutes of work make the card busy, and five quiet ones free it", "[own_work]") {
    OwnWork work;
    auto now = Go(work, kNow, 60, Uses(0.11f));  // a desktop
    CHECK(work.Since() == 0);
    const auto begins = now;
    now = Go(work, now, 170, Uses(0.9f));
    CHECK(work.Since() == 0);
    now = Go(work, now, 50, Uses(0.9f));
    CHECK(work.Since() >= begins);  // when it began, and not when it was noticed
    CHECK(work.Since() <= begins + 20);
    CHECK(work.Use() == Approx(0.9f));
    const auto since = work.Since();

    now = Go(work, now, 280, Uses(0.05f));
    CHECK(work.Since() == since);
    now = Go(work, now, 30, Uses(0.9f));  // it goes on: the quiet time begins anew
    now = Go(work, now, 290, Uses(0.05f));
    CHECK(work.Since() == since);
    now = Go(work, now, 60, Uses(0.05f));
    CHECK(work.Since() == 0);
}

TEST_CASE("Peaks, a desktop and a pause between two pictures decide nothing", "[own_work]") {
    OwnWork work;
    std::int64_t now = kNow;
    for (int i = 0; i < 60; ++i) now = Go(work, Go(work, now, 20, Uses(1.0f)), 40, Uses(0.05f));
    CHECK(work.Since() == 0);  // a third of the time
    now = Go(work, now, 1800, Uses(0.24f));
    CHECK(work.Since() == 0);

    // A program that draws one picture after another rests for a moment between them
    for (int i = 0; i < 8; ++i) now = Go(work, Go(work, now, 50, Uses(1.0f)), 10, Uses(0.0f));
    CHECK(work.Since() > 0);
}

TEST_CASE("Beside a job the owner's program counts by what the job leaves", "[own_work]") {
    OwnWork game, desktop, light;
    Go(game, kNow, 240, Uses(0.46f, 0.50f));
    CHECK(game.Since() > 0);
    Go(desktop, kNow, 600, Uses(0.05f, 0.95f));
    CHECK(desktop.Since() == 0);
    Go(light, kNow, 600, Uses(0.30f, 0.20f));
    CHECK(light.Since() == 0);
}

TEST_CASE("The time that a computer slept is no work and no rest", "[own_work]") {
    OwnWork work;
    work.Saw(Uses(0.9f), kNow);
    work.Saw(Uses(0.9f), kNow + 8 * 3600);
    CHECK(work.Since() == 0);
    auto now = Go(work, kNow + 8 * 3600 + 10, 240, Uses(0.9f));
    REQUIRE(work.Since() > 0);
    work.Saw(Uses(0.0f), now);
    work.Saw(Uses(0.0f), now + 8 * 3600);
    CHECK(work.Since() > 0);  // it is seen for five minutes first
    now = Go(work, now + 8 * 3600 + 10, 340, Uses(0.0f));
    CHECK(work.Since() == 0);

    // A clock that goes back
    Go(work, now, 240, Uses(0.9f));
    REQUIRE(work.Since() > 0);
    work.Saw(Uses(0.0f), kNow);
    CHECK(work.Since() > 0);
    Go(work, kNow + 10, 340, Uses(0.0f));
    CHECK(work.Since() == 0);
    work.Forget();
    CHECK(work.Use() == 0.0f);
}

TEST_CASE("Counters that answer no more do not keep the machine out for ever", "[own_work]") {
    OwnWork work;
    const auto now = Go(work, kNow, 240, Uses(0.9f));
    REQUIRE(work.Since() > 0);
    work.SawNothing(now);
    work.SawNothing(now + 280);
    CHECK(work.Since() > 0);
    work.SawNothing(now + 300);
    CHECK(work.Since() == 0);
    CHECK(work.Use() == 0.0f);
}

#ifdef _WIN32
TEST_CASE("This system counts the use of its cards, quickly enough", "[own_work]") {
    REQUIRE(CardCounters::Known());
    CardCounters counters;
    counters.Read();
    REQUIRE(counters.Work());
    CHECK_FALSE(counters.Of(kCard));  // a use is that between two reads
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto begins = std::chrono::steady_clock::now();
    counters.Read();
    const auto use = counters.Of("luid_");
    const auto took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begins).count();
    WARN("one look: " << took << " ms");
    CHECK(took < 500.0);
    if (use) {  // a machine of GitHub has no card
        CHECK(use->all <= 1.0f);
        CHECK(use->others <= use->all);
    }
    CHECK_FALSE(counters.Of(""));
    CHECK(ProgramName(GetCurrentProcessId()) == "test_own_work");  // it says nothing of itself
    CHECK(ProgramName(4) == "System");  // nobody may open it
    CHECK(ProgramName(0).empty());
    CHECK(ProgramName(0xFFFFFFF0).empty());
}
#endif
