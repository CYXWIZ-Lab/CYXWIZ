// The sound player (audio_player.h; TOFIX251 251.19) on miniaudio's null
// device, which takes the samples in real time and plays nothing: a sound's
// start, its position, its end, Stop, a sound in place of another, closing in
// the middle, and what it refuses. Needs no sound card and makes no sound.

#include "../src/core/audio_player.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using cyxwiz::AudioPlayer;
using Clock = std::chrono::steady_clock;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

double Since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Waits up to `seconds` for `done`.
bool Within(double seconds, const std::function<bool()>& done) {
    const auto start = Clock::now();
    while (!done()) {
        if (Since(start) > seconds) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

std::shared_ptr<const std::vector<float>> Seconds(double seconds, int rate = 8000) {
    return std::make_shared<const std::vector<float>>(static_cast<size_t>(seconds * rate), 0.25f);
}

void TestToTheEnd() {
    std::puts("a sound plays to its end");
    AudioPlayer player(AudioPlayer::Output::Silent);
    Check(!player.Playing() && player.Position() == 0.0, "nothing plays before the first Play");
    auto sound = Seconds(0.6);
    const std::weak_ptr<const std::vector<float>> kept = sound;
    const auto start = Clock::now();
    const bool accepted = player.Play(std::move(sound), 8000, "clip");
    const double call = Since(start);
    Check(accepted && call < 0.05, "Play returns at once (" + std::to_string(call * 1000) + " ms)");
    Check(player.Playing() && player.Playing("clip") && !player.Playing("another"), "it plays, under its own name");

    bool forward = true, inside = true;
    size_t moves = 0;
    double last = 0.0;
    const bool ended = Within(10.0, [&] {
        const double at = player.Position();
        if (!player.Playing()) return true;
        if (at > last) ++moves;
        forward = forward && at >= last;
        inside = inside && at <= 0.6;
        last = at;
        return false;
    });
    const double lasted = Since(start);
    Check(ended && forward && inside && moves >= 5 && last > 0.3, "the position moves forward to its end (" +
                                                                      std::to_string(moves) + " moves, last " +
                                                                      std::to_string(last) + " s)");
    Check(lasted > 0.4, "and takes the sound's time (" + std::to_string(lasted) + " s for 0.6 s)");
    Check(!player.Playing("clip") && player.Position() == 0.0 && player.Error("clip").empty(),
          "then nothing plays, at position 0, without an error");
    Check(Within(5.0, [&] { return kept.expired(); }), "and the samples are let go");
    Check(player.Play(Seconds(0.1), 8000, "clip") && Within(5.0, [&] { return !player.Playing(); }) &&
              player.Error("clip").empty(),
          "it plays again");
}

void TestStop() {
    std::puts("Stop");
    AudioPlayer player(AudioPlayer::Output::Silent);
    player.Stop();
    Check(!player.Playing(), "with nothing playing, nothing happens");
    player.Play(Seconds(60), 8000, "long");
    Check(Within(5.0, [&] { return player.Position() > 0.05; }), "a long sound is under way");
    const auto start = Clock::now();
    player.Stop();
    Check(!player.Playing() && player.Position() == 0.0 && Since(start) < 0.05, "it stops at once");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    Check(!player.Playing() && player.Position() == 0.0 && player.Error("long").empty(), "and stays stopped");
    player.Play(Seconds(60), 8000, "long");
    player.Stop();  // before its device is open
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    Check(!player.Playing() && player.Position() == 0.0, "stopped before its device opened, it never starts");
}

void TestReplace() {
    std::puts("a sound in place of another");
    AudioPlayer player(AudioPlayer::Output::Silent);
    auto first = Seconds(60);
    const std::weak_ptr<const std::vector<float>> kept = first;
    player.Play(std::move(first), 8000, "first");
    Check(Within(5.0, [&] { return player.Position() > 0.1; }), "the first is under way");
    player.Play(Seconds(0.3, 16000), 16000, "second");
    Check(player.Playing("second") && !player.Playing("first") && player.Position() == 0.0,
          "the second takes its place, from its start");
    double furthest = 0.0;
    Check(Within(5.0,
                 [&] {
                     furthest = std::max(furthest, player.Position());
                     return !player.Playing();
                 }) &&
              furthest > 0.05 && furthest <= 0.3,
          "and plays to its own end, at its own rate (" + std::to_string(furthest) + " s)");
    Check(kept.expired(), "the first's samples are let go");
    for (int i = 0; i < 20; ++i) player.Play(Seconds(60), 8000 + i, std::to_string(i));
    Check(player.Playing("19") && Within(10.0, [&] { return player.Position() > 0.0; }),
          "of many in a row the last plays");
}

void TestFromAPlace() {
    std::puts("a sound from a place in it");
    AudioPlayer player(AudioPlayer::Output::Silent);
    const auto start = Clock::now();
    const bool played = player.Play(Seconds(60), 8000, "before", 59.7);
    const double first = player.Position();
    Check(played && first >= 59.7, "it starts there: " + std::to_string(first) + " s");
    double least = 60.0, furthest = 0.0;
    const bool ended = Within(5.0, [&] {
        const double at = player.Position();
        if (!player.Playing()) return true;
        least = std::min(least, at);
        furthest = std::max(furthest, at);
        return false;
    });
    Check(ended && least >= 59.7 && furthest <= 60.0 && Since(start) < 5.0,
          "and plays what is left of it (from " + std::to_string(least) + " to " + std::to_string(furthest) + " s in " +
              std::to_string(Since(start)) + " s)");
    // Another sound at the same place, as the window that compares two does.
    player.Play(Seconds(60), 8000, "before", 30.0);
    Check(Within(5.0, [&] { return player.Position() > 30.05; }), "one is under way");
    const double at = player.Position();
    player.Play(Seconds(60), 8000, "after", at);
    Check(player.Playing("after") && player.Position() >= at - 1.0 / 8000 &&
              Within(5.0, [&] { return player.Position() > at; }),
          "the other goes on from the same place");
    for (const double from : {60.0, 1000.0, -1.0})
        Check(player.Play(Seconds(60), 8000, "past", from) && player.Position() < 1.0,
              "from " + std::to_string(from) + " s, outside it, it starts at its start");
}

void TestRefusals() {
    std::puts("what cannot be played");
    AudioPlayer player(AudioPlayer::Output::Silent);
    Check(!player.Play(nullptr, 8000, "none") && player.Error("none") == "There is no sound to play.", "no sound");
    Check(!player.Play(Seconds(0), 8000, "empty") && player.Error("empty") == "There is no sound to play.",
          "an empty one");
    for (const int rate : {0, -8000, 999, 384001})
        Check(!player.Play(Seconds(1), rate, "rate") && !player.Playing() &&
                  player.Error("rate").find("A sound at " + std::to_string(rate) + " Hz cannot be played") == 0,
              "a rate of " + std::to_string(rate) + " Hz");
    Check(player.Error("empty").empty(), "an error is its own sound's");
    player.Play(Seconds(60), 8000, "good");
    Check(Within(5.0, [&] { return player.Position() > 0.0; }) && player.Error("rate").empty(),
          "a good one plays after them");
    Check(!player.Play(Seconds(1), 0, "rate") && !player.Playing(), "a refused one still ends what played");
    for (const int rate : {1000, 384000})
        Check(player.Play(Seconds(0.1, rate), rate, "edge") && Within(5.0, [&] { return !player.Playing(); }) &&
                  player.Error("edge").empty(),
              std::to_string(rate) + " Hz plays");
}

void TestClosing() {
    std::puts("closing");
    { const AudioPlayer unused(AudioPlayer::Output::Silent); }
    auto start = Clock::now();
    {
        AudioPlayer player(AudioPlayer::Output::Silent);
        player.Play(Seconds(60), 8000, "long");
        Within(5.0, [&] { return player.Position() > 0.05; });
        start = Clock::now();
    }
    Check(Since(start) < 1.0,
          "in the middle of a sound does not wait for its end (" + std::to_string(Since(start)) + " s)");
    {
        AudioPlayer player(AudioPlayer::Output::Silent);
        player.Play(Seconds(60), 8000, "long");
        start = Clock::now();
    }
    Check(Since(start) < 2.0, "nor while its device opens (" + std::to_string(Since(start)) + " s)");
}

}  // namespace

int main() {
    std::puts("test_audio_player");
    TestToTheEnd();
    TestStop();
    TestReplace();
    TestFromAPlace();
    TestRefusals();
    TestClosing();
    if (failures) std::printf("FAILED: %d checks\n", failures);
    else std::puts("all checks passed");
    return failures ? 1 : 0;
}
