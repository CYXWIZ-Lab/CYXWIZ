// A sound of any length through a model that takes a piece at a time
// (sound_pieces.h; TOFIX251 251.21d): the pieces cover the sound and share what
// they should; a model that changes nothing gives the sound back for every
// length around the edges; a model that hears a little to each side gives what
// it gives for the whole sound in one go; pieces of one length go together;
// stopping; and what cannot be cut. No device.

#include "../src/core/sound_pieces.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using cyxwiz::RunInPieces;
using cyxwiz::SoundPieces;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

// Values without a pattern, from -1 to 1.
std::vector<float> Sound(size_t samples) {
    std::vector<float> out(samples);
    unsigned seed = 7;
    for (float& value : out) {
        seed = seed * 1664525u + 1013904223u;
        value = static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
    }
    return out;
}

double Apart(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i]));
    return most;
}

std::vector<float> Same(const std::vector<float>& pieces, size_t, int64_t) { return pieces; }

void TestWhere() {
    std::puts("where the sound is cut");
    const SoundPieces pieces = SoundPieces::Of(1000, 100, 32);
    Check(pieces.piece == 1000 && pieces.step == 896, "pieces start on the frames: every 896 samples, sharing 104");
    for (const int64_t samples : {1, 999, 1000, 1001, 1896, 1897, 1898, 5000}) {
        const size_t count = pieces.Count(samples);
        bool cover = count > 0 && pieces.First(0) == 0;
        for (size_t i = 0; i < count; ++i) {
            const int64_t length = pieces.Length(i, samples);
            const bool last = i + 1 == count;
            cover = cover && length >= 1 && (last || length == 1000) &&
                    (!last || pieces.First(i) + length == samples) && (i == 0 || length > 1000 - 896);
        }
        Check(cover, std::to_string(samples) + " samples: " + std::to_string(count) +
                         " pieces, full but the last, which ends with the sound and has more than it shares");
    }
    Check(pieces.Count(0) == 0 && pieces.Count(1000) == 1 && pieces.Count(1001) == 2 && pieces.Count(1896) == 2 &&
              pieces.Count(1897) == 3,
          "one piece up to its length, one more every step");
    const std::vector<std::array<int64_t, 3>> impossible = {
        {0, 0, 1}, {100, 100, 1}, {100, 90, 32}, {100, 10, 0}, {100, -1, 1}};
    for (const auto& [piece, overlap, hop] : impossible) {
        bool refused = false;
        try {
            (void)SoundPieces::Of(piece, overlap, hop);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "refused: " + std::to_string(piece) + " sharing " + std::to_string(overlap) + ", frames of " +
                           std::to_string(hop));
    }
}

void TestPassThrough() {
    std::puts("a model that changes nothing");
    const SoundPieces pieces = SoundPieces::Of(1000, 100, 32);
    for (const size_t samples : {1, 7, 999, 1000, 1001, 1002, 1100, 1895, 1896, 1897, 2792, 2793, 12345}) {
        const auto sound = Sound(samples);
        std::vector<float> made;
        const bool done = RunInPieces(sound, pieces, 4, Same, {}, made);
        Check(done && made == sound, std::to_string(samples) + " samples come back as they were");
    }
    // The two shares of a sample add up to 1 whatever the two pieces hold.
    size_t piece = 0;
    std::vector<float> made;
    RunInPieces(std::vector<float>(1896, 0.0f), pieces, 1,
                [&](const std::vector<float>& in, size_t, int64_t) {
                    return std::vector<float>(in.size(), piece++ == 0 ? 1.0f : 0.0f);
                },
                {}, made);
    std::vector<float> other;
    piece = 0;
    RunInPieces(std::vector<float>(1896, 0.0f), pieces, 1,
                [&](const std::vector<float>& in, size_t, int64_t) {
                    return std::vector<float>(in.size(), piece++ == 0 ? 0.0f : 1.0f);
                },
                {}, other);
    double off = 0.0;
    bool falls = true;
    for (size_t i = 0; i < made.size(); ++i) {
        off = std::max(off, std::fabs(1.0 - made[i] - other[i]));
        falls = falls && (i == 0 || made[i] <= made[i - 1]);
    }
    Check(off < 1e-6 && falls, "the shares of two pieces add up to 1 (" + std::to_string(off) + " off)");
    Check(made[896 + 25] == 1.0f && made[896 + 26] < 1.0f && made[896 + 77] > 0.0f && made[896 + 78] == 0.0f,
          "a quarter of what they share comes from one piece alone at each end, the half between fades");
}

// The mean of a sample and `reach` on each side of it, silence past the ends.
std::vector<float> Smooth(const std::vector<float>& pieces, size_t count, int64_t samples, int64_t reach) {
    std::vector<float> out(pieces.size());
    for (size_t p = 0; p < count; ++p)
        for (int64_t i = 0; i < samples; ++i) {
            double sum = 0.0;
            for (int64_t j = std::max<int64_t>(0, i - reach); j <= std::min(samples - 1, i + reach); ++j)
                sum += pieces[p * static_cast<size_t>(samples) + static_cast<size_t>(j)];
            out[p * static_cast<size_t>(samples) + static_cast<size_t>(i)] =
                static_cast<float>(sum / static_cast<double>(2 * reach + 1));
        }
    return out;
}

void TestShortReach() {
    std::puts("a model that hears a little to each side");
    const SoundPieces pieces = SoundPieces::Of(1000, 200, 1);  // 50 samples from one piece alone
    for (const size_t samples : {600, 1000, 1001, 1010, 1801, 4321}) {
        const auto sound = Sound(samples);
        const auto whole = Smooth(sound, 1, static_cast<int64_t>(samples), 50);
        std::vector<float> made, further;
        RunInPieces(sound, pieces, 3,
                    [](const std::vector<float>& in, size_t count, int64_t each) { return Smooth(in, count, each, 50); }, {},
                    made);
        Check(Apart(made, whole) < 1e-6, std::to_string(samples) + " samples: as in one go (" +
                                             std::to_string(Apart(made, whole)) + " apart)");
    }
    // One that hears further than that does not: the bound above is not idle.
    const auto sound = Sound(4321);
    std::vector<float> made;
    RunInPieces(sound, pieces, 3,
                [](const std::vector<float>& in, size_t count, int64_t each) { return Smooth(in, count, each, 90); }, {}, made);
    Check(Apart(made, Smooth(sound, 1, 4321, 90)) > 1e-4, "one that hears further than they share alone differs at the seams");
}

void TestBatches() {
    std::puts("how the pieces go");
    const SoundPieces pieces = SoundPieces::Of(1000, 100, 1);
    std::vector<std::pair<size_t, int64_t>> batches;
    std::vector<std::pair<size_t, size_t>> asked;
    std::vector<float> made;
    RunInPieces(Sound(6500), pieces, 3,
                [&](const std::vector<float>& in, size_t count, int64_t samples) {
                    Check(in.size() == count * static_cast<size_t>(samples), "a batch holds its pieces, whole");
                    batches.push_back({count, samples});
                    return in;
                },
                [&](size_t done, size_t count) {
                    asked.push_back({done, count});
                    return true;
                },
                made);
    Check(batches == std::vector<std::pair<size_t, int64_t>>{{3, 1000}, {3, 1000}, {1, 1000}, {1, 200}},
          "three at a time, and the shorter last one alone");
    Check(asked == std::vector<std::pair<size_t, size_t>>{{0, 8}, {3, 8}, {6, 8}, {7, 8}}, "asked before each batch");

    size_t ran = 0;
    const bool done = RunInPieces(Sound(6500), pieces, 1,
                                  [&](const std::vector<float>& in, size_t, int64_t) {
                                      ++ran;
                                      return in;
                                  },
                                  [](size_t at, size_t) { return at < 2; }, made);
    Check(!done && ran == 2, "stopped before the third piece, no other runs");

    bool refused = false;
    try {
        RunInPieces(Sound(10), pieces, 1, [](const std::vector<float>&, size_t, int64_t) { return std::vector<float>(9); },
                    {}, made);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    Check(refused, "a model that gives another length is refused");
    Check(RunInPieces({}, pieces, 1, Same, {}, made) && made.empty(), "no sound: nothing to do");
}

}  // namespace

int main() {
    std::puts("test_sound_pieces");
    TestWhere();
    TestPassThrough();
    TestShortReach();
    TestBatches();
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
