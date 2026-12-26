// The pitch of speech (audio::MeasurePitch, cyxwiz/audio_dsp.h) on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects:
//   - against the same sums and the same path written as straight loops in
//     float64 (fixtures/audio_pitch_reference.json from
//     computation_truth/reference/generate_audio_pitch_fixtures.py): the same
//     frames voiced, the same period found, Hz within 1e-3;
//   - against known pitches: harmonic tones of 70 to 550 Hz at four rates, with
//     and without their fundamental, a glide (which shows where a frame lies),
//     the tiny speech corpus's tones, a jump of an octave, sounds that start and
//     stop;
//   - against what has no pitch: silence, noise, a hum under the range, a hum
//     far quieter than the clip;
//   - and what must hold whatever the values: a clip gives the same alone and
//     in a batch, samples after its end are never read, the frames are the mel
//     spectrogram's for every clip length, and every refusal.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "oracle_test.h"

#include <cyxwiz/audio_dsp.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace audio = cyxwiz::audio;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kReferenceTolerance = 1e-3;  // a neighbouring lag is 2.9e-3 or more away
constexpr double kToneTolerance = 5e-3;

int failures = 0;
int checks = 0;

void Expect(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

audio::AudioFeatureSpec Mel(int rate, int n_fft, int hop, bool center = true) {
    audio::AudioFeatureSpec spec;
    spec.sample_rate = rate;
    spec.n_fft = n_fft;
    spec.hop_length = hop;
    spec.center = center;
    return spec;
}

af::array Clip(const std::vector<float>& samples) {
    return af::array(static_cast<dim_t>(samples.size()), samples.data());
}

std::vector<float> Measure(const std::vector<float>& samples, const audio::AudioFeatureSpec& mel,
                           const audio::PitchSpec& pitch = {}) {
    return Host(audio::MeasurePitch(Clip(samples), mel, pitch));
}

// Harmonics 1, 2, .. of `hz` with the given sizes.
std::vector<float> Tone(int rate, int count, double hz, const std::vector<double>& sizes, double size = 0.2) {
    std::vector<float> out(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        double value = 0.0;
        for (size_t k = 0; k < sizes.size(); ++k)
            value += sizes[k] * std::sin(2.0 * kPi * hz * static_cast<double>(k + 1) * i / rate + 0.7 * static_cast<double>(k));
        out[static_cast<size_t>(i)] = static_cast<float>(size * value);
    }
    return out;
}

// The sample frame j is centred on.
int Centre(const audio::AudioFeatureSpec& mel, size_t j) {
    return static_cast<int>(j) * mel.HopLength() + (mel.center ? 0 : mel.n_fft / 2);
}

int PieceLength(int rate, const audio::PitchSpec& pitch = {}) {
    return 3 * static_cast<int>(std::ceil(rate / pitch.f_min)) + 2;
}

size_t Voiced(const std::vector<float>& hz) {
    return static_cast<size_t>(std::count_if(hz.begin(), hz.end(), [](float v) { return v != 0.0f; }));
}

// The largest relative error over the frames that lie inside the clip; an
// unvoiced one counts as an error of 1.
double WorstInside(const std::vector<float>& hz, const audio::AudioFeatureSpec& mel, int samples, double expected,
                   const audio::PitchSpec& pitch = {}) {
    const int margin = PieceLength(mel.sample_rate, pitch);
    double worst = 0.0;
    int seen = 0;
    for (size_t j = 0; j < hz.size(); ++j) {
        const int centre = Centre(mel, j);
        if (centre < margin || centre > samples - margin) continue;
        ++seen;
        const double error = std::fabs(hz[j] / expected - 1.0);
        worst = std::max(worst, std::isfinite(error) ? error : std::numeric_limits<double>::infinity());
    }
    return seen > 0 ? worst : std::numeric_limits<double>::infinity();
}

void TestReference() {
    std::cout << "Against the straight loops\n";
    std::ifstream file(CYXWIZ_AUDIO_PITCH_FIXTURE);
    if (!file) throw std::runtime_error("the pitch reference fixture is missing");
    const json fixture = json::parse(file);
    Expect(fixture.at("schema_version") == 1, "the fixture has schema version 1");
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name");
        std::vector<float> samples;
        for (const int value : c.at("samples")) samples.push_back(static_cast<float>(value) / 32768.0f);
        audio::PitchSpec pitch;
        pitch.f_min = c.at("f_min");
        pitch.f_max = c.at("f_max");
        pitch.threshold = c.at("threshold");
        const auto hz = Measure(samples, Mel(c.at("sample_rate"), c.at("n_fft"), c.at("hop"), c.at("center")), pitch);
        const auto expected = c.at("hz").get<std::vector<double>>();
        const auto undecided = c.at("undecided").get<std::vector<size_t>>();
        Expect(hz.size() == expected.size(), name + ": " + std::to_string(hz.size()) + " frames, expected " +
                                                 std::to_string(expected.size()));
        if (hz.size() != expected.size()) continue;
        double worst = 0.0;
        for (size_t j = 0; j < hz.size(); ++j) {
            if (std::find(undecided.begin(), undecided.end(), j) != undecided.end()) continue;
            const std::string at = name + ", frame " + std::to_string(j) + ": " + std::to_string(hz[j]) + " Hz, expected " +
                                   std::to_string(expected[j]);
            Expect((hz[j] != 0.0f) == (expected[j] != 0.0), at + " (voicing)");
            if (hz[j] == 0.0f || expected[j] == 0.0) continue;
            const double error = std::fabs(hz[j] / expected[j] - 1.0);
            Expect(error <= kReferenceTolerance, at);
            worst = std::max(worst, error);
        }
        std::printf("  %-20s %3zu frames, %3zu voiced, worst error %.2e\n", name.c_str(), hz.size(), Voiced(hz), worst);
    }
}

void TestTones() {
    std::cout << "Harmonic tones\n";
    for (const int rate : {8000, 16000, 22050, 44100}) {
        const int samples = rate / 2;
        const auto mel = Mel(rate, 1024, 256);
        for (const bool fundamental : {true, false}) {
            double worst = 0.0, worst_at = 0.0;
            for (int hz = 70; hz <= 550; hz += 15) {
                const auto tone = Tone(rate, samples, hz, {fundamental ? 1.0 : 0.0, 0.5, 0.33, 0.25, 0.2});
                const double error = WorstInside(Measure(tone, mel), mel, samples, hz);
                if (error >= worst) worst = error, worst_at = hz;
            }
            const std::string name = std::to_string(rate) + " Hz, " + (fundamental ? "five harmonics" : "no fundamental");
            std::printf("  %-32s worst error %.2e (at %.0f Hz)\n", name.c_str(), worst, worst_at);
            Expect(worst <= kToneTolerance, name + ": error " + std::to_string(worst) + " at " + std::to_string(worst_at) + " Hz");
        }
    }
}

// A pitch that rises 200 Hz a second: an error in where a frame lies shows as
// one in Hz. The lag found moves the measured place by at most a quarter of the
// lag range.
void TestGlide() {
    std::cout << "A glide from 100 to 300 Hz\n";
    struct Setting { int rate, n_fft, hop; };
    for (const Setting s : {Setting{8000, 512, 128}, Setting{16000, 800, 200}, Setting{22050, 1024, 256}, Setting{44100, 2048, 512}}) {
        std::vector<float> glide(static_cast<size_t>(s.rate));
        for (int i = 0; i < s.rate; ++i) {
            const double t = static_cast<double>(i) / s.rate, turn = 2.0 * kPi * (100.0 * t + 100.0 * t * t);
            double value = 0.0;
            for (int k = 1; k <= 5; ++k) value += std::sin(k * turn) / k;
            glide[static_cast<size_t>(i)] = static_cast<float>(0.2 * value);
        }
        const double bound = (std::ceil(s.rate / 65.0) - std::floor(s.rate / 600.0)) / 4.0 / s.rate + 0.0007;
        for (const bool center : {true, false}) {
            const auto mel = Mel(s.rate, s.n_fft, s.hop, center);
            const auto hz = Measure(glide, mel);
            double early = 0.0, late = 0.0;
            for (size_t j = 0; j < hz.size(); ++j) {
                const int centre = Centre(mel, j);
                if (centre < PieceLength(s.rate) || centre > s.rate - PieceLength(s.rate)) continue;
                const double seconds = (hz[j] - (100.0 + 200.0 * centre / s.rate)) / 200.0;
                early = std::min(early, seconds);
                late = std::max(late, seconds);
            }
            std::printf("  %d Hz, center %d: read from %.2f ms before to %.2f ms after the frame's centre (bound %.2f)\n",
                        s.rate, center ? 1 : 0, -1000.0 * early, 1000.0 * late, 1000.0 * bound);
            Expect(-early <= bound && late <= bound, "the glide at " + std::to_string(s.rate) + " Hz is read off its frames' centres");
        }
    }
}

// The tones of examples/datasets/make_tiny_speech.py: periods down to 4.5
// samples, and a third overtone that folds back over half the sample rate (n
// of the middle speaker: 4,299 Hz sounds at 3,701 Hz).
void TestTinyCorpus() {
    std::cout << "The tiny speech corpus's tones\n";
    struct Speaker { const char* name; double pitch, second, third; };
    audio::PitchSpec pitch;
    pitch.f_min = 250.0f;
    pitch.f_max = 2000.0f;
    const auto mel = Mel(8000, 256, 128);
    double worst = 0.0;
    for (const Speaker s : {Speaker{"low", 0.8, 0.3, 0.15}, Speaker{"mid", 1.0, 0.1, 0.25}, Speaker{"high", 1.25, 0.1, 0.05}})
        for (const double tone : {400.0, 480.0, 576.0, 691.0, 829.0, 995.0, 1194.0, 1433.0}) {
            const double hz = s.pitch * tone;
            const double error = WorstInside(Measure(Tone(8000, 2400, hz, {1.0, s.second, s.third}), mel, pitch), mel, 2400, hz, pitch);
            Expect(error <= 0.02, std::string("speaker ") + s.name + ", " + std::to_string(hz) + " Hz: error " + std::to_string(error));
            worst = std::max(worst, error);
        }
    std::printf("  24 tones, worst error %.2e\n", worst);
}

void TestUnvoiced() {
    std::cout << "What has no pitch\n";
    const auto mel = Mel(16000, 800, 200);
    Expect(Voiced(Measure(std::vector<float>(16000, 0.0f), mel)) == 0, "silence has no pitch");
    Expect(Voiced(Measure(std::vector<float>(16000, 0.3f), mel)) == 0, "a constant has no pitch");
    const af::array keys = af::range(af::dim4(8), 0, u64) + 25202;
    const auto noise = Host(audio::MeasurePitch(audio::CounterNormal(16000, keys) * 0.1f, mel));
    std::printf("  white noise: %zu of %zu frames voiced\n", Voiced(noise), noise.size());
    Expect(Voiced(noise) * 100 <= noise.size(), "white noise has a pitch in at most 1 % of its frames");
    const auto hum = Measure(Tone(16000, 16000, 50.0, {1.0}), mel);
    Expect(Voiced(hum) == 0, "a 50 Hz hum lies under the range: " + std::to_string(Voiced(hum)) + " frames voiced");

    // A hum 60 dB under the clip's tone, then one 40 dB under it.
    for (const double quiet : {0.0003, 0.003}) {
        auto clip = Tone(16000, 8000, 200.0, {1.0}, 0.3);
        const auto after = Tone(16000, 8000, 120.0, {1.0}, quiet);
        clip.insert(clip.end(), after.begin(), after.end());
        const auto hz = Measure(clip, mel);
        size_t voiced = 0, frames = 0;
        for (size_t j = 0; j < hz.size(); ++j)
            if (Centre(mel, j) > 8000 + PieceLength(16000) && Centre(mel, j) < 16000 - PieceLength(16000)) {
                ++frames;
                voiced += hz[j] != 0.0f ? 1 : 0;
            }
        const bool heard = quiet > 0.001;
        Expect(frames > 0 && voiced == (heard ? frames : 0),
               std::string("a hum ") + (heard ? "40" : "60") + " dB under the tone before it: " + std::to_string(voiced) +
                   " of " + std::to_string(frames) + " frames voiced");
    }
}

// Tone, silence, tone: the voiced frames start and stop within one window of
// the sound, none in the middle of the silence.
void TestStartStop() {
    std::cout << "Tone, silence, tone\n";
    const int rate = 16000, part = 6400;
    auto clip = Tone(rate, part, 180.0, {1.0, 0.5, 0.33});
    clip.resize(2 * part, 0.0f);
    const auto last = Tone(rate, part, 260.0, {1.0, 0.5, 0.33});
    clip.insert(clip.end(), last.begin(), last.end());
    const auto mel = Mel(rate, 800, 200);
    const auto hz = Measure(clip, mel);
    const int window = PieceLength(rate);
    for (size_t j = 0; j < hz.size(); ++j) {
        const int centre = Centre(mel, j);
        const std::string at = "frame " + std::to_string(j) + ": " + std::to_string(hz[j]) + " Hz";
        if (centre > part + window && centre < 2 * part - window) Expect(hz[j] == 0.0f, at + " in the silence");
        if (centre > window && centre < part - window) Expect(std::fabs(hz[j] / 180.0 - 1.0) < kToneTolerance, at + " in the first tone");
        if (centre > 2 * part + window && centre < 3 * part - window)
            Expect(std::fabs(hz[j] / 260.0 - 1.0) < kToneTolerance, at + " in the second tone");
    }
}

// Two tones an octave apart, one straight after the other: the path follows the
// jump, both ways, within one window of where it is, at every hop.
void TestOctaveJump() {
    std::cout << "A jump of an octave\n";
    struct Jump { double from, to; };
    const int part = 4000;
    for (const int hop : {64, 128, 200, 400})
        for (const Jump jump : {Jump{150.0, 300.0}, Jump{300.0, 150.0}, Jump{100.0, 200.0}, Jump{220.0, 440.0}}) {
            auto clip = Tone(8000, part, jump.from, {1.0, 0.5, 0.33});
            const auto second = Tone(8000, part, jump.to, {1.0, 0.5, 0.33});
            clip.insert(clip.end(), second.begin(), second.end());
            const auto mel = Mel(8000, 512, hop);
            const auto hz = Measure(clip, mel);
            const int window = PieceLength(8000);
            size_t wrong = 0;
            for (size_t j = 0; j < hz.size(); ++j) {
                const int centre = Centre(mel, j);
                if (centre < window || centre > 2 * part - window || std::abs(centre - part) < window) continue;
                wrong += std::fabs(hz[j] / (centre < part ? jump.from : jump.to) - 1.0) < 0.01 ? 0 : 1;
            }
            Expect(wrong == 0, std::to_string(static_cast<int>(jump.from)) + " to " + std::to_string(static_cast<int>(jump.to)) +
                                   " Hz, hop " + std::to_string(hop) + ": " + std::to_string(wrong) + " frames do not follow");
        }
}

void TestBatch() {
    std::cout << "A clip alone and in a batch\n";
    // Long enough for several blocks of frames.
    const int samples = 60000;
    const std::vector<int> lengths = {60000, 4200, 1700, 300, 100, 0, 23456, 401};
    // The last frame of the 94 Hz clip is voiced only because the path ends
    // there: one that ran on into the padding would change its voicing.
    const std::vector<double> pitches = {90.0, 94.0, 164.0, 201.0, 238.0, 275.0, 312.0, 349.0};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> batch;
    std::vector<std::vector<float>> own;
    for (size_t c = 0; c < lengths.size(); ++c) {
        // The first clip is the loudest: the silence rule must not look at it.
        auto clip = Tone(16000, lengths[c], pitches[c], {1.0, 0.5}, c == 0 ? 0.6 : 0.0005 * static_cast<double>(c));
        own.push_back(clip);
        clip.resize(static_cast<size_t>(samples), nan);
        batch.insert(batch.end(), clip.begin(), clip.end());
    }
    const dim_t count = static_cast<dim_t>(lengths.size());
    for (const bool center : {true, false})
        for (const int hop : {200, 300}) {
            const auto mel = Mel(16000, 800, hop, center);
            const std::string name = std::string("center ") + (center ? "on" : "off") + ", hop " + std::to_string(hop);
            const af::array result = audio::MeasurePitch(af::array(samples, count, batch.data()), af::array(count, lengths.data()), mel);
            const int64_t frames = audio::FrameCount(mel, samples);
            Expect(result.type() == f32 && result.dims() == af::dim4(1, frames, count), name + ": the result is (1, frames, clips) float32");
            const auto together = Host(result);
            for (size_t c = 0; c < lengths.size(); ++c) {
                const int64_t real = audio::FrameCount(mel, lengths[c]);
                const auto alone = real > 0 ? Measure(own[c], mel) : std::vector<float>{};
                Expect(static_cast<int64_t>(alone.size()) == real, name + ": one value per frame of clip " + std::to_string(c));
                double worst = 0.0;
                bool rest = true;
                for (int64_t j = 0; j < frames; ++j) {
                    const float value = together[c * static_cast<size_t>(frames) + static_cast<size_t>(j)];
                    if (j >= real) {
                        rest = rest && value == 0.0f;
                        continue;
                    }
                    const float expected = alone[static_cast<size_t>(j)];
                    const double error = (value == 0.0f) != (expected == 0.0f) || !std::isfinite(value) ? 1.0
                                         : expected == 0.0f ? 0.0 : std::fabs(value / expected - 1.0);
                    worst = std::max(worst, error);
                }
                const std::string clip = name + ", clip of " + std::to_string(lengths[c]);
                Expect(worst <= 1e-5, clip + ": differs by " + std::to_string(worst) + " from the clip alone");
                Expect(rest, clip + ": the frames after its end are 0");
                if (lengths[c] >= 4200) Expect(real > 0 && Voiced(alone) * 10 > alone.size() * 8, clip + ": the tone is voiced");
            }
        }
    // One value that is not finite costs the frames that hold it, no others.
    const auto mel = Mel(16000, 800, 200);
    auto clip = Tone(16000, 16000, 150.0, {1.0, 0.5});
    const auto clean = Measure(clip, mel);
    clip[8000] = nan;
    const auto broken = Measure(clip, mel);
    for (size_t j = 0; j < broken.size(); ++j) {
        const int away = std::abs(Centre(mel, j) - 8000);
        if (away > PieceLength(16000))
            Expect(std::fabs(broken[j] - clean[j]) <= 1e-3f, "a NaN far away changes frame " + std::to_string(j));
        if (away < 200) Expect(broken[j] == 0.0f, "a frame that holds a NaN has no pitch");
    }
}

// The frames are the mel spectrogram's for every length, in batches of one tone
// that ends at each clip's own length, under a threshold every frame passes: a
// real frame is not 0.
void TestFrameCounts() {
    std::cout << "Frame counts\n";
    struct Setting { int n_fft, hop; bool center; audio::PadMode pad; };
    audio::PitchSpec loose;
    loose.threshold = 0.999f;
    const af::array tones = af::tile(Clip(Tone(8000, 5000, 210.0, {1.0, 0.5, 0.33})), 1, 250);
    for (const Setting s : {Setting{512, 128, true, audio::PadMode::Reflect}, Setting{512, 300, true, audio::PadMode::Reflect},
                            Setting{513, 200, true, audio::PadMode::Reflect}, Setting{512, 128, true, audio::PadMode::Constant},
                            Setting{512, 128, false, audio::PadMode::Reflect}, Setting{512, 300, false, audio::PadMode::Reflect}}) {
        auto mel = Mel(8000, s.n_fft, s.hop, s.center);
        mel.pad_mode = s.pad;
        const std::string name = "n_fft " + std::to_string(s.n_fft) + ", hop " + std::to_string(s.hop) +
                                 (s.center ? ", center on" : ", center off") + (s.pad == audio::PadMode::Constant ? ", zeros" : "");
        const size_t frames = static_cast<size_t>(audio::FrameCount(mel, 5000));
        size_t wrong = 0, real_frames = 0;
        int first_wrong = 0;
        for (int from = 1; from <= 5000; from += 250) {
            const auto hz = Host(audio::MeasurePitch(tones, af::range(af::dim4(250), 0, s32) + from, mel, loose));
            for (int c = 0; c < 250; ++c) {
                // A sound of a few samples, which only zero padding allows, repeats nowhere.
                if (from + c < 50) continue;
                const size_t real = static_cast<size_t>(audio::FrameCount(mel, from + c));
                real_frames += real;
                bool same = true;
                for (size_t j = 0; j < frames; ++j)
                    same = same && (hz[static_cast<size_t>(c) * frames + j] != 0.0f) == (j < real);
                if (!same && wrong++ == 0) first_wrong = from + c;
            }
        }
        std::printf("  %-36s %zu frames\n", name.c_str(), real_frames);
        Expect(wrong == 0, name + ": " + std::to_string(wrong) + " clip lengths have other frames than the mel spectrogram, first " + std::to_string(first_wrong));
    }
    for (const int samples : {257, 1000, 4999}) {
        const auto mel = Mel(8000, 512, 300);
        const auto tone = Clip(Tone(8000, samples, 200.0, {1.0}));
        Expect(audio::MeasurePitch(tone, mel).dims(1) == audio::MelSpectrogram(tone, mel).dims(1),
               "as many values as the mel spectrogram has frames, " + std::to_string(samples) + " samples");
    }
}

template <typename Call>
void Refused(const std::string& name, const std::string& reason, const Call& call) {
    try {
        call();
        Expect(false, name + " is refused");
    } catch (const std::invalid_argument& error) {
        Expect(std::string(error.what()).find(reason) != std::string::npos, name + ": the reason names it (" + error.what() + ")");
    }
}

void TestRefusals() {
    std::cout << "Refusals\n";
    const auto mel = Mel(8000, 512, 128);
    const af::array clip = af::constant(0.1f, 2000, f32);
    const auto with = [&](const std::string& name, const std::string& reason, const auto& change) {
        audio::PitchSpec pitch;
        change(pitch);
        Refused(name, reason, [&] { audio::MeasurePitch(clip, mel, pitch); });
        Expect(!audio::ValidatePitch(pitch, 8000).empty(), name + ": ValidatePitch says why");
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    with("a lowest pitch of 0", "lowest", [](auto& p) { p.f_min = 0.0f; });
    with("a lowest pitch that is not a number", "lowest", [&](auto& p) { p.f_min = nan; });
    with("a range upside down", "above the lowest", [](auto& p) { p.f_max = 65.0f; });
    with("a highest pitch over a quarter of the rate", "quarter", [](auto& p) { p.f_max = 2001.0f; });
    with("a threshold of 0", "threshold", [](auto& p) { p.threshold = 0.0f; });
    with("a threshold of 1", "threshold", [](auto& p) { p.threshold = 1.0f; });
    with("a threshold that is not a number", "threshold", [&](auto& p) { p.threshold = nan; });
    with("settings of another version", "version", [](auto& p) { p.pitch_version += 1; });
    audio::PitchSpec edge;
    edge.f_max = 2000.0f;
    Expect(audio::ValidatePitch(edge, 8000).empty(), "a quarter of the rate is allowed");
    Expect(audio::ValidatePitch({}, 8000).empty() && audio::ValidatePitch({}, 44100).empty(), "the defaults are valid");
    Refused("a clip too short for a frame", "too short", [&] { audio::MeasurePitch(af::constant(0.1f, 200, f32), mel); });
    Refused("a length per clip missing", "one number per clip", [&] {
        audio::MeasurePitch(af::constant(0.1f, 2000, 2, f32), af::constant(5, 1, s32), mel);
    });
    Refused("complex samples", "real", [&] { audio::MeasurePitch(af::complex(clip, clip), mel); });
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_oracle_audio_pitch")) return 1;
    try {
        TestReference();
        TestTones();
        TestGlide();
        TestTinyCorpus();
        TestUnvoiced();
        TestStartStop();
        TestOctaveJump();
        TestBatch();
        TestFrameCounts();
        TestRefusals();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        ++failures;
    }
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
