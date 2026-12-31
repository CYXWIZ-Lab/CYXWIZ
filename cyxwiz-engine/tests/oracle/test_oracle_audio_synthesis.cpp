// A mel spectrogram back into sound (cyxwiz/audio_dsp.h) against torchaudio 2.10:
// fixtures/audio_synthesis_torchaudio.json from
// computation_truth/reference/generate_audio_synthesis_fixtures.py. InverseStft
// against torch.istft (windows, win_length < n_fft, center on and off, even, odd
// and prime n_fft, a length inside and past the frames), InverseMelScale without
// refinement against torchaudio.transforms.InverseMelScale (all-zero and
// dependent bands too) and with it against the same update in numpy float64 and
// the least error scipy.optimize.nnls finds, GriffinLim against
// torchaudio.functional.griffinlim(rand_init=False), and MelToAudio from ln and dB
// features against torchaudio's own steps, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. Then what must hold whatever the
// oracle: InverseStft undoes Stft, UnscaleFeatures undoes ScaleFeatures, the
// refinement's error never grows, a tone comes back at its frequency, a clip
// sounds the same alone and in a batch, silence stays silent, and ten seconds stay
// within a memory bound. Then WAV files written by AudioProcessing::WriteAudioFile,
// their bytes read here without libsndfile. Then every refusal.
//
// Error = the largest |actual - expected| over a case divided by its largest
// |expected|; every case prints it beside its tolerance. The tolerances are
// about five times the largest error measured on CPU, CUDA and OpenCL. Two
// things grow float32's rounding: Griffin-Lim's steps, and in torch.istft the last
// samples of the frames, divided by a window that is nearly 0. There a case's
// tolerance is a multiple of how far torch's own float32 result is from its
// float64 one (the fixture's float32_noise).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "oracle_test.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using json = nlohmann::json;
namespace audio = cyxwiz::audio;
namespace fs = std::filesystem;

namespace {

constexpr double kIstftTolerance = 2e-6;
constexpr double kInverseMelTolerance = 1.5e-5;
constexpr double kRefineTolerance = 2.5e-5;  // the solution after 50 steps, and its error |F'S - M| / |M|
// Multiples of the fixture's float32_noise: torch's own rounding, and for
// Griffin-Lim about twice the largest multiple measured (4.1).
constexpr double kIstftNoise = 1.0;
constexpr double kIstftNoiseFloat32 = 6.0;  // a device without float64 (Intel Iris Xe): 4.4 measured, past a window's tail
constexpr double kGriffinLimNoise = 10.0;

int failures = 0;
int checks = 0;

void Expect(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

std::vector<float> Floats(const json& j) { return j.get<std::vector<float>>(); }

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

double Worst(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) return std::numeric_limits<double>::infinity();
    double scale = 0.0, worst = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i])) return std::numeric_limits<double>::infinity();
        scale = std::max(scale, std::fabs(static_cast<double>(expected[i])));
        worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    return scale > 0.0 ? worst / scale : worst;
}

void Within(const std::string& name, double error, double tolerance) {
    std::printf("  %-52s error %.3e (tolerance %.1e)\n", name.c_str(), error, tolerance);
    Expect(error <= tolerance, name + ": error " + std::to_string(error));
}

double NoiseTolerance(const json& c, double multiple, double least) {
    return std::max(least, multiple * c.at("float32_noise").get<double>());
}

void Compare(const std::string& name, const af::array& actual, const json& expected, double tolerance) {
    Within(name, Worst(Host(actual), Floats(expected)), tolerance);
}

audio::AudioFeatureSpec SpecOf(const json& c) {
    audio::AudioFeatureSpec s;
    s.sample_rate = c.value("sample_rate", 8000);
    s.n_fft = c.at("n_fft");
    s.win_length = c.at("win_length");
    s.hop_length = c.at("hop_length");
    const std::string window = c.at("window");
    s.window = window == "hann"      ? audio::WindowType::Hann
               : window == "hamming" ? audio::WindowType::Hamming
                                     : audio::WindowType::Rectangular;
    s.center = c.at("center");
    s.power = c.value("power", 2.0f);
    s.n_mels = c.value("n_mels", s.n_mels);
    s.f_min = c.value("f_min", 0.0f);
    s.f_max = c.value("f_max", 0.0f);
    s.mel_scale = c.value("mel_scale", std::string("htk")) == "slaney" ? audio::MelScale::Slaney : audio::MelScale::Htk;
    s.mel_norm = c.value("norm", std::string("none")) == "slaney" ? audio::MelNorm::Slaney : audio::MelNorm::None;
    return s;
}

// The fixture's [clips, frames, rows] as (rows, frames, clips).
af::array Features(const json& numbers, dim_t rows, dim_t frames) {
    const std::vector<float> v = Floats(numbers);
    return af::array(rows, frames, static_cast<dim_t>(v.size()) / (rows * frames), v.data());
}

// |F'S - M| / |M| over a whole batch, summed in float64 on the host.
double MelError(const af::array& power, const af::array& mel, const audio::AudioFeatureSpec& spec) {
    const std::vector<float> got = Host(audio::MelScaleSpectrogram(power, spec)), wanted = Host(mel);
    double off = 0.0, all = 0.0;
    for (size_t i = 0; i < wanted.size(); ++i) {
        off += (static_cast<double>(got[i]) - wanted[i]) * (static_cast<double>(got[i]) - wanted[i]);
        all += static_cast<double>(wanted[i]) * wanted[i];
    }
    return std::sqrt(off / all);
}

std::vector<unsigned char> Bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

uint32_t Little(const std::vector<unsigned char>& bytes, size_t at, int count) {
    uint32_t v = 0;
    for (int i = 0; i < count; ++i) v |= static_cast<uint32_t>(bytes.at(at + static_cast<size_t>(i))) << (8 * i);
    return v;
}

// A WAV file's facts and samples from its bytes (RIFF chunks), as float.
struct Wav {
    uint32_t format = 0, channels = 0, rate = 0, bits = 0;
    std::vector<float> samples;
};

Wav ParseWav(const std::vector<unsigned char>& bytes) {
    Wav wav;
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
        return wav;
    for (size_t at = 12; at + 8 <= bytes.size();) {
        const uint32_t size = Little(bytes, at + 4, 4);
        const size_t body = at + 8;
        if (std::memcmp(bytes.data() + at, "fmt ", 4) == 0) {
            wav.format = Little(bytes, body, 2);
            wav.channels = Little(bytes, body + 2, 2);
            wav.rate = Little(bytes, body + 4, 4);
            wav.bits = Little(bytes, body + 14, 2);
        } else if (std::memcmp(bytes.data() + at, "data", 4) == 0) {
            for (size_t i = body; i + wav.bits / 8 <= std::min<size_t>(bytes.size(), body + size); i += wav.bits / 8) {
                const uint32_t raw = Little(bytes, i, static_cast<int>(wav.bits / 8));
                float v = 0.0f;
                if (wav.bits == 32) std::memcpy(&v, &raw, 4);
                else v = static_cast<float>(static_cast<int16_t>(raw)) / 32768.0f;
                wav.samples.push_back(v);
            }
        }
        at = body + size + size % 2;
    }
    return wav;
}

void CheckInverseStft(const json& fixture, const af::array& sounds) {
    std::cout << "torch.istft\n";
    for (const auto& c : fixture.at("istft")) {
        const auto spec = SpecOf(c);
        const dim_t bins = c.at("bins"), frames = c.at("frames");
        const af::array spectra = af::complex(Features(c.at("re"), bins, frames), Features(c.at("im"), bins, frames));
        const af::array sound = audio::InverseStft(spectra, spec, c.at("length").get<int64_t>());
        const std::string name = c.at("name");
        Expect(sound.dims(0) == c.at("samples").get<dim_t>() && sound.dims(1) == spectra.dims(2), name + ": shape");
        Compare("istft " + name, sound, c.at("out"), NoiseTolerance(c, af::isDoubleAvailable(af::getDevice()) ? kIstftNoise : kIstftNoiseFloat32,
                               kIstftTolerance));
    }

    std::cout << "InverseStft undoes Stft\n";
    const std::vector<std::tuple<int, int, int, bool>> settings = {
        {256, 256, 64, true},  {400, 400, 200, true},   {512, 300, 75, true},  {257, 257, 64, true},
        {375, 375, 125, true}, {1024, 1024, 256, true}, {262, 262, 131, false}};
    for (const auto& [n_fft, win, hop, center] : settings) {
        audio::AudioFeatureSpec spec;
        spec.n_fft = n_fft;
        spec.win_length = win;
        spec.hop_length = hop;
        spec.center = center;
        if (!center) spec.window = audio::WindowType::Hamming;
        const af::array spectra = audio::Stft(sounds, spec);
        // Without center only the samples the frames cover come back.
        const dim_t length = center ? sounds.dims(0) : n_fft + hop * (spectra.dims(1) - 1);
        const af::array back = audio::InverseStft(spectra, spec, length);
        const std::string name = std::to_string(n_fft) + " / " + std::to_string(win) + " / " + std::to_string(hop) +
                                 (center ? "" : " no center");
        Within("istft(stft(x)) " + name,
               Worst(Host(back), Host(sounds(af::seq(0, static_cast<double>(length - 1)), af::span))),
               // Without center the first samples are divided by a Hamming window's
               // 0.08. oneMKL's float32 transform of a prime length (257, 2 x 131)
               // is about twice as far off as the others.
               (center ? kIstftTolerance : 1e-5) * (af::getActiveBackend() == AF_BACKEND_ONEAPI ? 3.0 : 1.0));
        const dim_t whole = hop * (spectra.dims(1) - 1) + (center ? n_fft % 2 : n_fft);
        Expect(audio::InverseStft(spectra, spec).dims(0) == whole, name + ": without a length, every sample");
    }
}

void CheckUnscale(const af::array& sounds) {
    std::cout << "UnscaleFeatures undoes ScaleFeatures\n";
    for (const float power : {1.0f, 2.0f}) {
        audio::AudioFeatureSpec spec;
        spec.sample_rate = 8000;
        spec.n_fft = 256;
        spec.hop_length = 64;
        spec.n_mels = 24;
        spec.power = power;
        spec.top_db = 0.0f;
        const af::array mel = audio::MelSpectrogram(sounds, spec);
        spec.floor = 0.1f * af::mean<float>(mel);
        const af::array kept = af::max(mel, static_cast<double>(spec.floor));  // what the floor leaves
        Expect(af::anyTrue<bool>(mel < spec.floor), "the floor cuts some of the test's values");
        Expect(af::allTrue<bool>(audio::UnscaleFeatures(mel, spec) == mel), "linear features come back as they are");
        for (const auto scale : {audio::FeatureScale::Log, audio::FeatureScale::Decibel}) {
            spec.scale = scale;
            // Relative to each value: a decibel error is a factor.
            const af::array back = audio::UnscaleFeatures(audio::ScaleFeatures(mel, spec), spec);
            Within(std::string(scale == audio::FeatureScale::Log ? "exp(ln)" : "dB") + ", power " +
                       std::to_string(static_cast<int>(power)) + " (each value)",
                   af::max<double>(af::abs(back - kept) / kept), 5e-6);
        }
    }
}

void CheckInverseMel(const json& fixture) {
    std::cout << "InverseMelScale\n";
    for (size_t k = 0; k < fixture.at("inverse_mel").size(); ++k) {
        const json& c = fixture.at("inverse_mel").at(k);
        const json& refine = fixture.at("refine").at(k);
        const std::string name = c.at("name");
        const auto spec = SpecOf(c);
        const af::array mel = Features(c.at("mel"), spec.n_mels, c.at("frames"));
        const af::array start = audio::InverseMelScale(mel, spec, 0);
        Expect(start.dims(0) == spec.Bins() && start.dims(1) == mel.dims(1) && start.dims(2) == mel.dims(2),
               name + ": shape");
        Compare("inverse mel " + name, start, c.at("out"), kInverseMelTolerance);

        const af::array refined = audio::InverseMelScale(mel, spec, 50);
        Compare("  50 refinement steps", refined, refine.at("after_50"), kRefineTolerance);
        const std::vector<int> steps = refine.at("steps").get<std::vector<int>>();
        const std::vector<double> errors = refine.at("errors").get<std::vector<double>>();
        double off = 0.0;
        for (size_t i = 0; i < steps.size(); ++i)
            off = std::max(off, std::fabs(MelError(audio::InverseMelScale(mel, spec, steps[i]), mel, spec) -
                                          errors[i]));
        Within("  its error at every step count, against numpy", off, kRefineTolerance);
        // Rounding moves an error by about 1e-7; a step of the update never adds more.
        double last = MelError(start, mel, spec), grew = 0.0;
        for (const int count : {1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100}) {
            const af::array power = audio::InverseMelScale(mel, spec, count);
            Expect(af::allTrue<bool>(power >= 0.0f), name + ": no negative value after " + std::to_string(count));
            const double error = MelError(power, mel, spec);
            grew = std::max(grew, error - last);
            last = error;
        }
        Within("  the most the error grew in a step", grew, 1e-6);
        const double least = refine.at("least_error");
        const double ended = MelError(audio::InverseMelScale(mel, spec, 1000), mel, spec);
        std::printf("  %-52s %.5f, 50 steps %.5f, 1000 steps %.5f, least possible %.5f\n", "  |F'S - M| / |M|: start",
                    errors.front(), errors[5], ended, least);
        Expect(ended < least + 2e-3, name + ": 1000 steps end near the least error scipy finds");

        // The scale of the recording does not matter: a very quiet one is
        // refined as a loud one.
        const float quiet = 1e-9f;
        Within("  the same at 1e-9 of the level",
               Worst(Host(audio::InverseMelScale(mel * quiet, spec, 50) / quiet), Host(refined)),
               kRefineTolerance);
    }
    // A negative mel value counts as 0 in the refinement: no step gives a
    // negative value, and it ends where the same mel with 0 there ends.
    const json& c = fixture.at("inverse_mel").at(0);
    const auto spec = SpecOf(c);
    const af::array mel = Features(c.at("mel"), spec.n_mels, c.at("frames"));
    const af::array lowered = mel - af::mean<float>(mel) * 0.5f;
    const af::array target = af::max(lowered, 0.0);
    Expect(af::anyTrue<bool>(lowered < 0.0f) && af::allTrue<bool>(audio::InverseMelScale(lowered, spec, 1) >= 0.0f),
           "a mel spectrogram with values below 0 gives none after one refinement step");
    const double from_lowered = MelError(audio::InverseMelScale(lowered, spec, 1000), target, spec);
    const double from_target = MelError(audio::InverseMelScale(target, spec, 1000), target, spec);
    Within("values below 0 count as 0: how far apart both end", std::fabs(from_lowered - from_target), 1e-4);
    // Silence: no value is made of 0 / 0.
    Expect(af::allTrue<bool>(audio::InverseMelScale(mel * 0.0f, spec, 50) == 0.0f), "the inverse of a silent mel is 0");
}

void CheckGriffinLim(const json& fixture, const af::array& sounds) {
    std::cout << "torchaudio griffinlim\n";
    for (const auto& c : fixture.at("griffinlim")) {
        const auto spec = SpecOf(c);
        const af::array sound =
            audio::GriffinLim(Features(c.at("magnitudes"), spec.Bins(), c.at("frames")), spec, c.at("steps"),
                              c.at("momentum"), c.at("length").get<int64_t>());
        Expect(sound.dims(0) == c.at("samples").get<dim_t>(), c.at("name").get<std::string>() + ": length");
        Compare("griffinlim " + c.at("name").get<std::string>(), sound, c.at("out"),
                NoiseTolerance(c, kGriffinLimNoise, 1e-5));
    }

    std::cout << "MelToAudio\n";
    for (const auto& c : fixture.at("mel_to_audio")) {
        auto spec = SpecOf(c);
        spec.scale = c.at("scale") == "log" ? audio::FeatureScale::Log : audio::FeatureScale::Decibel;
        const std::string name = c.at("name");
        const af::array features = Features(c.at("features"), spec.n_mels, c.at("frames"));
        const int64_t length = c.at("length");
        Compare("unscaled " + name, audio::UnscaleFeatures(features, spec), c.at("linear"), 5e-6);
        audio::MelToAudioOptions options;
        options.refine_steps = 0;
        options.griffin_lim_steps = c.at("steps");
        options.momentum = c.at("momentum");
        Compare("mel_to_audio " + name, audio::MelToAudio(features, spec, options, length), c.at("out"),
                NoiseTolerance(c, kGriffinLimNoise, 1e-5));
        // The defaults are the three functions' own, and the refinement brings
        // the sound's mel spectrogram closer to the one asked for.
        auto linear = spec;
        linear.scale = audio::FeatureScale::Linear;
        const af::array mel = audio::UnscaleFeatures(features, spec);
        const af::array whole = audio::MelToAudio(features, spec, {}, length);
        const af::array steps = audio::GriffinLim(audio::InverseMelScale(mel, linear), linear, 32, 0.99f, length);
        Expect(af::allTrue<bool>(whole == steps),
               name + ": the defaults are 50 refinement steps, 32 Griffin-Lim steps and momentum 0.99");
        options.griffin_lim_steps = 32;
        const auto distance = [&](const af::array& sound) {
            const std::vector<float> got = Host(audio::MelSpectrogram(sound, linear)), wanted = Host(mel);
            double off = 0.0, all = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                off += std::pow(static_cast<double>(got[i]) - wanted[i], 2);
                all += std::pow(static_cast<double>(wanted[i]), 2);
            }
            return std::sqrt(off / all);
        };
        const double refined = distance(whole), plain = distance(audio::MelToAudio(features, spec, options, length));
        std::printf("  the sound's own mel is %.3f off after the refinement, %.3f without it\n", refined, plain);
        Expect(refined < plain, name + ": the refinement brings the sound's mel closer");
    }

    std::cout << "a sound of its own\n";
    audio::AudioFeatureSpec spec;
    spec.sample_rate = 8000;
    spec.n_fft = 256;
    spec.hop_length = 64;
    spec.n_mels = 40;
    // A tone: the magnitudes alone give back its frequency, within half an FFT
    // bin (the phases drift: torchaudio's own griffinlim gives 436 Hz for 440),
    // and its level; its mel spectrogram, within the distance of two bands.
    constexpr dim_t kSamples = 8000;  // 1 s: 1 Hz a bin
    for (const int hz : {440, 1234, 3100}) {
        const af::array tone =
            0.5f * af::sin(af::range(af::dim4(kSamples), 0, f32) * static_cast<float>(2.0 * af::Pi * hz / 8000.0));
        const auto frequency = [&](const af::array& sound) {
            double peak = 0.0;
            unsigned at = 0;
            af::max<double>(&peak, &at, af::abs(cyxwiz::DeviceRfft(sound)));
            return static_cast<int>(at);
        };
        const af::array sound = audio::GriffinLim(audio::Spectrogram(tone, spec), spec, 32, 0.99f, kSamples);
        const double level = std::sqrt(af::mean<double>(sound * sound)) / std::sqrt(af::mean<double>(tone * tone));
        const int heard = frequency(sound);
        std::printf("  a tone of %d Hz comes back at %d Hz, level x %.4f\n", hz, heard, level);
        Expect(std::abs(heard - hz) <= 8000 / spec.n_fft / 2,
               "a tone of " + std::to_string(hz) + " Hz comes back at " + std::to_string(heard));
        Expect(std::fabs(level - 1.0) < 0.05, "a tone comes back at its level");
        const int from_mel = frequency(audio::MelToAudio(audio::MelSpectrogram(tone, spec), spec, {}, kSamples));
        std::printf("  from its mel spectrogram at %d Hz\n", from_mel);
        // HTK mels, 2595 log10(1 + f / 700): 2146 at 4 kHz, over 41 band distances.
        const double band_hz = 2146.0 / 41.0 * (700.0 + hz) * std::log(10.0) / 2595.0;
        Expect(std::abs(from_mel - hz) <= band_hz, "a tone's mel comes back within " + std::to_string(band_hz) +
                                                       " Hz: " + std::to_string(from_mel));
    }

    // Three clips in a batch, one of them silent: each as if it were alone.
    spec.scale = audio::FeatureScale::Log;
    const af::array batch = af::join(1, sounds, af::constant(0.0f, sounds.dims(0), 1, f32));
    auto linear = spec;
    linear.scale = audio::FeatureScale::Linear;
    const af::array magnitudes = audio::Spectrogram(batch, linear);
    const af::array together = audio::GriffinLim(magnitudes, linear);
    for (int clip = 0; clip < 2; ++clip) {
        const af::array alone = audio::GriffinLim(magnitudes(af::span, af::span, clip), linear);
        Within("griffinlim: clip " + std::to_string(clip) + " alone and in a batch",
               Worst(Host(together(af::span, clip)), Host(alone)), 1e-5);
    }
    Expect(af::allTrue<bool>(together(af::span, 2) == 0.0f), "a silent clip beside loud ones stays silent");
    Expect(af::allTrue<bool>(audio::GriffinLim(magnitudes, linear) == together), "the same input gives the same sound");

    // Told of each step, it gives the same sound; stopped before a step, none.
    std::vector<int> told;
    const auto telling = [&told](int stop_at) {
        told.clear();
        return [&told, stop_at](int step, int steps) {
            told.push_back(steps == 32 ? step : -1);
            return step != stop_at;
        };
    };
    std::vector<int> every(32);
    std::iota(every.begin(), every.end(), 0);
    const af::array heard = audio::GriffinLim(magnitudes, linear, 32, 0.99f, 0, telling(-1));
    Expect(told == every && af::allTrue<bool>(heard == together), "each step is told once, before it, and changes nothing");
    const af::array stopped = audio::GriffinLim(magnitudes, linear, 32, 0.99f, 0, telling(5));
    Expect(stopped.isempty() && told == std::vector<int>({0, 1, 2, 3, 4, 5}), "a step told to stop is not made");
    audio::MelToAudioOptions options;
    options.on_step = telling(0);
    Expect(audio::MelToAudio(af::constant(0.5f, linear.n_mels, 20), linear, options).isempty() && told.size() == 1,
           "MelToAudio hands the callback on");
    const af::array features = audio::MelSpectrogram(sounds, spec);
    const af::array both = audio::MelToAudio(features, spec);
    for (int clip = 0; clip < 2; ++clip)
        Within("mel_to_audio: clip " + std::to_string(clip) + " alone and in a batch",
               Worst(Host(both(af::span, clip)), Host(audio::MelToAudio(features(af::span, af::span, clip), spec))),
               1e-3);
}

void CheckTenSeconds() {
    std::cout << "ten seconds at 22050 Hz (n_fft 1024, hop 256, 80 mels)\n";
    audio::AudioFeatureSpec spec;
    spec.sample_rate = 22050;
    spec.n_fft = 1024;
    spec.hop_length = 256;
    spec.n_mels = 80;
    spec.scale = audio::FeatureScale::Log;
    constexpr dim_t kSamples = 220500;
    const af::array t = af::range(af::dim4(kSamples), 0, f32) / 22050.0f;
    const af::array clip = 0.4f * af::sin(6.2831853f * (200.0f + 150.0f * t) * t);
    const af::array features = audio::MelSpectrogram(clip, spec);
    features.eval();
    af::array sound = audio::MelToAudio(features, spec, {}, kSamples);  // compiles the kernels, makes the tables
    sound.eval();
    af::sync();
    sound = af::array();
    af::deviceGC();
    size_t before = 0, after = 0, buffers = 0, locked = 0, locked_buffers = 0;
    af::deviceMemInfo(&before, &buffers, &locked, &locked_buffers);
    const af::timer start = af::timer::start();
    sound = audio::MelToAudio(features, spec, {}, kSamples);
    sound.eval();
    af::sync();
    const double seconds = af::timer::stop(start);
    // ArrayFire keeps what it allocated until deviceGC: the most it held.
    af::deviceMemInfo(&after, &buffers, &locked, &locked_buffers);
    const double megabytes = static_cast<double>(after - before) / (1024.0 * 1024.0);
    std::printf("  %.0f frames: %.3f s, %.0f MB of device memory at most\n", static_cast<double>(features.dims(1)),
                seconds, megabytes);
    Expect(sound.dims(0) == kSamples, "ten seconds: length");
    Expect(megabytes < 200.0, "ten seconds take " + std::to_string(megabytes) + " MB");
}

void CheckWav(const std::vector<float>& sound) {
    std::cout << "WriteAudioFile\n";
    using cyxwiz::AudioProcessing;
    using cyxwiz::WavFormat;
    const fs::path folder = fs::temp_directory_path() / "cyxwiz_test_oracle_audio_synthesis";
    fs::remove_all(folder);
    fs::create_directories(folder);
    const auto files = [&] { return std::distance(fs::directory_iterator(folder), fs::directory_iterator()); };

    // More than one block of the writer, over the whole range.
    std::vector<float> samples = sound;
    for (int i = 0; i < 70000; ++i) samples.push_back(static_cast<float>(std::sin(i * 0.37) * 0.999));

    const fs::path plain = folder / "float.wav";
    auto written = AudioProcessing::WriteAudioFile(plain, samples, 22050, WavFormat::Float32);
    Expect(written.valid && written.clipped == 0, "float: written: " + written.error_message);
    Wav wav = ParseWav(Bytes(plain));
    Expect(wav.format == 3 && wav.bits == 32 && wav.channels == 1 && wav.rate == 22050,
           "float: a 32-bit float WAV header");
    Expect(wav.samples == samples, "float: the file holds the samples bit for bit");
    const auto read = AudioProcessing::ReadAudio(plain);
    Expect(read.valid && read.samples == samples && read.sample_rate == 22050, "float: ReadAudio gives them back");
    const auto first_bytes = Bytes(plain);
    AudioProcessing::WriteAudioFile(plain, samples, 22050, WavFormat::Float32);
    Expect(Bytes(plain) == first_bytes, "float: the same sound gives the same bytes");

    const fs::path pcm = folder / fs::path(u8"geschrieben \u00fc \u0434.wav");
    written = AudioProcessing::WriteAudioFile(pcm, samples, 8000);
    wav = ParseWav(Bytes(pcm));
    Expect(written.valid && written.clipped == 0 && wav.format == 1 && wav.bits == 16 && wav.channels == 1 &&
               wav.rate == 8000,
           "PCM 16 is the default: a 16-bit integer WAV header, a Unicode name");
    double worst = 0.0;
    for (size_t i = 0; i < samples.size() && i < wav.samples.size(); ++i)
        worst = std::max(worst, std::fabs(static_cast<double>(wav.samples[i]) - samples[i]) * 32768.0);
    std::printf("  PCM 16: at most %.4f of a step off\n", worst);
    Expect(wav.samples.size() == samples.size() && worst <= 0.5, "PCM 16: every sample within half a step");
    Expect(AudioProcessing::ReadAudio(pcm).samples == wav.samples, "PCM 16: ReadAudio gives them back");

    // Beyond full scale: held there, never wrapped, and counted.
    written = AudioProcessing::WriteAudioFile(pcm, {1.0f, -1.0f, 1.5f, -2.0f, 1e30f, 0.5f}, 8000);
    wav = ParseWav(Bytes(pcm));
    const float top = 32767.0f / 32768.0f;
    Expect(written.valid && written.clipped == 3 &&
               wav.samples == std::vector<float>{top, -1.0f, top, -1.0f, top, 0.5f},
           "PCM 16: samples beyond full scale are written at full scale (" + std::to_string(written.clipped) +
               " counted)");
    written = AudioProcessing::WriteAudioFile(plain, {1.5f, -2.0f}, 8000, WavFormat::Float32);
    Expect(written.valid && written.clipped == 0 && ParseWav(Bytes(plain)).samples == std::vector<float>{1.5f, -2.0f},
           "float: samples beyond full scale are kept");

    // What cannot be written leaves the file that was there, and nothing else.
    const auto before = Bytes(plain);
    const auto refused = [&](const std::string& what, const fs::path& path, const std::vector<float>& values,
                             int rate) {
        const auto result = AudioProcessing::WriteAudioFile(path, values, rate, WavFormat::Float32);
        std::printf("  %-36s %s\n", what.c_str(), result.valid ? "NOT refused" : result.error_message.c_str());
        Expect(!result.valid && !result.error_message.empty() && result.clipped == 0, what + " is not refused");
    };
    refused("no samples", plain, {}, 8000);
    refused("a sample that is not a number", plain, {0.0f, NAN}, 8000);
    refused("an infinite sample", plain, {INFINITY}, 8000);
    refused("a rate of 0", plain, {0.0f}, 0);
    refused("a folder that does not exist", folder / "missing" / "a.wav", {0.0f}, 8000);
    fs::create_directories(folder / "taken.wav" / "inside");
    refused("a folder in the file's place", folder / "taken.wav", {0.0f}, 8000);
    Expect(Bytes(plain) == before, "a refused write keeps the file that was there");
    Expect(files() == 3, "no temporary file is left behind (" + std::to_string(files()) + " entries, 3 expected)");
    fs::remove_all(folder);
}

void CheckRefusals(const af::array& sounds) {
    std::cout << "refusals\n";
    const auto refused = [](const std::string& what, const std::string& says, const std::function<af::array()>& call) {
        std::string message = "NOT refused";
        bool ok = false;
        try {
            call().eval();
        } catch (const std::invalid_argument& e) {
            message = e.what();
            ok = message.find(says) != std::string::npos;
        } catch (const af::exception&) {
            message = "a device error";
        }
        std::printf("  %-44s %s\n", what.c_str(), message.c_str());
        Expect(ok, what + " is not refused by name: " + message);
    };
    audio::AudioFeatureSpec base;
    base.sample_rate = 8000;
    base.n_fft = 256;
    base.hop_length = 64;
    base.n_mels = 24;
    const auto with = [&](const std::function<void(audio::AudioFeatureSpec&)>& change) {
        audio::AudioFeatureSpec s = base;
        change(s);
        return s;
    };
    const af::array spectra = audio::Stft(sounds, base);
    const af::array power = audio::Spectrogram(sounds, base), mel = audio::MelSpectrogram(sounds, base);
    const auto bad = [](const af::array& a, float value) {
        af::array out = a.copy();
        out(3, 2, 1) = value;
        return out;
    };
    using S = audio::AudioFeatureSpec;

    refused("istft: another n_fft", "257 rows", [&] {
        return audio::InverseStft(spectra, with([](S& s) { s.n_fft = 512; }));
    });
    refused("istft: real values", "complex", [&] { return audio::InverseStft(power, base); });
    refused("istft: nothing", "empty", [&] { return audio::InverseStft(af::array(), base); });
    refused("istft: a length below 0", "length", [&] { return audio::InverseStft(spectra, base, -1); });
    refused("istft: hop above win_length", "hop_length", [&] {
        return audio::InverseStft(spectra, with([](S& s) { s.win_length = 60; }));
    });
    refused("istft: Hann without center", "add up to 0", [&] {
        return audio::InverseStft(spectra, with([](S& s) { s.center = false; }));
    });
    refused("istft: Hann a whole window apart", "add up to 0", [&] {
        return audio::InverseStft(spectra, with([](S& s) { s.hop_length = 256; }));
    });
    refused("istft: one frame, no length", "one frame", [&] {
        return audio::InverseStft(spectra(af::span, 0, af::span), base);
    });
    refused("istft: another DSP version", "version", [&] {
        return audio::InverseStft(spectra, with([](S& s) { s.dsp_version = 0; }));
    });
    refused("unscale: decibels at power 3", "decibels", [&] {
        return audio::UnscaleFeatures(mel, with([](S& s) { s.power = 3.0f; s.scale = audio::FeatureScale::Decibel; }));
    });
    refused("unscale: integers", "real", [&] { return audio::UnscaleFeatures(mel.as(s32), base); });
    refused("inverse mel: another n_mels", "40 rows", [&] {
        return audio::InverseMelScale(mel, with([](S& s) { s.n_mels = 40; }));
    });
    refused("inverse mel: complex values", "real", [&] {
        return audio::InverseMelScale(spectra(af::seq(0, 23), af::span, af::span), base);
    });
    refused("inverse mel: steps below 0", "refine_steps", [&] { return audio::InverseMelScale(mel, base, -1); });
    refused("inverse mel: more than 2048 mels", "2048", [&] {
        return audio::InverseMelScale(af::constant(1.0f, 2049, 3), with([](S& s) { s.n_mels = 2049; }));
    });
    refused("inverse mel: NaN", "finite", [&] { return audio::InverseMelScale(bad(mel, NAN), base); });
    refused("inverse mel: infinity", "finite", [&] { return audio::InverseMelScale(bad(mel, INFINITY), base); });
    refused("griffinlim: another n_fft", "rows", [&] { return audio::GriffinLim(mel, base); });
    refused("griffinlim: complex values", "real", [&] { return audio::GriffinLim(spectra, base); });
    refused("griffinlim: a negative value", "negative", [&] { return audio::GriffinLim(bad(power, -1e-3f), base); });
    refused("griffinlim: NaN", "finite", [&] { return audio::GriffinLim(bad(power, NAN), base); });
    refused("griffinlim: infinity", "finite", [&] { return audio::GriffinLim(bad(power, INFINITY), base); });
    refused("griffinlim: steps below 0", "steps", [&] { return audio::GriffinLim(power, base, -1); });
    refused("griffinlim: momentum 1", "momentum", [&] { return audio::GriffinLim(power, base, 32, 1.0f); });
    refused("griffinlim: momentum below 0", "momentum", [&] { return audio::GriffinLim(power, base, 32, -0.1f); });
    refused("griffinlim: momentum NaN", "momentum", [&] { return audio::GriffinLim(power, base, 32, NAN); });
    refused("griffinlim: a length of other frames", "frames", [&] {
        return audio::GriffinLim(power, base, 32, 0.99f, 1300);
    });
    refused("mel to audio: a floor of infinite dB", "finite", [&] {
        return audio::MelToAudio(af::constant(1000.0f, 24, 19), with([](S& s) { s.scale = audio::FeatureScale::Log; }));
    });
}

int Run() {
    std::ifstream in(CYXWIZ_AUDIO_SYNTHESIS_FIXTURE);
    if (!in.good()) {
        std::cerr << "FAIL: cannot open " << CYXWIZ_AUDIO_SYNTHESIS_FIXTURE << '\n';
        return 1;
    }
    const json fixture = json::parse(in);
    std::cout << "torchaudio " << fixture.at("versions").at("torchaudio").get<std::string>() << ", torch "
              << fixture.at("versions").at("torch").get<std::string>() << '\n';
    const std::vector<float> samples = Floats(fixture.at("sounds"));
    const af::array sounds(fixture.at("samples").get<dim_t>(), fixture.at("clips").get<dim_t>(), samples.data());

    CheckInverseStft(fixture, sounds);
    CheckUnscale(sounds);
    CheckInverseMel(fixture);
    CheckGriffinLim(fixture, sounds);
    CheckTenSeconds();
    CheckWav(samples);
    CheckRefusals(sounds);
    std::cout << "a mel spectrogram back into sound matches torchaudio: " << checks << " checks, " << failures
              << " failed\n";
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_oracle_audio_synthesis")) return 1;
    try {
        return Run();
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
