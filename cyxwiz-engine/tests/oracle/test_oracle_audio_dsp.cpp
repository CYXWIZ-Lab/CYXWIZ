// The audio DSP core (cyxwiz/audio_dsp.h) against torchaudio 2.10:
// fixtures/audio_dsp_torchaudio.json from
// computation_truth/reference/generate_audio_dsp_fixtures.py. torch.stft
// (windows, padding modes, center, win_length < n_fft, an even, a prime and an
// odd n_fft), melscale_fbanks (htk / slaney x none / slaney, all-zero filters
// counted), create_dct, MelSpectrogram, AmplitudeToDB (top_db per clip), ln
// with a floor and MFCC, on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
// Then the old SDK wrapper (AudioProcessing): its mel filterbank and DCT are
// the core's, so its mel path has torchaudio's empty filters, not more. Then
// the settings the core refuses.
//
// Error = the largest |actual - expected| over a case divided by the largest
// |expected| of that case; every case prints its worst. Tolerances (TOFIX251
// D18): STFT 1e-5, filterbank / mel / dB / log 1e-4, MFCC 1e-3.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "oracle_test.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace audio = cyxwiz::audio;

namespace {

int failures = 0;
int checks = 0;

void Expect(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

std::vector<float> Floats(const json& j) {
    std::vector<float> out;
    out.reserve(j.size());
    for (const auto& v : j) out.push_back(v.get<float>());
    return out;
}

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

// The largest |a - e| over the largest |e|; prints it beside the tolerance.
double Compare(const std::string& name, const std::vector<std::complex<double>>& actual,
               const std::vector<std::complex<double>>& expected, double tolerance) {
    if (actual.size() != expected.size()) {
        Expect(false, name + ": " + std::to_string(actual.size()) + " values, torchaudio has " +
                          std::to_string(expected.size()));
        return 1.0;
    }
    double scale = 0.0, worst = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        scale = std::max(scale, std::abs(expected[i]));
        worst = std::max(worst, std::abs(actual[i] - expected[i]));
    }
    const double error = scale > 0.0 ? worst / scale : worst;
    std::printf("  %-48s error %.3e (tolerance %.0e)\n", name.c_str(), error, tolerance);
    Expect(std::isfinite(error) && error <= tolerance, name + ": error " + std::to_string(error));
    return error;
}

double Compare(const std::string& name, const af::array& actual, const json& expected, double tolerance) {
    const std::vector<float> a = Host(actual);
    const std::vector<float> e = Floats(expected);
    std::vector<std::complex<double>> ac(a.begin(), a.end()), ec(e.begin(), e.end());
    return Compare(name, ac, ec, tolerance);
}

audio::WindowType WindowOf(const std::string& name) {
    if (name == "hamming") return audio::WindowType::Hamming;
    if (name == "rectangular") return audio::WindowType::Rectangular;
    return audio::WindowType::Hann;
}

audio::PadMode PadOf(const std::string& name) {
    if (name == "constant") return audio::PadMode::Constant;
    if (name == "replicate") return audio::PadMode::Replicate;
    return audio::PadMode::Reflect;
}

audio::AudioFeatureSpec SpecOf(const json& c, int rate) {
    audio::AudioFeatureSpec s;
    s.sample_rate = c.value("sample_rate", rate);
    s.n_fft = c.value("n_fft", s.n_fft);
    s.win_length = c.value("win_length", 0);
    s.hop_length = c.value("hop_length", 0);
    s.window = WindowOf(c.value("window", std::string("hann")));
    s.center = c.value("center", true);
    s.pad_mode = PadOf(c.value("pad_mode", std::string("reflect")));
    s.power = c.value("power", 2.0f);
    s.n_mels = c.value("n_mels", s.n_mels);
    s.f_min = c.value("f_min", 0.0f);
    s.f_max = c.value("f_max", 0.0f);
    s.mel_scale = c.value("mel_scale", std::string("htk")) == "slaney" ? audio::MelScale::Slaney : audio::MelScale::Htk;
    s.mel_norm = c.value("norm", std::string("none")) == "slaney" ? audio::MelNorm::Slaney : audio::MelNorm::None;
    s.n_mfcc = c.value("n_mfcc", s.n_mfcc);
    s.floor = c.value("floor", s.floor);
    s.top_db = c.value("top_db", s.top_db);
    return s;
}

const json& Named(const json& list, const std::string& name) {
    for (const auto& c : list)
        if (c.at("name") == name) return c;
    throw std::runtime_error("the fixture has no case " + name);
}

bool Refused(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// Rows of a [rows, cols] row-major host feature map whose values all equal v.
int RowsAllEqual(const cyxwiz::AudioFeatures& f, float v) {
    int count = 0;
    for (int r = 0; r < f.rows; ++r) {
        bool all = true;
        for (int c = 0; c < f.cols && all; ++c) all = f.data[static_cast<size_t>(r) * f.cols + c] == v;
        count += all ? 1 : 0;
    }
    return count;
}

// A host [rows, cols] row-major map as a device (rows, cols) array.
af::array Device(const cyxwiz::AudioFeatures& f) {
    return af::transpose(af::array(f.cols, f.rows, f.data.data()));
}

}  // namespace

int Run() {
    std::ifstream in(CYXWIZ_AUDIO_DSP_FIXTURE);
    if (!in.good()) {
        std::cerr << "FAIL: cannot open " << CYXWIZ_AUDIO_DSP_FIXTURE << '\n';
        return 1;
    }
    const json fixture = json::parse(in);
    const int rate = fixture.at("sample_rate").get<int>();
    const json& cases = fixture.at("cases");
    std::cout << "torchaudio " << fixture.at("versions").at("torchaudio").get<std::string>() << ", torch "
              << fixture.at("versions").at("torch").get<std::string>() << '\n';

    // The batch: one clip per column.
    std::vector<float> samples;
    dim_t clip_length = 0;
    for (const auto& name : fixture.at("batch")) {
        const std::vector<float> clip = Floats(fixture.at("clips").at(name.get<std::string>()));
        clip_length = static_cast<dim_t>(clip.size());
        samples.insert(samples.end(), clip.begin(), clip.end());
    }
    const dim_t clip_count = static_cast<dim_t>(fixture.at("batch").size());
    const af::array batch(clip_length, clip_count, samples.data());

    std::cout << "torch.stft\n";
    for (const auto& c : cases.at("stft")) {
        const auto spec = SpecOf(c, rate);
        const af::array stft = audio::Stft(batch, spec);
        Expect(stft.dims(0) == c.at("bins").get<dim_t>() && stft.dims(1) == c.at("frames").get<dim_t>() &&
                   stft.dims(2) == clip_count,
               c.at("name").get<std::string>() + ": shape");
        const std::vector<float> re = Host(af::real(stft)), im = Host(af::imag(stft));
        const std::vector<float> ere = Floats(c.at("re")), eim = Floats(c.at("im"));
        std::vector<std::complex<double>> actual, expected;
        for (size_t i = 0; i < re.size(); ++i) actual.emplace_back(re[i], im[i]);
        for (size_t i = 0; i < ere.size(); ++i) expected.emplace_back(ere[i], eim[i]);
        Compare(c.at("name").get<std::string>(), actual, expected, 1e-5);
        if (c.at("name") == "hann_reflect_400" && actual.size() == expected.size()) {
            // The edge frames: the first and the last of every clip, where the
            // padding is (reflect: torch; the old wrapper padded zeros).
            const size_t bins = static_cast<size_t>(stft.dims(0)), frames = static_cast<size_t>(stft.dims(1));
            std::vector<std::complex<double>> a, e;
            for (size_t clip = 0; clip < static_cast<size_t>(clip_count); ++clip)
                for (const size_t frame : {size_t{0}, frames - 1})
                    for (size_t b = 0; b < bins; ++b) {
                        const size_t i = (clip * frames + frame) * bins + b;
                        a.push_back(actual[i]);
                        e.push_back(expected[i]);
                    }
            Compare("hann_reflect_400 edge frames", a, e, 1e-5);
        }
    }

    std::cout << "melscale_fbanks\n";
    for (const auto& c : cases.at("melscale_fbanks")) {
        const auto spec = SpecOf(c, rate);
        const af::array fb = audio::MelFilterbank(spec);
        Compare(c.at("name").get<std::string>(), fb, c.at("fb"), 1e-4);
        const int empty = static_cast<int>(af::count<float>(af::max(fb, 0) == 0.0f));
        Expect(empty == c.at("empty_filters").get<int>(), c.at("name").get<std::string>() + ": " +
                                                              std::to_string(empty) + " all-zero filters, torchaudio " +
                                                              std::to_string(c.at("empty_filters").get<int>()));
        // Made once per spec and device: the second call is the same table.
        Expect(af::allTrue<bool>(audio::MelFilterbank(spec) == fb), c.at("name").get<std::string>() + ": cached table");
    }

    std::cout << "create_dct\n";
    for (const auto& c : cases.at("dct"))
        Compare(c.at("name").get<std::string>(), audio::DctMatrix(c.at("n_mfcc"), c.at("n_mels")), c.at("dct"), 1e-5);

    std::cout << "MelSpectrogram\n";
    for (const auto& c : cases.at("mel_spectrogram"))
        Compare(c.at("name").get<std::string>(), audio::MelSpectrogram(batch, SpecOf(c, rate)), c.at("out"), 1e-4);

    std::cout << "AmplitudeToDB\n";
    for (const auto& c : cases.at("amplitude_to_db")) {
        auto spec = SpecOf(Named(cases.at("mel_spectrogram"), c.at("mel")), rate);
        spec.scale = audio::FeatureScale::Decibel;
        spec.top_db = c.at("top_db");
        const af::array db = audio::MelSpectrogram(batch, spec);
        if (c.at("name") == "joint_3d") {
            // torchaudio's 3-D batch rule (one largest value over every clip)
            // is not the Engine's: a clip's features do not depend on the
            // other clips of its batch.
            const std::vector<float> a = Host(db), e = Floats(c.at("out"));
            double largest = 0.0;
            for (size_t i = 0; i < a.size() && i < e.size(); ++i) largest = std::max(largest, std::fabs(double(a[i]) - e[i]));
            std::printf("  %-48s differs by up to %.2f dB (per clip vs one top_db for the batch)\n", "joint_3d", largest);
            Expect(largest > 1.0, "joint_3d: the fixture should show the batch rule differing from per clip");
            continue;
        }
        Compare(c.at("name").get<std::string>(), db, c.at("out"), 1e-4);
    }

    std::cout << "ln(max(mel, floor))\n";
    for (const auto& c : cases.at("log")) {
        auto spec = SpecOf(Named(cases.at("mel_spectrogram"), c.at("mel")), rate);
        spec.scale = audio::FeatureScale::Log;
        spec.floor = c.at("floor");
        Compare(c.at("name").get<std::string>(), audio::MelSpectrogram(batch, spec), c.at("out"), 1e-4);
    }

    std::cout << "MFCC\n";
    for (const auto& c : cases.at("mfcc")) {
        auto spec = SpecOf(c, rate);
        spec.scale = c.at("scale") == "log" ? audio::FeatureScale::Log : audio::FeatureScale::Decibel;
        Compare(c.at("name").get<std::string>(), audio::Mfcc(batch, spec), c.at("out"), 1e-3);
    }

    // The SDK wrapper's mel path: the core's filterbank on its spectrogram,
    // ln with its 1e-10 floor. Its empty filters are torchaudio's.
    std::cout << "AudioProcessing (SDK wrapper)\n";
    {
        cyxwiz::AudioData clip;
        clip.samples = Floats(fixture.at("clips").at("noise_tone"));
        clip.num_samples = clip.samples.size();
        clip.sample_rate = rate;
        clip.valid = true;
        const float floor_value = std::log(1e-10f);
        for (const char* name : {"htk_none_512_128_16k", "htk_none_400_80_16k"}) {
            const json& c = Named(cases.at("melscale_fbanks"), name);
            cyxwiz::MFCCConfig config;
            config.n_fft = c.at("n_fft");
            config.hop_length = config.n_fft / 4;
            config.n_mels = c.at("n_mels");
            config.n_mfcc = 13;
            const auto spectrogram = cyxwiz::AudioProcessing::ComputeSpectrogram(clip, config);
            const auto mel = cyxwiz::AudioProcessing::ComputeMelSpectrogram(clip, config);
            Expect(spectrogram.valid && mel.valid, std::string(name) + ": " + spectrogram.error_message + mel.error_message);
            if (!mel.valid) continue;
            const int empty = RowsAllEqual(mel, floor_value);
            std::printf("  %-48s %d empty mel rows (torchaudio's filterbank has %d)\n", name, empty,
                        c.at("empty_filters").get<int>());
            Expect(empty == c.at("empty_filters").get<int>(),
                   std::string(name) + ": the wrapper's mel path has " + std::to_string(empty) +
                       " empty filters, torchaudio's filterbank " + std::to_string(c.at("empty_filters").get<int>()));

            audio::AudioFeatureSpec spec = SpecOf(c, rate);
            spec.scale = audio::FeatureScale::Log;
            const af::array expected_mel = audio::ScaleFeatures(audio::MelScaleSpectrogram(Device(spectrogram), spec), spec);
            Compare(std::string(name) + " wrapper mel = core on its spectrogram",
                    Device(mel), json(Host(expected_mel)), 1e-5);
            const auto mfcc = cyxwiz::AudioProcessing::ComputeMFCC(clip, config);
            Expect(mfcc.valid, std::string(name) + ": MFCC " + mfcc.error_message);
            if (mfcc.valid)
                Compare(std::string(name) + " wrapper MFCC = core DCT of its mel", Device(mfcc),
                        json(Host(audio::MfccFromMel(Device(mel), config.n_mfcc))), 1e-5);
        }
    }

    std::cout << "refusals\n";
    {
        const auto refused = [&](const std::string& what, const std::function<void()>& call) {
            const bool ok = Refused(call);
            std::printf("  %-48s %s\n", what.c_str(), ok ? "refused" : "NOT refused");
            Expect(ok, what + " is not refused");
        };
        audio::AudioFeatureSpec base;
        auto with = [&](const std::function<void(audio::AudioFeatureSpec&)>& change) {
            audio::AudioFeatureSpec s = base;
            change(s);
            return s;
        };
        refused("win_length larger than n_fft", [&] { audio::Stft(batch, with([](auto& s) { s.win_length = 401; })); });
        refused("n_fft 1", [&] { audio::Stft(batch, with([](auto& s) { s.n_fft = 1; })); });
        refused("hop 0 (win_length 1)", [&] { audio::Stft(batch, with([](auto& s) { s.win_length = 1; })); });
        refused("a clip not longer than n_fft / 2 (reflect)", [&] {
            audio::Stft(batch(af::seq(0, 199), af::span), base);
        });
        refused("a clip shorter than n_fft (no center)", [&] {
            audio::Stft(batch(af::seq(0, 398), af::span), with([](auto& s) { s.center = false; }));
        });
        refused("n_mfcc above n_mels", [&] {
            audio::Mfcc(batch, with([](auto& s) { s.n_mels = 20; s.n_mfcc = 21; s.scale = audio::FeatureScale::Decibel; }));
        });
        refused("MFCC of linear mel energies", [&] { audio::Mfcc(batch, base); });
        refused("decibels at power 3", [&] {
            audio::Spectrogram(batch, with([](auto& s) { s.power = 3.0f; s.scale = audio::FeatureScale::Decibel; }));
        });
        refused("f_min at f_max", [&] { audio::MelFilterbank(with([](auto& s) { s.f_min = 8000.0f; })); });
        refused("another DSP version", [&] { audio::MelFilterbank(with([](auto& s) { s.dsp_version = 0; })); });
        refused("integer samples", [&] { audio::Stft(batch.as(s32), base); });
        Expect(audio::FrameCount(base, 1600) == 9 && audio::FrameCount(base, 200) == 0,
               "FrameCount: 1 + 1600 / 200 with center, 0 for a clip reflect padding cannot take");
    }

    std::cout << "audio DSP matches torchaudio: " << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_oracle_audio_dsp")) return 1;
    try {
        return Run();
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
