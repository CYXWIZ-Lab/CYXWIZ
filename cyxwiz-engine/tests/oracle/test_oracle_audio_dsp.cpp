// The audio DSP core (cyxwiz/audio_dsp.h) against torchaudio 2.10:
// fixtures/audio_dsp_torchaudio.json from
// computation_truth/reference/generate_audio_dsp_fixtures.py. torch.stft
// (windows, padding modes, center, win_length < n_fft, an even, a prime and an
// odd n_fft), melscale_fbanks (htk / slaney x none / slaney, all-zero filters
// counted), create_dct, MelSpectrogram, AmplitudeToDB (top_db per clip), ln
// with a floor and MFCC, on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
// Then the SDK wrapper (AudioProcessing), which gives the core's results on the
// host, and its refusals. Then
// band-limited resampling against torchaudio.functional.resample
// (fixtures/audio_resample_torchaudio.json, same generator): 44.1 -> 16,
// 8 -> 16, 22.05 -> 16 and 48 -> 22.05 kHz on a tone, a sweep and noise, and a
// 10 kHz tone taken from 44.1 to 16 kHz removed (> 40 dB) by the core and by
// AudioProcessing::Resample, and 150 s of noise resampled in blocks. Then the
// training augmentations (fixtures/audio_augment_torchaudio.json, same
// generator): the counter hash and uniforms against numpy, CounterNormal
// against numpy's Box-Muller, Gain against torchaudio.functional.gain,
// AddNoise against torchaudio.functional.add_noise with lengths (and the SNR
// it gives, measured), and MaskAlongAxis with MaskSpanOf against
// torchaudio.functional.mask_along_axis_iid given its random numbers. Then
// delta features (fixtures/audio_deltas_torchaudio.json, same generator):
// ComputeDeltas and its delta-delta against torchaudio.functional.compute_deltas
// (windows 3, 4, 5, 9, one frame, fewer frames than the window), and a batch of
// clips of different lengths, each clip's deltas equal to torchaudio's on the
// clip alone, the values after its frames never read. Then the settings the
// core refuses.
//
// Error = the largest |actual - expected| over a case divided by the largest
// |expected| of that case; every case prints its worst. Tolerances (TOFIX251
// D18): STFT 1e-5, filterbank / mel / dB / log / resample 1e-4, MFCC 1e-3;
// augmentation (251.9): counter hash and uniforms exact, CounterNormal 1e-5,
// gain 1e-6, add_noise 1e-5, masks exact; deltas (251.10c) 1e-5.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "oracle_test.h"

#include <limits>

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>
#include <cyxwiz/signal_processing.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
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

    // A column's transform is its own: silence beside loud signals is exactly
    // zero, as in torch (the real transforms of clFFT, and of cuFFT at odd
    // lengths, left 1e-7 to 1e-6 of the neighbour).
    for (const int length : {64, 257, 375, 400}) {
        const af::array loud = af::randu(length, 9) - 0.5f;
        const af::array silent = af::constant(0.0f, length, 9, f32);
        const af::array mixed = af::moddims(af::join(0, loud, silent), length, 18);  // loud, silent, loud, ...
        const af::array bins = af::abs(cyxwiz::DeviceRfft(mixed));
        const float leaked = af::max<float>(bins(af::span, af::seq(1, 17, 2)));
        std::printf("  silent columns of length %-4d beside loud ones %16s largest magnitude %.1e\n", length, "", leaked);
        Expect(leaked == 0.0f, "length " + std::to_string(length) + ": a silent column holds " + std::to_string(leaked));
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
        Expect(audio::EmptyMelBands(spec) == empty, c.at("name").get<std::string>() + ": counted on the host: " +
                                                        std::to_string(audio::EmptyMelBands(spec)));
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

    // The SDK wrapper: one clip in, the core's features back on the host.
    std::cout << "AudioProcessing (SDK wrapper)\n";
    {
        const auto clip_of = [&](const std::string& name) {
            cyxwiz::AudioData clip;
            clip.samples = Floats(fixture.at("clips").at(name));
            clip.num_samples = clip.samples.size();
            clip.sample_rate = rate;
            clip.valid = true;
            return clip;
        };
        for (const std::string name : {"hann_reflect_400", "hann_reflect_win_lt_nfft", "rectangular_no_center"}) {
            const json& c = Named(cases.at("stft"), name);
            cyxwiz::SpectrogramConfig config;
            config.n_fft = c.at("n_fft");
            config.win_length = c.at("win_length");
            config.hop_length = c.at("hop_length");
            config.center = c.at("center");
            config.window_type = static_cast<int>(WindowOf(c.at("window")));
            const std::vector<float> re = Floats(c.at("re")), im = Floats(c.at("im"));
            const size_t per_clip = re.size() / fixture.at("batch").size();
            for (size_t k = 0; k < fixture.at("batch").size(); ++k) {
                const auto made = cyxwiz::AudioProcessing::ComputeSpectrogram(
                    clip_of(fixture.at("batch")[k].get<std::string>()), config);
                Expect(made.valid, name + ": the wrapper's spectrogram: " + made.error_message);
                if (!made.valid) continue;
                std::vector<float> magnitude(per_clip);
                for (size_t i = 0; i < per_clip; ++i) magnitude[i] = std::hypot(re[k * per_clip + i], im[k * per_clip + i]);
                Compare(name + " wrapper spectrogram, clip " + std::to_string(k), Device(made), json(magnitude), 1e-5);
            }
        }

        const cyxwiz::AudioData clip = clip_of("noise_tone");
        const af::array samples_on_device(static_cast<dim_t>(clip.samples.size()), clip.samples.data());
        const float floor_value = std::log(1e-10f);
        for (const std::string name : {"htk_none_512_128_16k", "htk_none_400_80_16k"}) {
            const json& c = Named(cases.at("melscale_fbanks"), name);
            cyxwiz::MFCCConfig config;
            config.n_fft = c.at("n_fft");
            config.hop_length = config.n_fft / 4;
            config.n_mels = c.at("n_mels");
            config.n_mfcc = 13;
            const auto mel = cyxwiz::AudioProcessing::ComputeMelSpectrogram(clip, config);
            const auto mfcc = cyxwiz::AudioProcessing::ComputeMFCC(clip, config);
            Expect(mel.valid && mfcc.valid, name + ": " + mel.error_message + mfcc.error_message);
            if (!mel.valid || !mfcc.valid) continue;
            const int empty = RowsAllEqual(mel, floor_value);
            std::printf("  %-48s %d empty mel rows (torchaudio's filterbank has %d)\n", name.c_str(), empty,
                        c.at("empty_filters").get<int>());
            Expect(empty == c.at("empty_filters").get<int>(),
                   name + ": the wrapper's mel path has " + std::to_string(empty) +
                       " empty filters, torchaudio's filterbank " + std::to_string(c.at("empty_filters").get<int>()));

            audio::AudioFeatureSpec spec = SpecOf(c, rate);
            spec.hop_length = config.hop_length;
            spec.power = 1.0f;
            spec.scale = audio::FeatureScale::Log;
            spec.n_mfcc = config.n_mfcc;
            Compare(name + " wrapper mel = the core's", Device(mel), json(Host(audio::MelSpectrogram(samples_on_device, spec))), 1e-6);
            Compare(name + " wrapper MFCC = the core's", Device(mfcc), json(Host(audio::Mfcc(samples_on_device, spec))), 1e-6);
        }

        // Refusals come back as an invalid result with the reason.
        cyxwiz::SpectrogramConfig config;
        config.n_fft = 256;
        config.win_length = 512;  // torch.stft refuses it the same way
        const auto long_window = cyxwiz::AudioProcessing::ComputeSpectrogram(clip, config);
        Expect(!long_window.valid && long_window.error_message.find("win_length") != std::string::npos,
               "the wrapper refuses a window longer than n_fft: " + long_window.error_message);
        config.win_length = 0;
        config.window_type = 3;
        const auto no_window = cyxwiz::AudioProcessing::ComputeSpectrogram(clip, config);
        Expect(!no_window.valid && no_window.error_message.find("window type 3") != std::string::npos,
               "the wrapper refuses an unknown window: " + no_window.error_message);
        config.window_type = 0;
        config.n_fft = static_cast<int>(clip.samples.size()) * 2;
        const auto too_short = cyxwiz::AudioProcessing::ComputeSpectrogram(clip, config);
        Expect(!too_short.valid && too_short.error_message.find("too short") != std::string::npos,
               "the wrapper refuses a clip not longer than n_fft / 2: " + too_short.error_message);
    }

    std::cout << "torchaudio.functional.resample\n";
    {
        std::ifstream resample_in(CYXWIZ_AUDIO_RESAMPLE_FIXTURE);
        if (!resample_in.good()) throw std::runtime_error(std::string("cannot open ") + CYXWIZ_AUDIO_RESAMPLE_FIXTURE);
        const json resample = json::parse(resample_in);
        for (const auto& c : resample.at("cases")) {
            const std::string name = c.at("name").get<std::string>();
            const std::vector<float> input = Floats(c.at("input"));
            const dim_t length = c.at("samples").get<dim_t>();
            const af::array signals(length, static_cast<dim_t>(input.size()) / length, input.data());
            const int orig = c.at("orig_rate"), next = c.at("new_rate");
            const af::array out = audio::Resample(signals, orig, next);
            Expect(out.dims(0) == c.at("out_samples").get<dim_t>() &&
                       audio::ResampledLength(length, orig, next) == out.dims(0),
                   name + ": " + std::to_string(out.dims(0)) + " samples, torchaudio " +
                       std::to_string(c.at("out_samples").get<dim_t>()));
            Compare(name, out, c.at("out"), 1e-4);
        }

        // A long clip is resampled in blocks (its frames all at once would take
        // 15 times its memory): torchaudio's values across the split and at
        // the ends, and the device memory of two blocks, not of the whole clip.
        {
            const json& c = resample.at("long");
            std::vector<float> input(c.at("samples").get<size_t>());
            uint32_t state = c.at("seed").get<uint32_t>();
            for (float& v : input) {
                state = (state * 1103515245u + 12345u) & 0x7FFFFFFFu;
                v = static_cast<float>(static_cast<int>(state >> 15) - 32768) / 32768.0f;
            }
            const int orig = c.at("orig_rate"), next = c.at("new_rate");
            const af::array clip(static_cast<dim_t>(input.size()), input.data());
            const std::vector<float> out = Host(audio::Resample(clip, orig, next));
            Expect(out.size() == c.at("out_samples").get<size_t>(), "long clip: " + std::to_string(out.size()) + " samples");
            std::vector<std::complex<double>> picked, expected;
            for (const auto& i : c.at("indices")) picked.emplace_back(out.at(i.get<size_t>()));
            for (const auto& v : c.at("out")) expected.emplace_back(v.get<double>());
            Compare("long 8000_to_16000 (in blocks)", picked, expected, 1e-4);
            // One block of it alone gives the same values as inside the long clip.
            constexpr dim_t kPart = 200000;
            const int64_t needed = audio::ResampleInputLength(kPart, orig, next);
            Expect(needed < kPart, "ResampleInputLength: " + std::to_string(needed) + " inputs decide " +
                                       std::to_string(kPart) + " outputs");
            const std::vector<float> part =
                Host(audio::Resample(clip(af::seq(0, static_cast<double>(needed - 1))), orig, next)(af::seq(0, kPart - 1)));
            const std::vector<std::complex<double>> part_c(part.begin(), part.end()), whole_c(out.begin(), out.begin() + kPart);
            Compare("the inputs ResampleInputLength names", part_c, whole_c, 1e-6);

            const auto allocated = [] {
                size_t bytes = 0, buffers = 0, locked = 0, locked_buffers = 0;
                af::deviceMemInfo(&bytes, &buffers, &locked, &locked_buffers);
                return bytes;
            };
            constexpr dim_t kTenMinutes = 600 * 8000;
            af::deviceGC();
            const size_t before = allocated();
            {
                af::array minutes = af::constant(0.25f, kTenMinutes, f32).copy();
                minutes.eval();
                af::array resampled = audio::Resample(minutes, 8000, 16000);
                resampled.eval();
                af::sync();
            }
            const double megabytes = static_cast<double>(allocated() - before) / 1048576.0;
            const double in_out = 3.0 * kTenMinutes * sizeof(float) / 1048576.0;
            std::printf("  10 min at 8 kHz to 16 kHz took %.0f MB of device memory; its input and output are %.0f MB\n",
                        megabytes, in_out);
            Expect(megabytes < in_out + 200.0, "resampling 10 minutes took " + std::to_string(megabytes) +
                                                   " MB of device memory (framing it all at once takes 310 MB more than its input and output)");
            af::deviceGC();
        }
        for (const auto& [orig, next] : {std::pair{44100, 16000}, {16000, 44100}, {48000, 16000}, {16000, 16000}}) {
            const af::array noise = af::randu(6000) - 0.5f;
            const int64_t needed = audio::ResampleInputLength(1000, orig, next);
            const std::vector<float> whole = Host(audio::Resample(noise, orig, next)(af::seq(0, 999)));
            const std::vector<float> part = Host(audio::Resample(noise(af::seq(0, static_cast<double>(needed - 1))), orig, next)(af::seq(0, 999)));
            const std::vector<std::complex<double>> whole_c(whole.begin(), whole.end()), part_c(part.begin(), part.end());
            Compare("first 1000 of " + std::to_string(orig) + "_to_" + std::to_string(next), part_c, whole_c, 1e-6);
        }

        // 10 kHz at 44.1 kHz lies above 16 kHz's Nyquist frequency: taken to
        // 16 kHz it must be removed, not folded to 6 kHz (linear
        // interpolation left RMS 0.598 of 0.707).
        const auto rms = [](const std::vector<float>& x) {
            double sum = 0.0;
            for (const float v : x) sum += double(v) * v;
            return x.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(x.size()));
        };
        std::vector<float> tone(44100);
        for (size_t i = 0; i < tone.size(); ++i)
            tone[i] = static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * 10000.0 * static_cast<double>(i) / 44100.0));
        const double in_rms = rms(tone);
        const double torch_rms = resample.at("alias_10k_44100_to_16000").at("output_rms").get<double>();
        const double core_rms = rms(Host(audio::Resample(af::array(static_cast<dim_t>(tone.size()), tone.data()), 44100, 16000)));
        cyxwiz::AudioData clip;
        clip.samples = tone;
        clip.num_samples = tone.size();
        clip.sample_rate = 44100;
        clip.original_sample_rate = 44100;
        clip.valid = true;
        const cyxwiz::AudioData wrapped = cyxwiz::AudioProcessing::Resample(clip, 16000);
        const double wrapper_rms = wrapped.valid ? rms(wrapped.samples) : in_rms;
        for (const auto& [what, value] : {std::pair<std::string, double>{"core", core_rms}, {"AudioProcessing::Resample", wrapper_rms}}) {
            const double db = 20.0 * std::log10(std::max(value, 1e-30) / in_rms);
            std::printf("  10 kHz 44.1 -> 16 kHz, %-26s RMS %.4f of %.4f: %.1f dB (torchaudio %.4f)\n", what.c_str(), value,
                        in_rms, db, torch_rms);
            Expect(db < -40.0, what + ": a 10 kHz tone taken from 44.1 to 16 kHz keeps RMS " + std::to_string(value) +
                                   " (" + std::to_string(db) + " dB; it must be removed, below -40 dB)");
            Expect(std::fabs(value - torch_rms) < 1e-4, what + ": RMS " + std::to_string(value) + ", torchaudio " +
                                                            std::to_string(torch_rms));
        }
        Expect(wrapped.valid && wrapped.sample_rate == 16000 && wrapped.num_samples == 16000 &&
                   wrapped.samples.size() == 16000,
               "AudioProcessing::Resample: 16000 samples at 16 kHz (" + wrapped.error_message + ")");

        // SignalProcessing::Resample (to a sample count, linear through the
        // end points) needs two points out.
        Expect(cyxwiz::SignalProcessing::Resample({1.0, 2.0, 3.0}, 1).empty() &&
                   cyxwiz::SignalProcessing::Resample({1.0, 2.0, 3.0}, 0).empty(),
               "SignalProcessing::Resample to fewer than 2 samples is refused (empty)");
        const std::vector<double> two = cyxwiz::SignalProcessing::Resample({1.0, 2.0, 3.0}, 2);
        Expect(two.size() == 2 && two[0] == 1.0 && two[1] == 3.0, "SignalProcessing::Resample to 2 samples keeps the end points");
    }

    std::cout << "training augmentation\n";
    {
        std::ifstream augment_in(CYXWIZ_AUDIO_AUGMENT_FIXTURE);
        if (!augment_in.good()) throw std::runtime_error(std::string("cannot open ") + CYXWIZ_AUDIO_AUGMENT_FIXTURE);
        const json augment = json::parse(augment_in);
        const auto u64_of = [](const json& text) { return std::stoull(text.get<std::string>()); };

        bool hashes_match = true;
        for (const auto& pair : augment.at("hash"))
            hashes_match = hashes_match && audio::CounterHash(u64_of(pair.at(0))) == u64_of(pair.at(1));
        Expect(hashes_match, "CounterHash gives SplitMix64's values");
        const json& uniforms = augment.at("uniforms");
        bool uniforms_match = true;
        for (size_t i = 0; i < uniforms.at("indices").size(); ++i)
            uniforms_match = uniforms_match && audio::CounterUniform(u64_of(uniforms.at("key")), u64_of(uniforms.at("indices").at(i))) ==
                                                   uniforms.at("values").at(i).get<float>();
        Expect(uniforms_match, "CounterUniform gives numpy's uniforms bit for bit");
        // The device's: the same u64 hash in ArrayFire (wrap-around products,
        // shifts, 64-bit constants), every value bit for bit the host's, the
        // high index and key bits included.
        {
            std::vector<unsigned long long> keys_in, indices_in;
            std::vector<float> host_values;
            for (unsigned long long i = 0; i < 4096; ++i) {
                const unsigned long long key = i % 3 == 0 ? ~0ull - i : 0x0123456789ABCDEFull * (i + 1);
                const unsigned long long index = i < 2048 ? i : (1ull << (i % 64)) + i;
                keys_in.push_back(key);
                indices_in.push_back(index);
                host_values.push_back(audio::CounterUniform(key, index));
            }
            const auto n = static_cast<dim_t>(keys_in.size());
            const std::vector<float> device_values =
                Host(audio::CounterUniforms(af::array(n, keys_in.data()), af::array(n, indices_in.data())));
            size_t differ = 0;
            for (size_t i = 0; i < host_values.size(); ++i) differ += device_values[i] != host_values[i];
            std::printf("  %-48s %zu of %zu differ\n", "CounterUniforms on the device vs the host", differ, host_values.size());
            Expect(differ == 0, "CounterUniforms on the device equals CounterUniform on the host bit for bit (" +
                                    std::to_string(differ) + " differ)");
        }
        std::printf("  %-48s %s\n", "hash and uniforms", hashes_match && uniforms_match ? "exact" : "DIFFER");

        const json& normal = augment.at("counter_normal");
        std::vector<unsigned long long> keys;
        for (const auto& key : normal.at("keys")) keys.push_back(u64_of(key));
        const af::array key_array(static_cast<dim_t>(keys.size()), keys.data());
        const auto noise_samples = normal.at("samples").get<int64_t>();
        const af::array noise = audio::CounterNormal(noise_samples, key_array);
        Compare("CounterNormal (Box-Muller of the uniforms)", noise, normal.at("values"), 1e-5);
        // A clip's first values do not depend on how many are asked for.
        Expect(af::allTrue<bool>(audio::CounterNormal(100, key_array) == noise(af::seq(0, 99), af::span)),
               "CounterNormal: the first 100 values are the same for 100 and for all samples");
        {
            // Runs: two clips of 2^20 samples are made in two runs of 2^19
            // samples each; each clip alone (2^20 values) in one. Every value
            // of the runs equals the one-run value bit for bit.
            constexpr dim_t kSamples = dim_t{1} << 20;
            const unsigned long long pair[] = {0x0123456789ABCDEFull, ~0ull};
            const af::array in_runs = audio::CounterNormal(kSamples, af::array(2, pair));
            bool same = true;
            for (int c = 0; c < 2; ++c)
                same = same && af::allTrue<bool>(audio::CounterNormal(kSamples, af::array(1, &pair[c])) == in_runs(af::span, c));
            std::printf("  %-48s %s\n", "CounterNormal in runs vs in one run", same ? "bit for bit" : "DIFFER");
            Expect(same, "CounterNormal: the values made in runs equal those made in one run, bit for bit");
        }
        {
            // A noisy batch of a long whole recording: 10 and 20 minutes at
            // 16 kHz. Beside the clip, its memory is the noise and the result
            // (2 x the waveform) and the noise's runs, whose u64 temporaries
            // are about 2^20 values whatever the clip: the memory beyond the
            // noise and the result does not grow with the clip.
            const auto allocated = [] {
                size_t bytes = 0, buffers = 0, locked = 0, locked_buffers = 0;
                af::deviceMemInfo(&bytes, &buffers, &locked, &locked_buffers);
                return bytes;
            };
            const auto beyond = [&](dim_t samples_long) {
                af::array clip = af::sin(af::range(af::dim4(samples_long), 0, f32) * 0.001f);
                clip.eval();
                af::sync();
                af::deviceGC();
                const size_t before = allocated();
                {
                    const unsigned long long key = 7;
                    const int whole = static_cast<int>(samples_long);
                    const float snr_db = 10.0f;
                    af::array noisy = audio::AddNoise(clip, audio::CounterNormal(samples_long, af::array(1, &key)),
                                                      af::array(1, &snr_db), af::array(1, &whole));
                    noisy.eval();
                    af::sync();
                }
                const double megabytes = static_cast<double>(allocated() - before) / 1048576.0;
                const double waveform = static_cast<double>(samples_long) * sizeof(float) / 1048576.0;
                std::printf("  noise at an SNR on %lld min at 16 kHz: %.0f MB of device memory beside the clip (%.0f MB), "
                            "%.0f MB beyond the noise and the result\n",
                            static_cast<long long>(samples_long / 960000), megabytes, waveform, megabytes - 2.0 * waveform);
                af::deviceGC();
                return megabytes - 2.0 * waveform;
            };
            const double ten_minutes = beyond(600 * 16000), twenty_minutes = beyond(1200 * 16000);
            Expect(twenty_minutes < ten_minutes + 16.0 && ten_minutes < 160.0,
                   "noise on a long clip: the memory beyond the noise and the result stays bounded (" + std::to_string(ten_minutes) +
                       " MB for 10 minutes, " + std::to_string(twenty_minutes) + " MB for 20)");
            af::deviceGC();
        }

        std::vector<float> clip_samples;
        for (const auto& name : augment.at("batch")) {
            const std::vector<float> clip = Floats(augment.at("clips").at(name.get<std::string>()));
            clip_samples.insert(clip_samples.end(), clip.begin(), clip.end());
        }
        const auto clips = static_cast<dim_t>(augment.at("batch").size());
        const af::array waves(static_cast<dim_t>(clip_samples.size()) / clips, clips, clip_samples.data());
        const std::vector<float> gains = Floats(augment.at("gain").at("gain_db"));
        const af::array gain_db(static_cast<dim_t>(gains.size()), gains.data());
        Compare("gain", audio::Gain(waves, gain_db), augment.at("gain").at("out"), 1e-6);
        const float no_gain[] = {0.0f, 0.0f};
        Expect(af::allTrue<bool>(audio::Gain(waves, af::array(2, no_gain)) == waves), "Gain: 0 dB leaves the clips as they are");
        {
            // A gain of g dB on dB features: the whole clip moves by g, the
            // top_db floor too (it is the clip's largest value - top_db), and
            // a per-clip normalization (its mean and std) gives the same values
            // as without the gain. top_db 30 puts many values on the floor.
            constexpr dim_t kSamples = 8000;
            const unsigned long long keys2[] = {11, 12};
            const af::array tone = af::sin(af::range(af::dim4(kSamples, 2), 0, f32) * 0.2f) * 0.5f +
                                   0.01f * audio::CounterNormal(kSamples, af::array(2, keys2));
            const float db[] = {6.0f, -9.5f};
            const af::array gained = audio::Gain(tone, af::array(2, db));
            for (const float power : {2.0f, 1.0f}) {
                audio::AudioFeatureSpec spec;
                spec.n_fft = 256;
                spec.hop_length = 128;
                spec.n_mels = 32;
                spec.power = power;
                spec.scale = audio::FeatureScale::Decibel;
                spec.top_db = 30.0f;
                const af::array plain = audio::MelSpectrogram(tone, spec), loud = audio::MelSpectrogram(gained, spec);
                const auto clips2 = static_cast<unsigned>(plain.dims(2));
                const af::array shift = af::tile(af::moddims(af::array(2, db), 1, 1, 2), static_cast<unsigned>(plain.dims(0)),
                                                 static_cast<unsigned>(plain.dims(1)));
                const double moved = af::max<double>(af::abs(loud - plain - shift));
                const double peaks = af::max<double>(af::max(af::max(plain, 0), 1));
                const af::array clip_max = af::tile(af::max(af::max(plain, 0), 1), static_cast<unsigned>(plain.dims(0)),
                                                    static_cast<unsigned>(plain.dims(1)));
                const double on_floor = af::count<double>(plain <= clip_max - 30.0f + 1e-4f);
                const auto normalized = [&](const af::array& x) {
                    const af::array flat = af::moddims(x, x.dims(0) * x.dims(1), clips2);
                    const af::array centred = flat - af::tile(af::mean(flat, 0), static_cast<unsigned>(flat.dims(0)));
                    return centred / af::tile(af::stdev(flat, AF_VARIANCE_POPULATION, 0), static_cast<unsigned>(flat.dims(0)));
                };
                const double after = af::max<double>(af::abs(normalized(loud) - normalized(plain)));
                std::printf("  gain on dB features (power %.0f): moved by g within %.1e (%.0f of %lld values on the top_db floor, peak %.1f dB); per-clip normalized differ by %.1e\n",
                            power, moved, on_floor, static_cast<long long>(plain.elements()), peaks, after);
                Expect(on_floor > 0 && moved < 1e-3, "a gain of g dB moves every dB feature by g, the top_db floor included (" +
                                                          std::to_string(moved) + ")");
                Expect(after < 1e-4, "a per-clip normalization removes a gain on dB features (" + std::to_string(after) + ")");
            }
        }

        const json& noisy = augment.at("add_noise");
        const std::vector<float> input = Floats(noisy.at("waveforms"));
        const std::vector<float> snr = Floats(noisy.at("snr_db"));
        std::vector<int> lengths;
        for (const auto& length : noisy.at("lengths")) lengths.push_back(length.get<int>());
        const auto noise_clips = static_cast<dim_t>(lengths.size());
        const af::array noise_in(noise_samples, noise_clips, input.data());
        const af::array added = audio::AddNoise(noise_in, noise, af::array(noise_clips, snr.data()),
                                                af::array(noise_clips, lengths.data()));
        // torchaudio adds noise after a clip's length too; the Engine leaves
        // the batch's padding as it is: compared within the lengths, and
        // unchanged after them.
        const std::vector<float> torch_out = Floats(noisy.at("out")), got = Host(added), noise_host = Host(noise);
        std::vector<std::complex<double>> within, expected_within;
        bool padding_kept = true;
        for (dim_t c = 0; c < noise_clips; ++c) {
            double signal = 0.0, added_energy = 0.0;
            for (dim_t i = 0; i < noise_samples; ++i) {
                const size_t at = static_cast<size_t>(c * noise_samples + i);
                if (i < lengths[static_cast<size_t>(c)]) {
                    within.emplace_back(got[at]);
                    expected_within.emplace_back(torch_out[at]);
                    signal += double(input[at]) * input[at];
                    added_energy += (double(got[at]) - input[at]) * (double(got[at]) - input[at]);
                } else {
                    padding_kept = padding_kept && got[at] == input[at];
                }
            }
            if (signal > 0.0) {
                const double measured = 10.0 * std::log10(signal / added_energy);
                std::printf("  add_noise clip %d: SNR %.4f dB measured, %.1f dB asked\n", static_cast<int>(c), measured,
                            snr[static_cast<size_t>(c)]);
                Expect(std::fabs(measured - snr[static_cast<size_t>(c)]) < 0.01,
                       "AddNoise: clip " + std::to_string(c) + " has SNR " + std::to_string(measured) + " dB, asked " +
                           std::to_string(snr[static_cast<size_t>(c)]));
            } else {
                Expect(added_energy == 0.0, "AddNoise: a silent clip is left as it is");
            }
        }
        Compare("add_noise (within each clip's length)", within, expected_within, 1e-5);
        Expect(padding_kept, "AddNoise: the samples after a clip's length are left as they are");
        const float infinite[] = {INFINITY, INFINITY, INFINITY};
        Expect(af::allTrue<bool>(audio::AddNoise(noise_in, noise, af::array(noise_clips, infinite),
                                                 af::array(noise_clips, lengths.data())) == noise_in),
               "AddNoise: an infinite SNR leaves the clips as they are");
        // The SDK wrapper: the core's noise from its seed.
        {
            cyxwiz::AudioData clip;
            clip.samples.assign(input.begin(), input.begin() + noise_samples);
            clip.num_samples = clip.samples.size();
            clip.sample_rate = 16000;
            clip.valid = true;
            const cyxwiz::AudioData wrapped = cyxwiz::AudioProcessing::AddNoise(clip, 10.0f, 251u);
            const unsigned long long key = 251u;
            const float ten = 10.0f;
            const int whole = static_cast<int>(noise_samples);
            const std::vector<float> core = Host(audio::AddNoise(
                af::array(noise_samples, clip.samples.data()), audio::CounterNormal(noise_samples, af::array(1, &key)),
                af::array(1, &ten), af::array(1, &whole)));
            Expect(wrapped.valid && wrapped.samples == core,
                   "AudioProcessing::AddNoise gives the core's AddNoise with CounterNormal from its seed");
        }

        const json& masks = augment.at("masks");
        const auto bins = masks.at("bins").get<dim_t>(), frames = masks.at("frames").get<dim_t>(),
                   mask_clips = masks.at("clips").get<dim_t>();
        const std::vector<float> feature_values = Floats(masks.at("features"));
        const af::array features(bins, frames, mask_clips, feature_values.data());
        for (const auto& c : masks.at("cases")) {
            const std::string name = c.at("name").get<std::string>();
            const int param = c.at("mask_param").get<int>();
            const auto size = c.at("size").get<int64_t>();
            std::vector<int> firsts, ends;  // (masks, clips) column-major: mask fastest
            bool spans_match = true;
            const size_t count = c.at("widths").size();
            for (dim_t clip = 0; clip < mask_clips; ++clip) {
                for (size_t m = 0; m < count; ++m) {
                    const audio::MaskSpan span = audio::MaskSpanOf(c.at("widths").at(m).at(clip).get<float>(),
                                                                   c.at("starts").at(m).at(clip).get<float>(), param, size);
                    spans_match = spans_match && span.first == c.at("firsts").at(m).at(clip).get<int64_t>() &&
                                  span.end == c.at("ends").at(m).at(clip).get<int64_t>();
                    firsts.push_back(static_cast<int>(span.first));
                    ends.push_back(static_cast<int>(span.end));
                }
            }
            Expect(spans_match, name + ": MaskSpanOf gives torchaudio's spans");
            const af::array masked = audio::MaskAlongAxis(features, af::array(static_cast<dim_t>(count), mask_clips, firsts.data()),
                                                          af::array(static_cast<dim_t>(count), mask_clips, ends.data()),
                                                          c.at("engine_axis").get<int>());
            Compare("mask_along_axis_iid " + name, masked, c.at("out"), 0.0);
        }
    }

    std::cout << "delta features\n";
    {
        std::ifstream deltas_in(CYXWIZ_AUDIO_DELTAS_FIXTURE);
        if (!deltas_in.good()) throw std::runtime_error(std::string("cannot open ") + CYXWIZ_AUDIO_DELTAS_FIXTURE);
        const json deltas = json::parse(deltas_in);
        const auto features_of = [](const json& j) {  // (bins, frames, clips), the fixture's [clips, frames, bins]
            const std::vector<float> v = Floats(j.at("features"));
            return af::array(j.at("bins").get<dim_t>(), j.at("frames").get<dim_t>(), j.at("clips").get<dim_t>(), v.data());
        };
        // A case that throws fails by its name, and the others still run.
        const auto guarded = [](const std::string& name, const std::function<void()>& check) {
            try {
                check();
            } catch (const std::exception& e) {
                Expect(false, "compute_deltas " + name + " threw: " + e.what());
            }
        };
        for (const auto& c : deltas.at("cases")) guarded(c.at("name").get<std::string>(), [&] {
            const std::string name = c.at("name").get<std::string>();
            const int window = c.at("win_length").get<int>();
            const af::array input = features_of(deltas.at("inputs").at(c.at("input").get<std::string>()));
            const af::array delta = audio::ComputeDeltas(input, window);
            const af::array delta2 = audio::ComputeDeltas(delta, window);
            if (input.dims(1) == 1) {
                // One frame has no change over time: 0 exactly. torchaudio's
                // convolution leaves its rounding there, with nothing to
                // divide an error by.
                Expect(af::allTrue<bool>(delta == 0.0f) && af::allTrue<bool>(delta2 == 0.0f),
                       "compute_deltas " + name + ": one frame gives 0");
                double rounding = 0.0;
                for (const float v : Floats(c.at("delta"))) rounding = std::max(rounding, std::fabs(double(v)));
                Expect(rounding < 1e-6, name + ": torchaudio gives 0 but for its rounding");
            } else {
                Compare("compute_deltas " + name, delta, c.at("delta"), 1e-5);
                Compare("delta-delta " + name, delta2, c.at("delta_delta"), 1e-5);
            }
            // Lengths that are every frame give the same bits as no lengths.
            const af::array full = af::constant(static_cast<int>(input.dims(1)), input.dims(2), s32);
            Expect(af::allTrue<bool>(audio::ComputeDeltas(input, full, window) == delta),
                   name + ": lengths of every frame give the deltas without lengths, bit for bit");
        });

        // Clips of different lengths in one batch, large values after each
        // clip's frames: torchaudio on each clip alone, 0 after its frames.
        const json& padded = deltas.at("lengths");
        const af::array clips_batch = features_of(padded);
        std::vector<int> lengths = padded.at("lengths").get<std::vector<int>>();
        const auto clips = static_cast<dim_t>(lengths.size());
        const af::array own(clips, lengths.data());
        // The same batch with NaN and infinity after each clip's frames.
        af::array poisoned = clips_batch;
        {
            std::vector<float> host = Host(clips_batch);
            const auto bins = clips_batch.dims(0), frames = clips_batch.dims(1);
            for (dim_t clip = 0; clip < clips; ++clip)
                for (dim_t f = lengths[static_cast<size_t>(clip)]; f < frames; ++f)
                    for (dim_t b = 0; b < bins; ++b)
                        host[static_cast<size_t>((clip * frames + f) * bins + b)] = (f + b) % 2 ? NAN : INFINITY;
            poisoned = af::array(bins, frames, clips, host.data());
        }
        for (const auto& c : padded.at("cases")) guarded(c.at("name").get<std::string>(), [&] {
            const std::string name = c.at("name").get<std::string>();
            const int window = c.at("win_length").get<int>();
            const af::array delta = audio::ComputeDeltas(clips_batch, own, window);
            const af::array delta2 = audio::ComputeDeltas(delta, own, window);
            Compare("compute_deltas " + name + " (each clip alone)", delta, c.at("delta"), 1e-5);
            Compare("delta-delta " + name + " (each clip alone)", delta2, c.at("delta_delta"), 1e-5);
            const af::array from_poisoned = audio::ComputeDeltas(poisoned, own, window);
            Expect(af::allTrue<bool>(from_poisoned == delta) && af::allTrue<bool>(audio::ComputeDeltas(from_poisoned, own, window) == delta2),
                   name + ": NaN and infinity after each clip's frames change no bit of the deltas");
            bool alone = true;
            for (int clip = 0; clip < static_cast<int>(clips); ++clip) {
                const int frames_own = lengths[static_cast<size_t>(clip)];
                const af::array one = clips_batch(af::span, af::seq(0, frames_own - 1), clip);
                const af::array in_batch = delta(af::span, af::seq(0, frames_own - 1), clip);
                alone = alone && af::allTrue<bool>(audio::ComputeDeltas(one, window) == in_batch);
            }
            Expect(alone, name + ": each clip's deltas in the batch equal its deltas alone, bit for bit");
        });
        // A length of 0 gives 0; a length past the frames is every frame.
        guarded("lengths 0 and past the frames", [&] {
            const int none_and_past[] = {0, 1000};
            const af::array two = clips_batch(af::span, af::span, af::seq(0, 1));
            const af::array clamped = audio::ComputeDeltas(two, af::array(2, none_and_past), 5);
            Expect(af::allTrue<bool>(clamped(af::span, af::span, 0) == 0.0f) &&
                       af::allTrue<bool>(clamped(af::span, af::span, 1) == audio::ComputeDeltas(two(af::span, af::span, 1), 5)),
                   "ComputeDeltas: a clip of 0 frames gives 0, a length past the frames reads every frame");
        });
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
        refused("resampling from 0 Hz", [&] { audio::Resample(batch, 0, 16000); });
        const auto last = std::numeric_limits<int64_t>::max();
        Expect(!audio::ValidateResample(std::numeric_limits<int>::max(), 1).empty(),
               "oversized filter width is rejected before narrowing");
        Expect(audio::ResampledLength(last, 3, 2) == (last / 3) * 2 + 1,
               "a representable output length survives a large intermediate product");
        refused("resampled length overflow", [&] { audio::ResampledLength(last, 1, 2); });
        refused("resampler context overflow", [&] { audio::ResampleInputLength(last, 2, 1); });
        refused("resampler seek overflow", [&] { audio::ResampleWindowOf(last, 2, 1); });
        refused("resampling 44100 to 16001 Hz (filter too large)", [&] { audio::Resample(batch, 44100, 16001); });
        refused("a gain for one of two clips", [&] { audio::Gain(batch, af::constant(1.0f, 1)); });
        refused("noise of another shape", [&] {
            audio::AddNoise(batch, batch(af::seq(0, 99), af::span), af::constant(10.0f, 2), af::constant(100, 2));
        });
        refused("noise keys that are not u64", [&] { audio::CounterNormal(10, af::constant(1, 2, s32)); });
        refused("a mask along the clips (axis 2)", [&] {
            audio::MaskAlongAxis(af::constant(1.0f, 4, 5, 2), af::constant(0, 1, 2, s32), af::constant(1, 1, 2, s32), 2);
        });
        refused("a delta window of 2", [&] { audio::ComputeDeltas(af::constant(1.0f, 4, 5, 2), 2); });
        refused("delta lengths for one of two clips", [&] {
            audio::ComputeDeltas(af::constant(1.0f, 4, 5, 2), af::constant(5, 1, s32), 5);
        });
        refused("deltas of integer features", [&] { audio::ComputeDeltas(af::constant(1, 4, 5, 2, s32), 5); });
        refused("mask bounds for one of two clips", [&] {
            audio::MaskAlongAxis(af::constant(1.0f, 4, 5, 2), af::constant(0, 1, 1, s32), af::constant(1, 1, 1, s32), 0);
        });
        Expect(audio::ValidateResample(44100, 16000).empty() && !audio::ValidateResample(44100, 16001).empty() &&
                   !audio::ValidateResample(0, 16000).empty() && audio::ResampleInputLength(0, 8000, 16000) == 0,
               "ValidateResample: empty for 44.1 -> 16 kHz, a reason for 44100 -> 16001 and 0 Hz");
        Expect(audio::ResampledLength(1600, 16000, 16000) == 1600 && audio::ResampledLength(441, 44100, 16000) == 160 &&
                   audio::ResampledLength(442, 44100, 16000) == 161,
               "ResampledLength: equal rates keep the count; ceil(160 x samples / 441) for 44.1 -> 16 kHz");
        Expect(audio::FrameCount(base, 1600) == 9 && audio::FrameCount(base, 200) == 0,
               "FrameCount: 1 + 1600 / 200 with center, 0 for a clip reflect padding cannot take");
        Expect(audio::FrameCount(base, last) == 1 + last / base.HopLength(),
               "center padding does not overflow a representable frame count");
        base.hop_length = 1;
        refused("one frame past the index limit", [&] { audio::FrameCount(base, last); });
        base.n_fft = 401;
        Expect(audio::FrameCount(base, last) == last, "odd centered window consumes one sample");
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
