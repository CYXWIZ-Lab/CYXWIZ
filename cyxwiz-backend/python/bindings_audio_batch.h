#pragma once

#include "cyxwiz/audio_training_draws.h"
#include "bindings_audio_transforms.h"
#include "cyxwiz/audio_processing.h"
#include "cyxwiz/tensor.h"

#include <arrayfire.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <tuple>

namespace pycyxwiz_bindings {
namespace audio_batch {

template <class T>
void Choice(py::dict& opts, const char* name, T& value, std::initializer_list<const char*> words) {
    if (!opts.contains(name)) return;
    const auto key = opts.attr("pop")(name).cast<std::string>();
    auto it = std::find(words.begin(), words.end(), key);
    if (it == words.end()) throw std::invalid_argument(std::string("Unknown ") + name + ": " + key);
    value = static_cast<T>(it - words.begin());
}

inline dsp::AudioFeatureSpec Settings(int rate, const std::string& feature, py::dict& opts) {
    dsp::AudioFeatureSpec spec;
    spec.sample_rate = rate;
    spec.scale = dsp::FeatureScale::Decibel;
    if (feature != "waveform") {
        if (feature != "spectrogram" && feature != "mel" && feature != "mfcc")
            throw std::invalid_argument("feature must be waveform, spectrogram, mel or mfcc");
        Read(opts, "n_fft", spec.n_fft);
        Read(opts, "win_length", spec.win_length);
        Read(opts, "hop_length", spec.hop_length);
        Choice(opts, "window", spec.window, {"hann", "hamming", "rectangular"});
        Read(opts, "center", spec.center);
        Choice(opts, "pad_mode", spec.pad_mode, {"reflect", "constant", "replicate"});
        Read(opts, "power", spec.power);
        Choice(opts, "scale", spec.scale, {"linear", "log", "db"});
        Read(opts, "floor", spec.floor);
        Read(opts, "top_db", spec.top_db);
        if (feature != "spectrogram") {
            Read(opts, "n_mels", spec.n_mels);
            Read(opts, "fmin", spec.f_min);
            Read(opts, "fmax", spec.f_max);
            Choice(opts, "mel_scale", spec.mel_scale, {"htk", "slaney"});
            Choice(opts, "mel_norm", spec.mel_norm, {"none", "slaney"});
        }
        if (feature == "mfcc") Read(opts, "n_mfcc", spec.n_mfcc);
        if (auto error = dsp::ValidateSpec(spec); !error.empty()) throw std::invalid_argument(error);
        if (feature == "mfcc" && (spec.scale == dsp::FeatureScale::Linear || spec.n_mfcc > spec.n_mels))
            throw std::invalid_argument("MFCC requires log or db and n_mfcc <= n_mels");
    }
    if (!opts.empty()) throw std::invalid_argument("Unexpected " + feature + " option: " +
                                                  py::str((*opts.begin()).first).cast<std::string>());
    return spec;
}

// Keep equal-rate, equal-length recordings together. Padding a waveform before
// resampling, reflected framing or dB clipping can change its last real frames.
inline std::pair<cyxwiz::Tensor, std::vector<int32_t>> Load(
    const std::vector<std::filesystem::path>& paths, int rate, int cap, const std::string& feature, py::kwargs kwargs) {
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    if (paths.empty() || paths.size() > limit || rate < 1 || cap < 0)
        throw std::invalid_argument("Supply audio paths, a positive sample_rate and nonnegative max_samples");
    py::dict opts = kwargs.attr("copy")();
    const auto options = ReadBatchOptions(opts, cap, paths.size());
    const auto spec = Settings(rate, feature, opts);
    py::gil_scoped_release unlock;
    const bool raw = feature == "waveform";
    const int bins = raw ? 1 : feature == "spectrogram" ? spec.Bins() : feature == "mel" ? spec.n_mels : spec.n_mfcc;
    CheckScaling(options, raw, bins);
    const int minimum = raw ? 1 : !spec.center ? spec.n_fft :
                        spec.pad_mode == dsp::PadMode::Reflect ? spec.n_fft / 2 + 1 : 1;
    const auto steps = [&](int64_t samples) { return raw ? samples : dsp::FrameCount(spec, samples); };
    if (cap && cap < minimum) throw std::invalid_argument("max_samples is shorter than one audio frame");
    const auto count = static_cast<int64_t>(paths.size());
    int64_t longest = cap ? steps(cap) : 0;
    std::vector<int32_t> lengths;
    std::vector<cyxwiz::AudioData> audio;
    std::map<std::tuple<int, size_t, int64_t>, std::vector<size_t>> groups;
    for (const auto& path : paths) {
        dsp::ResampleWindow window{};
        if (options.clip_mode == "centre" || options.clip_mode == "random") {
            auto header = cyxwiz::AudioProcessing::ReadAudioHeader(path);
            if (!header.valid) throw std::invalid_argument("Audio row " + std::to_string(audio.size()) +
                                                           ": " + header.error_message);
            if (header.frames < 0 || header.sample_format.empty()) {
                // Compressed streams can have approximate header lengths.
                const auto facts = cyxwiz::AudioProcessing::CheckAudio(path);
                if (!facts.valid) throw std::invalid_argument(facts.error_message);
                header.frames = facts.frames;
            }
            if (auto error = dsp::ValidateResample(header.sample_rate, rate); !error.empty())
                throw std::invalid_argument(error);
            if (header.frames > limit) throw std::overflow_error("Recording exceeds the window index range");
            const auto total = dsp::ResampledLength(header.frames, header.sample_rate, rate);
            const bool random = options.clip_mode == "random" && options.training;
            const auto first = dsp::training::CropStart(total - cap, random, options.round, options.Row(audio.size()));
            window = dsp::ResampleWindowOf(first, header.sample_rate, rate);
        }
        // Start at a resampler block boundary with enough filter context.
        auto clip = cyxwiz::AudioProcessing::ReadAudio(path, window.input_first, cap + window.skip, rate);
        if (!clip.valid || clip.samples.empty())
            throw std::invalid_argument("Audio row " + std::to_string(audio.size()) + ": " + clip.error_message);
        if (auto error = dsp::ValidateResample(clip.sample_rate, rate); !error.empty()) throw std::invalid_argument(error);
        if (clip.samples.size() > limit) throw std::overflow_error("Audio input exceeds the device index range");
        if (std::any_of(clip.samples.begin(), clip.samples.end(), [](float v) { return !std::isfinite(v); }))
            throw std::invalid_argument("Nonfinite audio in " + clip.filepath);
        auto samples = dsp::ResampledLength(clip.samples.size(), clip.sample_rate, rate);
        if (samples > limit) throw std::overflow_error("Resampled clip exceeds the device index range");
        if (samples <= window.skip) throw std::invalid_argument("Audio window is empty: " + clip.filepath);
        samples -= window.skip;
        if (cap) samples = std::min<int64_t>(samples, cap);
        const auto real = steps(std::max<int64_t>(minimum, samples));
        longest = std::max(longest, real);
        if (real < 1 || longest > limit / count / bins || (!raw && real > limit / spec.n_fft))
            throw std::overflow_error("Audio batch exceeds the device index range");
        lengths.push_back(static_cast<int32_t>(real));
        groups[{clip.sample_rate, clip.samples.size(), window.skip}].push_back(audio.size());
        audio.push_back(std::move(clip));
    }
    af::array output, means, deviations;
    if (options.statistics == "per_bin") {
        means = af::array(bins, options.means.data());
        deviations = af::array(bins, options.deviations.data());
    }
    for (const auto& [source, rows] : groups) {
        const auto [hz, size, skip] = source;
        const auto n = static_cast<dim_t>(rows.size());
        const auto frames = lengths[rows.front()];
        const auto samples = dsp::ResampledLength(size, hz, rate);
        if (size > static_cast<size_t>(limit / n) || samples > limit / n || (!raw && frames > limit / n / spec.n_fft))
            throw std::overflow_error("Audio workspace exceeds the device index range");
        std::vector<float> packed = std::move(audio[rows.front()].samples);
        packed.reserve(size * rows.size());
        for (size_t j = 1; j < rows.size(); ++j) {
            auto& row = audio[rows[j]].samples;
            packed.insert(packed.end(), row.begin(), row.end());
            std::vector<float>().swap(row);
        }
        af::array waves(size, n, packed.data());
        if (hz != rate) waves = dsp::Resample(waves, hz, rate);
        if (cap && (skip || samples > cap))
            waves = waves(af::seq(static_cast<double>(skip), static_cast<double>(std::min(samples, skip + cap) - 1)),
                          af::span);
        waves = Augment(waves, options, rows);
        if (waves.dims(0) < minimum)
            waves = af::join(0, waves, af::constant(0, minimum - waves.dims(0), n, f32));
        af::array part = raw ? af::moddims(waves, 1, frames, n)
                        : feature == "mel" ? dsp::MelSpectrogram(waves, spec)
                        : feature == "mfcc" ? dsp::Mfcc(waves, spec)
                        : dsp::Spectrogram(waves, spec);
        part = ScaleAndMask(std::move(part), options, rows, means, deviations);
        if (n == count && frames == longest) {
            output = std::move(part);
        } else {
            if (output.isempty()) output = af::constant(0, bins, longest, count, f32);
            for (dim_t j = 0; j < n; ++j)
                output(af::span, af::seq(0, frames - 1), static_cast<int>(rows[j])) = part(af::span, af::span, static_cast<int>(j));
        }
    }
    return {cyxwiz::Tensor::FromRowMajorFlatArray(af::flat(output),
                {paths.size(), static_cast<size_t>(longest), static_cast<size_t>(bins)}), std::move(lengths)};
}

}  // namespace audio_batch
}  // namespace pycyxwiz_bindings
