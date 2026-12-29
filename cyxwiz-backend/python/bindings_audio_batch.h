#pragma once

#include "cyxwiz/audio_training_draws.h"
#include "bindings_audio_transforms.h"
#include "bindings_audio_cache.h"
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

// These operations run on groups with identical real lengths. Compute the
// spectrum once, then reuse it for Mel projection and spectral measurements.
struct ExtraFeatures {
    float preemphasis = 0, rolloff_share = 0.85f;
    int deltas = 0, window = 5;
    bool use_pcen = false, rms = false, crossings = false, centroid = false, bandwidth = false, rolloff = false;
    dsp::PcenSpec pcen;

    int Count() const { return rms + crossings + centroid + bandwidth + rolloff; }

    void Parse(py::dict& opts, dsp::AudioFeatureSpec& spec) {
        Read(opts, "preemphasis", preemphasis);
        Choice(opts, "deltas", deltas, {"none", "delta", "delta_delta"});
        Read(opts, "delta_win_length", window);
        Read(opts, "rms", rms);
        Read(opts, "zero_crossings", crossings);
        Read(opts, "spectral_centroid", centroid);
        Read(opts, "spectral_bandwidth", bandwidth);
        Read(opts, "spectral_rolloff", rolloff);
        Read(opts, "rolloff_share", rolloff_share);
        if (!(preemphasis >= 0 && preemphasis <= 1 && rolloff_share > 0 && rolloff_share < 1))
            throw std::invalid_argument("Use preemphasis in [0,1] and rolloff_share in (0,1)");
        if (window < 3 || window > 99 || window % 2 == 0)
            throw std::invalid_argument("Use an odd delta_win_length between 3 and 99");
        if (opts.contains("scale") && opts["scale"].cast<std::string>() == "pcen") {
            opts.attr("pop")("scale");
            spec.scale = dsp::FeatureScale::Linear;
            use_pcen = true;
            Read(opts, "pcen_gain", pcen.gain);
            Read(opts, "pcen_bias", pcen.bias);
            Read(opts, "pcen_power", pcen.power);
            Read(opts, "pcen_time_constant", pcen.time_constant);
            Read(opts, "pcen_epsilon", pcen.epsilon);
            if (auto error = dsp::ValidatePcen(pcen); !error.empty()) throw std::invalid_argument(error);
        } else {
            Choice(opts, "scale", spec.scale, {"linear", "log", "db"});
        }
    }

    af::array Compute(const af::array& waves, const dsp::AudioFeatureSpec& spec, const std::string& feature) const {
        af::array scaled, spectrum;
        const bool spectral = centroid || bandwidth || rolloff;
        if (!spectral && !use_pcen) {
            scaled = feature == "mel" ? dsp::MelSpectrogram(waves, spec)
                   : feature == "mfcc" ? dsp::Mfcc(waves, spec) : dsp::Spectrogram(waves, spec);
        } else {
            auto power = spec;
            power.scale = dsp::FeatureScale::Linear;
            spectrum = dsp::Spectrogram(waves, power);
            spectrum.eval();
            const auto linear = feature == "spectrogram" ? spectrum : dsp::MelScaleSpectrogram(spectrum, power);
            auto scale = spec;
            if (feature == "mfcc" && spec.scale == dsp::FeatureScale::Decibel) scale.power = 2;
            scaled = use_pcen ? dsp::Pcen(linear, spec, pcen) : dsp::ScaleFeatures(linear, scale);
            if (feature == "mfcc") scaled = dsp::MfccFromMel(scaled, spec.n_mfcc);
        }
        if (deltas) {
            scaled.eval();
            auto first = dsp::ComputeDeltas(scaled, window);
            if (deltas == 2) first.eval();
            scaled = deltas == 1 ? af::join(0, scaled, first)
                                 : af::join(0, scaled, first, dsp::ComputeDeltas(first, window));
        }
        if (!Count()) return scaled;
        // Pack just the extra rows, so appending several scalars per frame
        // only copies the (potentially much larger) feature block once.
        af::array extra;
        const auto add = [&](const af::array& row) { extra = extra.isempty() ? row : af::join(0, extra, row); };
        if (rms) add(dsp::RmsEnergy(waves, spec));
        if (crossings) add(dsp::ZeroCrossingRate(waves, spec));
        if (spectral) {
            const af::array magnitude = spec.power == 2.0f ? af::sqrt(spectrum) : spectrum;
            if (centroid) add(dsp::SpectralCentroid(magnitude, spec));
            if (bandwidth) add(dsp::SpectralBandwidth(magnitude, spec));
            if (rolloff) add(dsp::SpectralRolloff(magnitude, spec, rolloff_share));
        }
        return af::join(0, scaled, extra);
    }
};

inline dsp::AudioFeatureSpec Settings(int rate, const std::string& feature, py::dict& opts, ExtraFeatures& extra) {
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
        extra.Parse(opts, spec);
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
    std::shared_ptr<AudioClipCache> cache;
    Read(opts, "clip_cache", cache);
    const auto options = ReadBatchOptions(opts, cap, paths.size(), rate);
    ExtraFeatures extra;
    const auto spec = Settings(rate, feature, opts, extra);
    py::gil_scoped_release unlock;
    const bool raw = feature == "waveform";
    const int base_bins = raw ? 1 : feature == "spectrogram" ? spec.Bins() : feature == "mel" ? spec.n_mels : spec.n_mfcc;
    const int blocks = 1 + extra.deltas;
    if (base_bins < 1 || base_bins > (limit - extra.Count()) / blocks)
        throw std::overflow_error("Audio feature width exceeds the device index range");
    const int bins = base_bins * blocks + extra.Count();
    CheckScaling(options, raw, bins);
    const int minimum = raw ? 1 : !spec.center ? spec.n_fft :
                        spec.pad_mode == dsp::PadMode::Reflect ? spec.n_fft / 2 + 1 : 1;
    const auto steps = [&](int64_t samples) { return raw ? samples : dsp::FrameCount(spec, samples); };
    if (cap && cap < minimum) throw std::invalid_argument("max_samples is shorter than one audio frame");
    const auto count = static_cast<int64_t>(paths.size());
    int64_t longest = cap ? steps(cap) : 0;
    // Reject an impossible capped output before reading even the first
    // member of a repeated-path group.
    if (longest > limit / count / bins) throw std::overflow_error("Audio batch exceeds the device index range");
    std::vector<int32_t> lengths;
    struct Clip {
        cyxwiz::AudioData decoded;
        AudioClipCache::View view;
        size_t first = 0, size = 0;
        const cyxwiz::AudioData& Audio() const { return view.audio ? *view.audio : decoded; }
        const float* Data() const { return Audio().samples.data() + first; }
    };
    std::vector<Clip> audio(paths.size());
    // On CPU the extra gather and larger working set cost more than the
    // saved launches. Bound the merged CUDA inputs and framing workspace.
    const bool merge_crops = cap && af::getActiveBackend() == AF_BACKEND_CUDA &&
                             cap <= (int64_t{1} << 22) / count &&
                             (raw || steps(cap) <= (int64_t{1} << 25) / spec.n_fft / count);
    std::vector<int64_t> offsets;
    std::map<std::tuple<int, size_t, int64_t>, std::vector<size_t>> groups;
    const bool cropped = options.clip_mode == "centre" || options.clip_mode == "random";
    // Group only crop requests for identical paths. Keep the original
    // row index for draws, feature packing, augmentation and output.
    std::map<std::filesystem::path, std::vector<size_t>> by_file;
    if (cropped && paths.size() > 1) {
        for (size_t i = 0; i < paths.size(); ++i) by_file[paths[i]].push_back(i);
    }
    const auto request = [&](size_t i) {
        return dsp::training::CropRequest{rate, cap, options.clip_mode == "random" && options.training,
                                          options.round, options.Row(i)};
    };
    const auto prepare = [&](size_t index, const std::vector<size_t>* rows) {
        const auto& path = paths[index];
        const size_t n = rows ? rows->size() : 1;
        if (!cache && n == 1) return;
        const auto row = [&](size_t j) { return rows ? (*rows)[j] : index; };
        std::vector<dsp::training::CropRequest> draws;
        std::vector<size_t> slots;
        if (cropped && n == 1) {
            draws.push_back(request(index));
        } else if (cropped) {
            // Centre crops and repeated random IDs share immutable PCM.
            // Augmentation still runs once per row after transfer.
            std::map<int64_t, size_t> ids;
            slots.reserve(n);
            for (size_t j = 0; j < n; ++j) {
                const auto draw = request(row(j));
                const auto [it, added] = ids.emplace(draw.random ? draw.row : 0, draws.size());
                if (added) draws.push_back(draw);
                slots.push_back(it->second);
            }
        }
        std::vector<AudioClipCache::View> views;
        if (cache) views = cache->Get(path, draws);
        if (views.empty()) {
            if (n == 1) return;
            auto crops = dsp::training::ReadCrops(path, draws);
            views.reserve(crops.size());
            for (auto& [range, data] : crops)
                views.push_back({std::make_shared<cyxwiz::AudioData>(std::move(data)), range});
        }
        for (size_t j = 0; j < n; ++j) audio[row(j)].view = views[n == 1 ? 0 : slots[j]];
    };
    for (size_t index = 0; index < paths.size(); ++index) {
        const auto& path = paths[index];
        auto& clip = audio[index];
        if (!clip.view.audio) prepare(index, by_file.empty() ? nullptr : &by_file.at(path));
        auto range = clip.view.range;
        if (!clip.view.audio) {
            clip.decoded = cropped ? dsp::training::ReadCrop(path, request(index), range)
                                   : cyxwiz::AudioProcessing::ReadAudio(path, 0, cap, rate);
        }
        const auto& data = clip.Audio();
        if (!data.valid || data.samples.empty())
            throw std::invalid_argument("Audio row " + std::to_string(index) + ": " + data.error_message);
        const int hz = data.sample_rate;
        if (auto error = dsp::ValidateResample(hz, rate); !error.empty()) throw std::invalid_argument(error);
        if (data.samples.size() > limit) throw std::overflow_error("Audio input exceeds the device index range");
        if ((!clip.view.audio || range.frames) &&
            std::any_of(data.samples.begin(), data.samples.end(), [](float v) { return !std::isfinite(v); }))
            throw std::invalid_argument("Nonfinite audio in " + data.filepath);
        // A whole cached recording needs a fresh range on every draw.
        // Otherwise the decoder already supplied the selected samples.
        clip.size = data.samples.size();
        if (clip.view.audio && range.frames == 0 && (cropped || cap)) {
            if (cropped) {
                range = request(index).Range(static_cast<int64_t>(clip.size), hz);
                clip.first = static_cast<size_t>(range.first);
                clip.size = static_cast<size_t>(range.count);
            } else {
                clip.size = std::min(clip.size, static_cast<size_t>(dsp::ResampleInputLength(cap, hz, rate)));
            }
        }
        auto samples = dsp::ResampledLength(clip.size, hz, rate);
        if (samples > limit) throw std::overflow_error("Resampled clip exceeds the device index range");
        if (samples <= range.skip) throw std::invalid_argument("Audio window is empty: " + data.filepath);
        samples -= range.skip;
        if (cap) samples = std::min<int64_t>(samples, cap);
        const auto real = steps(std::max<int64_t>(minimum, samples));
        longest = std::max(longest, real);
        if (real < 1 || longest > limit / count / bins || (!raw && real > limit / spec.n_fft))
            throw std::overflow_error("Audio batch exceeds the device index range");
        lengths.push_back(static_cast<int32_t>(real));
        offsets.push_back(range.skip);
        // Full crops at the same rate differ only in their resampler
        // phase/context. Zero-extend that context, then gather the exact
        // window for each column before augmentation or framing.
        const bool full = merge_crops && samples == cap &&
                          clip.size <= static_cast<size_t>((int64_t{1} << 22) / count);
        groups[{hz, full ? 0 : clip.size, full ? 0 : range.skip}].push_back(index);
    }
    af::array output, means, deviations;
    if (options.statistics == "per_bin") {
        means = af::array(bins, options.means.data());
        deviations = af::array(bins, options.deviations.data());
    }
    for (const auto& [source, rows] : groups) {
        const int hz = std::get<0>(source);
        const int64_t skip = offsets[rows.front()];
        size_t size = 0;
        bool varied = false;
        for (size_t i : rows) {
            size = std::max(size, audio[i].size);
            varied |= offsets[i] != skip;
        }
        const auto n = static_cast<dim_t>(rows.size());
        const auto frames = lengths[rows.front()];
        const auto samples = dsp::ResampledLength(size, hz, rate);
        if (size > static_cast<size_t>(limit / n) || samples > limit / n || (!raw && frames > limit / n / spec.n_fft))
            throw std::overflow_error("Audio workspace exceeds the device index range");
        af::array waves;
        if (n == 1) {
            waves = af::array(size, audio[rows.front()].Data());
            audio[rows.front()] = {};
        } else {
            std::vector<float> packed;
            packed.reserve(size * rows.size());
            for (size_t row : rows) {
                auto& clip = audio[row];
                packed.insert(packed.end(), clip.Data(), clip.Data() + clip.size);
                packed.insert(packed.end(), size - clip.size, 0.0f);
                clip = {};
            }
            waves = af::array(size, n, packed.data());
        }
        if (hz != rate) waves = dsp::Resample(waves, hz, rate);
        if (varied) {
            std::vector<int32_t> starts;
            for (dim_t j = 0; j < n; ++j)
                starts.push_back(static_cast<int32_t>(j * samples + offsets[rows[j]]));
            const auto positions = af::range(af::dim4(cap, n), 0, s32) + af::tile(af::array(1, n, starts.data()), cap);
            waves = af::moddims(af::lookup(af::flat(waves), af::flat(positions), 0), cap, n);
        } else if (cap && (skip || samples > cap))
            waves = waves(af::seq(static_cast<double>(skip), static_cast<double>(std::min(samples, skip + cap) - 1)),
                          af::span);
        waves = Augment(waves, options, rows);
        if (extra.preemphasis != 0) waves = dsp::Preemphasis(waves, extra.preemphasis);
        if (waves.dims(0) < minimum)
            waves = af::join(0, waves, af::constant(0, minimum - waves.dims(0), n, f32));
        af::array part = raw ? af::moddims(waves, 1, frames, n) : extra.Compute(waves, spec, feature);
        part = ScaleAndMask(std::move(part), options, rows, means, deviations, base_bins, blocks);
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
