#pragma once

#include "bindings_audio_recordings.h"
#include "cyxwiz/tensor.h"

#include <arrayfire.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pycyxwiz_bindings::audio_batch {
struct BatchOptions : SourceOptions {
    std::string clip_mode;
    std::vector<int64_t> row_ids;
    bool training = false;
    uint64_t round = 0;
    std::string statistics = "none";
    std::vector<float> means, deviations;
    float gain_probability = 0, gain_min_db = 0, gain_max_db = 0;
    float noise_probability = 0, snr_min_db = 0, snr_max_db = 0;
    float freq_mask_probability = 0, time_mask_probability = 0;
    int freq_masks = 0, freq_mask_bins = 1, time_masks = 0, time_mask_frames = 1;

    int64_t Row(size_t index) const { return row_ids.empty() ? static_cast<int64_t>(index) : row_ids[index]; }
};

inline BatchOptions ReadBatchOptions(py::dict& opts, int cap, size_t count, int rate) {
    BatchOptions o;
    o.Parse(opts, rate);
    o.clip_mode = cap ? "head" : "whole";
    Read(opts, "clip_mode", o.clip_mode);
    const bool supplied_ids = opts.contains("row_ids");
    Read(opts, "row_ids", o.row_ids);
    Read(opts, "training", o.training);
    Read(opts, "draw_round", o.round);
    if (cap ? (o.clip_mode != "head" && o.clip_mode != "centre" && o.clip_mode != "random") : o.clip_mode != "whole")
        throw std::invalid_argument("Use whole with max_samples=0 or head, centre or random with a positive cap");
    if ((supplied_ids && o.row_ids.size() != count) ||
        std::any_of(o.row_ids.begin(), o.row_ids.end(), [](int64_t i) { return i < 0; }))
        throw std::invalid_argument("Provide one nonnegative row ID per recording");
    Read(opts, "statistics", o.statistics);
    Read(opts, "means", o.means);
    Read(opts, "deviations", o.deviations);
    Read(opts, "gain_probability", o.gain_probability);
    Read(opts, "gain_min_db", o.gain_min_db);
    Read(opts, "gain_max_db", o.gain_max_db);
    Read(opts, "noise_probability", o.noise_probability);
    Read(opts, "snr_min_db", o.snr_min_db);
    Read(opts, "snr_max_db", o.snr_max_db);
    Read(opts, "freq_mask_probability", o.freq_mask_probability);
    Read(opts, "freq_masks", o.freq_masks);
    Read(opts, "freq_mask_bins", o.freq_mask_bins);
    Read(opts, "time_mask_probability", o.time_mask_probability);
    Read(opts, "time_masks", o.time_masks);
    Read(opts, "time_mask_frames", o.time_mask_frames);
    for (float p : {o.gain_probability, o.noise_probability, o.freq_mask_probability, o.time_mask_probability,
                    o.recorded_noise_probability, o.room_probability})
        if (!(p >= 0 && p <= 1)) throw std::invalid_argument("Augmentation probability must be in [0, 1]");
    if (o.freq_masks < 0 || o.freq_masks > 10 || o.time_masks < 0 || o.time_masks > 10 ||
        o.freq_mask_bins < 1 || o.time_mask_frames < 1)
        throw std::invalid_argument("Use 0 to 10 masks and positive mask widths");
    using dsp::training::ValidDbFactor;
    if (o.gain_min_db > o.gain_max_db || o.snr_min_db > o.snr_max_db ||
        !ValidDbFactor(o.gain_min_db) || !ValidDbFactor(o.gain_max_db) ||
        !ValidDbFactor(-o.snr_min_db) || !ValidDbFactor(-o.snr_max_db))
        throw std::invalid_argument("Gain and SNR need ordered ranges with normal Float32 multipliers");
    return o;
}

inline void CheckScaling(const BatchOptions& o, bool raw, int bins) {
    if (raw && (o.statistics == "per_bin" || (o.freq_masks && o.freq_mask_probability > 0) ||
                (o.time_masks && o.time_mask_probability > 0)))
        throw std::invalid_argument("Per-bin statistics and masks require audio features");
    if (o.statistics != "same" && o.statistics != "per_bin" &&
        o.statistics != "none" && o.statistics != "per_clip")
        throw std::invalid_argument("Unknown audio normalization");
    const size_t width = o.statistics == "per_bin" ? bins : o.statistics == "same" ? 1 : 0;
    if (o.means.size() != width || o.deviations.size() != width)
        throw std::invalid_argument("Audio statistics do not match the feature width");
    for (size_t b = 0; b < width; ++b)
        if (!std::isfinite(o.means[b]) || !std::isfinite(o.deviations[b]) || o.deviations[b] <= 0)
            throw std::invalid_argument("Expected finite audio means and positive finite deviations");
}

inline af::array Augment(const af::array& waves, const BatchOptions& o, const std::vector<size_t>& rows) {
    const bool sources = o.recorded_noise_probability > 0 || o.room_probability > 0;
    if (!sources && o.gain_probability == 0 && o.noise_probability == 0) return waves;
    std::vector<float> gain, snr;
    std::vector<unsigned long long> keys;
    bool add_noise = false, apply_gain = false;
    for (size_t i : rows) {
        const auto draw = dsp::training::DrawWave(o, dsp::training::Key(o.round, o.Row(i)));
        gain.push_back(draw.gain_db);
        snr.push_back(draw.snr_db);
        keys.push_back(draw.noise_key);
        add_noise |= std::isfinite(draw.snr_db);
        apply_gain |= draw.gain_db != 0;
    }
    const dim_t n = waves.dims(1);
    auto out = apply_gain ? dsp::Gain(waves, af::array(n, gain.data())) : waves;
    af::array lengths;
    if (sources || add_noise) lengths = af::constant(waves.dims(0), n, s32);
    if (sources) out = ApplySources(std::move(out), o, rows, lengths);
    if (add_noise) {
        const auto noise = dsp::CounterNormal(waves.dims(0), af::array(n, keys.data()));
        out = dsp::AddNoise(out, noise, af::array(n, snr.data()), lengths);
    }
    return out;
}

// Each group has exactly its valid frames here. Apply masks at the scaled
// zero point, then scatter into the zero-filled, right-padded batch.
inline af::array ScaleAndMask(af::array part, const BatchOptions& o, const std::vector<size_t>& rows,
                              const af::array& means, const af::array& stds, int base_bins, int blocks) {
    if (o.statistics == "per_clip") {
        const auto over = [&](const af::array& v) {
            return af::tile(v, static_cast<unsigned>(part.dims(0)), static_cast<unsigned>(part.dims(1)));
        };
        const float count = static_cast<float>(part.dims(0) * part.dims(1));
        const auto centered = part - over(af::sum(af::sum(part, 0), 1) / count);
        const auto variance = af::sum(af::sum(centered * centered, 0), 1) / count;
        part = centered / over(af::select(variance > 1e-8f, af::sqrt(variance), 1.0));
    } else if (o.statistics == "same") {
        part = (part - o.means.front()) / o.deviations.front();
    } else if (o.statistics == "per_bin") {
        const auto frames = static_cast<unsigned>(part.dims(1)), clips = static_cast<unsigned>(part.dims(2));
        part = (part - af::tile(means, 1, frames, clips)) / af::tile(stds, 1, frames, clips);
    }
    const auto mask = [&](int axis, float p, int count, int width) {
        if (!count || p == 0) return;
        // Apply each frequency band to the base, delta and acceleration
        // blocks. Appended frame measurements get only the time mask.
        const int copies = axis == 0 ? blocks : 1;
        const int width_per_clip = copies * count;
        if (rows.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() / width_per_clip))
            throw std::overflow_error("Too many mask spans");
        std::vector<int32_t> starts(rows.size() * width_per_clip), ends(starts.size());
        bool any = false;
        dsp::training::Spans spans;
        const int64_t extent = axis == 0 ? base_bins : part.dims(1);
        for (size_t j = 0; j < rows.size(); ++j) {
            spans.clear();
            dsp::training::DrawMasks(dsp::training::Key(o.round, o.Row(rows[j])), axis == 1, p, count,
                                     width, extent, spans);
            for (int block = 0; block < copies; ++block) {
                for (size_t m = 0; m < spans.size(); ++m) {
                    const auto index = j * width_per_clip + block * count + m;
                    starts[index] = static_cast<int32_t>(block * extent + spans[m].first);
                    ends[index] = static_cast<int32_t>(block * extent + spans[m].second);
                    any = true;
                }
            }
        }
        if (any) part = dsp::MaskAlongAxis(part, af::array(width_per_clip, rows.size(), starts.data()),
                                          af::array(width_per_clip, rows.size(), ends.data()), axis);
    };
    mask(0, o.freq_mask_probability, o.freq_masks, o.freq_mask_bins);
    mask(1, o.time_mask_probability, o.time_masks, o.time_mask_frames);
    return part;
}

// Reduce on the active device. Return just two vectors per chunk to the
// caller for a stable count/mean/M2 merge across uneven batches.
inline cyxwiz::Tensor BatchMoments(const cyxwiz::Tensor& data, const std::vector<int32_t>& lengths) {
    const auto& shape = data.Shape();
    if (shape.size() != 3 || data.GetDataType() != cyxwiz::DataType::Float32 ||
        !shape[0] || !shape[1] || !shape[2] || lengths.size() != shape[0] ||
        data.NumElements() > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("Expected Float32 [batch, steps, bins] and one valid length per row");
    double count = 0;
    for (int32_t length : lengths) {
        if (length <= 0 || static_cast<size_t>(length) > shape[1])
            throw std::invalid_argument("Invalid audio length for statistics");
        count += length;
    }
    const auto type = af::isDoubleAvailable(af::getDevice()) ? f64 : f32;
    const auto x = af::moddims(data.GetRowMajorFlatArray(), shape[2], shape[1], shape[0]).as(type);
    const auto ends = af::moddims(af::array(shape[0], lengths.data()), 1, 1, shape[0]);
    const auto bins = static_cast<unsigned>(shape[2]), steps = static_cast<unsigned>(shape[1]);
    const auto valid = af::range(x.dims(), 1, s32) < af::tile(ends, bins, steps);
    const auto mean = af::sum(af::sum(af::select(valid, x, 0.), 2), 1) / count;
    const auto centered = af::select(valid, x - af::tile(mean, 1, steps, static_cast<unsigned>(shape[0])), 0.);
    const auto m2 = af::sum(af::sum(centered * centered, 2), 1);
    return cyxwiz::Tensor::FromRowMajorFlatArray(af::join(0, mean, m2), {2, shape[2]});
}

}  // namespace pycyxwiz_bindings::audio_batch
