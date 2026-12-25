#include "pitch_statistics.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "prepared_audio_reader.h"

#include <cyxwiz/device_memory.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

constexpr size_t kChunkClips = 64;
// A std of ln Hz under this (0.002 semitones) is the measurement's rounding on
// a pitch that never changes: dividing by it would make a signal of it.
constexpr double kSteady = 1e-4;

// Voiced frames, their mean and their sum of squared deviations, joined with
// another part's (Chan's pairwise combination).
struct Moments {
    double count = 0.0, mean = 0.0, squares = 0.0;

    void Add(double n, double m, double s) {
        if (n <= 0.0) return;
        const double total = count + n, delta = m - mean;
        mean += delta * n / total;
        squares += s + delta * delta * count * n / total;
        count = total;
    }
    PitchStatistics::Part Result() const {
        PitchStatistics::Part part;
        if (count <= 0.0) return part;
        const double deviation = std::sqrt(squares / count);
        part.mean = mean;
        part.std = deviation > kSteady ? deviation : 1.0;
        part.frames = static_cast<size_t>(count);
        return part;
    }
};

std::string Hz(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", value);
    return text;
}

}  // namespace

PitchStatistics FitPitchStatistics(PreparedAudioReader& reader, const std::vector<size_t>& train,
                                   const std::vector<int32_t>& speaker, size_t speakers,
                                   const std::function<bool()>& stopped) {
    if (speakers > 0 && speaker.size() != train.size())
        throw std::invalid_argument("the pitch statistics need one speaker for each Train recording");
    reader.PrepareData(stopped);
    const af::dtype type = af::isDoubleAvailable(af::getDevice()) ? f64 : f32;
    Moments whole;
    std::vector<Moments> each(speakers);
    double frames = 0.0;
    for (size_t first = 0; first < train.size(); first += kChunkClips) {
        if (stopped && stopped()) throw std::runtime_error("stopped while the pitch statistics were being fitted");
        const size_t n = std::min(kChunkClips, train.size() - first);
        std::vector<int32_t> own_frames;
        const af::array hz = reader.ClipFeatures(train.data() + first, n, false, 0, own_frames);
        for (const int32_t f : own_frames) frames += f;
        const af::array voiced = hz > 0.0f, one = voiced.as(type);
        const af::array logs = af::log(af::select(voiced, hz, 1.0).as(type));  // 0 where unvoiced
        const af::array count = af::sum(one, 1);
        const af::array mean = af::sum(logs, 1) / af::select(count > 0.0, count, 1.0);
        const af::array centred = (logs - af::tile(mean, 1, static_cast<unsigned>(hz.dims(1)))) * one;
        // Each clip's three numbers; the clips are joined by speaker here.
        std::vector<float> moments(3 * n);
        MaterializeArrayFireToHost(af::join(0, count, mean, af::sum(centred * centred, 1)).as(f32), moments.data(),
                                   ArrayFireHostSyncCategory::MetricScalarReadback, "FitPitchStatistics",
                                   "arrayfire_aggregate_vector", "bounded_metric_readback",
                                   "voiced frames, mean and squared deviations of each Train clip's pitch");
        for (size_t c = 0; c < n; ++c) {
            const float* m = moments.data() + 3 * c;
            whole.Add(m[0], m[1], m[2]);
            if (speakers == 0) continue;
            const int32_t id = speaker[first + c];
            if (id >= 0 && static_cast<size_t>(id) < speakers) each[static_cast<size_t>(id)].Add(m[0], m[1], m[2]);
        }
        BoundKeptDeviceMemory();  // each chunk is as wide as its longest recording
    }
    if (whole.count <= 0.0) {
        const audio::PitchSpec& spec = reader.Preprocessing().pitch.value().spec;
        throw std::runtime_error("No Train recording has a voiced frame between " + Hz(spec.f_min) + " and " +
                                 Hz(spec.f_max) + " Hz: check the pitch range.");
    }
    PitchStatistics statistics;
    statistics.whole = whole.Result();
    for (const Moments& moments : each) statistics.speakers.push_back(moments.Result());
    spdlog::info("Pitch: {:.0f} % of the {} frames of {} Train recordings are voiced, around {:.0f} Hz",
                 100.0 * whole.count / frames, static_cast<size_t>(frames), train.size(), std::exp(statistics.whole.mean));
    return statistics;
}

af::array NormalizePitch(const af::array& hz, const std::vector<PitchStatistics::Part>& scale, af::array& voiced) {
    const auto clips = static_cast<dim_t>(scale.size());
    if (hz.dims(0) != 1 || hz.dims(2) != clips)
        throw std::invalid_argument("the pitch must be (1, frames, clips), with one scale for each clip");
    std::vector<float> mean, std_dev;
    for (const PitchStatistics::Part& part : scale) {
        mean.push_back(static_cast<float>(part.mean));
        std_dev.push_back(static_cast<float>(part.std));
    }
    const auto over = [&](const std::vector<float>& values) {
        return af::tile(af::array(1, 1, clips, values.data()), 1, static_cast<unsigned>(hz.dims(1)));
    };
    const af::array has = hz > 0.0f;
    voiced = has.as(f32);
    return af::select(has, (af::log(af::select(has, hz, 1.0)) - over(mean)) / over(std_dev), 0.0);
}

FittedStep PitchStatisticsStep(const PitchStatistics& statistics, const std::string& node, size_t clips) {
    FittedStep step;
    step.kind = kAudioPitchStatistics;
    step.node = node;
    step.fitted_on = clips;
    step.state = {{"mean", {statistics.whole.mean}},
                  {"std", {statistics.whole.std}},
                  {"frames", {static_cast<double>(statistics.whole.frames)}}};
    if (statistics.speakers.empty()) return step;
    std::vector<double> mean, std_dev, frames;
    for (const PitchStatistics::Part& part : statistics.speakers) {
        mean.push_back(part.mean);
        std_dev.push_back(part.std);
        frames.push_back(static_cast<double>(part.frames));
    }
    step.state["speaker_mean"] = std::move(mean);
    step.state["speaker_std"] = std::move(std_dev);
    step.state["speaker_frames"] = std::move(frames);
    return step;
}

PitchStatistics PitchStatisticsOf(const FittedStep& step) {
    const auto parts = [&](const std::string& prefix) {
        const auto values = [&](const char* name) -> const std::vector<double>& {
            const auto found = step.state.find(prefix + name);
            if (found == step.state.end()) throw std::runtime_error("the pitch statistics have no " + prefix + name);
            return found->second;
        };
        const auto &mean = values("mean"), &std_dev = values("std"), &frames = values("frames");
        if (mean.empty() || mean.size() != std_dev.size() || mean.size() != frames.size())
            throw std::runtime_error("the pitch statistics hold " + std::to_string(mean.size()) + " means, " +
                                     std::to_string(std_dev.size()) + " standard deviations and " +
                                     std::to_string(frames.size()) + " frame counts");
        std::vector<PitchStatistics::Part> out;
        for (size_t i = 0; i < mean.size(); ++i) {
            if (!std::isfinite(mean[i]) || !(std_dev[i] > 0.0) || !(frames[i] >= 0.0))
                throw std::runtime_error("the pitch statistics hold a value that is not one");
            out.push_back({mean[i], std_dev[i], static_cast<size_t>(frames[i])});
        }
        return out;
    };
    PitchStatistics statistics;
    statistics.whole = parts("").front();
    if (step.state.count("speaker_mean")) statistics.speakers = parts("speaker_");
    return statistics;
}

}  // namespace cyxwiz
