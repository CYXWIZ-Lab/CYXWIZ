#include "pitch_statistics.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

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
