#include "fitted_step.h"

#include <nlohmann/json.hpp>

#include <stdexcept>

namespace cyxwiz {

nlohmann::json FittedStepsToJson(const std::vector<FittedStep>& steps) {
    nlohmann::json out = nlohmann::json::array();
    for (const auto& step : steps) {
        nlohmann::json item = {{"kind", step.kind}, {"node", step.node}, {"fitted_on", step.fitted_on}, {"state", step.state}};
        if (!step.text.empty()) item["text"] = step.text;
        out.push_back(std::move(item));
    }
    return out;
}

std::vector<FittedStep> FittedStepsFromJson(const nlohmann::json& j) {
    std::vector<FittedStep> steps;
    for (const auto& item : j) {
        FittedStep step;
        step.kind = item.at("kind").get<std::string>();
        step.node = item.at("node").get<std::string>();
        step.fitted_on = item.at("fitted_on").get<size_t>();
        step.state = item.at("state").get<std::map<std::string, std::vector<double>>>();
        if (item.contains("text")) step.text = item.at("text").get<std::map<std::string, std::vector<std::string>>>();
        steps.push_back(std::move(step));
    }
    return steps;
}

const FittedStep* FindFittedStep(const std::vector<FittedStep>& steps, std::string_view kind,
                                 std::optional<std::string_view> of) {
    for (const auto& step : steps)
        if (step.kind == kind && (!of || step.node == *of)) return &step;
    return nullptr;
}

FittedStep AudioBinStatisticsStep(const AudioBinStatistics& statistics, const std::string& node, size_t clips) {
    FittedStep step;
    step.kind = kAudioBinStatistics;
    step.node = node;
    step.fitted_on = clips;
    step.state = {{"mean", statistics.mean},
                  {"std", statistics.std},
                  {"frames", {static_cast<double>(statistics.frames)}}};
    return step;
}

AudioBinStatistics AudioBinStatisticsOf(const FittedStep& step) {
    AudioBinStatistics statistics;
    const auto value = [&](const char* name) {
        const auto found = step.state.find(name);
        if (found == step.state.end()) throw std::runtime_error(std::string("the per-bin statistics have no ") + name);
        return found->second;
    };
    statistics.mean = value("mean");
    statistics.std = value("std");
    const auto frames = value("frames");
    statistics.frames = frames.empty() ? 0 : static_cast<size_t>(frames.front());
    if (statistics.mean.empty() || statistics.mean.size() != statistics.std.size())
        throw std::runtime_error("the per-bin statistics hold " + std::to_string(statistics.mean.size()) + " means and " +
                                 std::to_string(statistics.std.size()) + " standard deviations");
    for (const double s : statistics.std)
        if (!(s > 0.0)) throw std::runtime_error("a per-bin standard deviation is not above 0");
    return statistics;
}

}  // namespace cyxwiz
