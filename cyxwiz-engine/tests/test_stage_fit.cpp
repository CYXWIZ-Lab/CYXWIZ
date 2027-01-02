// stage_fit.h: where a layer stack may be cut into stages and which parts fit a
// machine, against what a stage is refused for and the estimate of every part
// read by itself.

#include "layer_family_graph_test_util.h"

#include "../src/core/model_builder.h"
#include "../src/core/model_stage.h"
#include "../src/core/stage_fit.h"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace cyxwiz;
using namespace cyxwiz::test::layer_families;

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (condition) return;
    ++failures;
    std::printf("FAIL: %s\n", message.c_str());
}

std::string Text(const ModelStageRange& part) { return "[" + std::to_string(part.first_layer) + ", " + std::to_string(part.end_layer) + ")"; }

auto Figures(const ModelMemoryEstimate& e) {
    return std::tuple(e.available, e.unavailable_reason, e.not_counted, e.parameter_bytes, e.gradient_bytes, e.optimizer_bytes, e.state_bytes,
                      e.activation_bytes, e.backward_bytes, e.optimizer_step_bytes, e.total_bytes, e.checkpoint_bytes, e.host_state_bytes,
                      e.host_state_step_bytes);
}

// A part taken from the whole model's reading has the estimate of the part read by itself.
void CheckParts() {
    size_t compared = 0;
    for (auto [name, config] : LayerFamilies()) {
        if (config.RunsOnGraphRuntime()) continue;
        config.batch_size = 8;
        ModelLayers whole;
        std::string error;
        Check(ReadModelLayers(config, whole, error), name + ": " + error);
        ModelLayers part;
        part.contract = whole.contract;
        for (size_t first = 0; first < config.layers.size(); ++first) {
            for (size_t end = first + 1; end <= config.layers.size(); ++end) {
                const ModelStageRange range{first, end};
                TakeStageLayers(whole, range, part);
                for (const size_t pieces : {1, 4}) {
                    const auto expected = EstimateTrainingMemory(config, &range, pieces);
                    Check(Figures(EstimateTrainingMemory(config, part, pieces)) == Figures(expected),
                          name + " " + Text(range) + ", pieces: " + std::to_string(pieces) + ": the estimate of the part read by itself");
                    compared += expected.available;
                }
            }
        }
    }
    Check(compared > 300, "only " + std::to_string(compared) + " estimates were compared");
    std::printf("  %zu parts have the same estimate both ways\n", compared);
}

void CheckCuts() {
    std::string error;
    size_t cuts_found = 0;
    for (const auto& [name, config] : LayerFamilies()) {
        const auto cuts = StageCutsOf(config, 4, error);
        std::set<size_t> allowed;
        for (const StageCut& cut : cuts) allowed.insert(cut.layer);
        for (size_t layer = 1; layer < config.layers.size(); ++layer) {
            const bool both = ModelStage::StageProblem(config, {0, layer}).empty() && ModelStage::StageProblem(config, {layer, config.layers.size()}).empty();
            Check(both == (allowed.count(layer) == 1), name + ": a cut before layer " + std::to_string(layer) + " is allowed for both its sides, or not given");
        }
        cuts_found += cuts.size();
    }
    Check(cuts_found > 20, "only " + std::to_string(cuts_found) + " cuts were found");

    // A Dropout in a part before the last draws anew when a piece runs forward again.
    auto config = Chain("[16]", {{T::Dense, {{"units", "12"}}}, {T::Dropout, {{"rate", "0.5"}}}, {T::Dense, {{"units", "5"}}}, {T::Dense, {{"units", "2"}}}});
    config.batch_size = 8;
    Check(StageCutsOf(config, 4, error) == std::vector<StageCut>{{1, 12, 4}, {2, 12, 1}, {3, 5, 1}}, "the cuts of a stack with a Dropout");
    Check(StageCutsOf(config, 1, error) == std::vector<StageCut>{{1, 12, 1}, {2, 12, 1}, {3, 5, 1}}, "whole batches asked for");

    error.clear();
    config.grad_clip_norm = 1.0f;
    Check(StageCutsOf(config, 4, error).empty() && error.find("clipping") != std::string::npos, "no cut, and why: " + error);
    error.clear();
    const auto one = Chain("[16]", {{T::Dense, {{"units", "2"}}}});
    Check(StageCutsOf(one, 4, error).empty() && !error.empty(), "one layer has no cut, and the reason is said");
}

// Against every part asked by itself, for a limit at and just under each part's own need.
void CheckFit() {
    auto config = Chain("[64]", {{T::Dense, {{"units", "96"}}}, {T::ReLU, {}}, {T::Dense, {{"units", "512"}}}, {T::Dense, {{"units", "8"}}},
                                 {T::Dense, {{"units", "300"}}}, {T::ReLU, {}}, {T::Dense, {{"units", "2"}}}});
    config.batch_size = 64;
    config.optimizer_type = T::Adam;
    std::string error;
    const auto cuts = StageCutsOf(config, 4, error);
    Check(cuts.size() == config.layers.size() - 1, "every layer of the stack may begin a part: " + error);
    ModelLayers whole;
    Check(ReadModelLayers(config, whole, error), error);
    const size_t layers = config.layers.size();
    for (const size_t pieces : {1, 4}) {
        std::vector<std::vector<uint64_t>> needs(layers, std::vector<uint64_t>(layers + 1));
        std::set<uint64_t> limits{0};
        for (size_t first = 0; first < layers; ++first)
            for (size_t end = first + 1; end <= layers; ++end) {
                const ModelStageRange part{first, end};
                needs[first][end] = EstimateTrainingMemory(config, &part, pieces).total_bytes;
                limits.insert({needs[first][end], needs[first][end] - 1});
            }
        for (const uint64_t limit : limits) {
            const StageFit fit = FindStageFit(config, whole, cuts, pieces, [&](const ModelMemoryEstimate& e) { return e.available && e.total_bytes <= limit; });
            Check(fit.from.size() == layers, "one answer for every layer a part may begin at");
            for (size_t first = 0; first < fit.from.size(); ++first) {
                size_t up_to = first;
                while (up_to + 1 < layers && needs[first][up_to + 1] <= limit) ++up_to;
                Check(fit.from[first] == StageFit::From{up_to, needs[first][layers] <= limit},
                      "parts from layer " + std::to_string(first) + " with a limit of " + std::to_string(limit));
            }
        }
    }
}

// Many layers, as a deep model has them: the search must not keep a job waiting.
void CheckTime() {
    std::vector<std::pair<T, std::map<std::string, std::string>>> layers;
    for (int i = 0; i < 60; ++i) {
        layers.push_back({T::Dense, {{"units", "64"}}});
        layers.push_back({T::ReLU, {}});
    }
    auto config = Chain("[64]", layers);
    config.batch_size = 32;
    std::string error;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto seconds = [](auto from, auto to) { return std::chrono::duration<double>(to - from).count(); };
    const auto start = now();
    const auto cuts = StageCutsOf(config, 4, error);
    const auto cut = now();
    ModelLayers whole;
    Check(ReadModelLayers(config, whole, error), error);
    const auto read = now();
    size_t asked = 0;
    const StageFit fit = FindStageFit(config, whole, cuts, 4, [&](const ModelMemoryEstimate& e) { return ++asked, e.available; });
    const auto found = now();
    Check(fit.from.size() == config.layers.size() && fit.from[0].to_the_end, "everything fits without a limit");
    std::printf("  %zu layers: %.2f s for the cuts, %.2f s to read them, %.2f s for %zu parts\n", config.layers.size(), seconds(start, cut),
                seconds(cut, read), seconds(read, found), asked);
}

}  // namespace

int main() {
    const QuietModelBuildScope quiet;
    spdlog::set_level(spdlog::level::err);
    try {
        CheckParts();
        CheckCuts();
        CheckFit();
        CheckTime();
    } catch (const std::exception& e) {
        std::printf("FAIL: the test threw: %s\n", e.what());
        return 1;
    }
    if (failures > 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("stage fit: every check passed\n");
    return 0;
}
