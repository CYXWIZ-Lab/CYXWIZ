#include "stage_fit.h"

#include "graph_compiler.h"
#include "model_cut_contract.h"
#include "model_stage.h"

#include <functional>
#include <numeric>

namespace cyxwiz {

std::vector<StageCut> StageCutsOf(const TrainingConfiguration& config, size_t pieces, std::string& error) {
    std::vector<StageCut> cuts;
    std::string first_problem;
    for (size_t layer = 1; layer < config.layers.size(); ++layer) {
        if (const std::string problem = ModelStage::StageProblem(config, {0, layer}); !problem.empty()) {
            if (first_problem.empty()) first_problem = problem;
            continue;
        }
        const std::vector<size_t>& shape = config.layers[layer].input_shape;
        const size_t elements = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
        cuts.push_back({layer, elements, PiecesOfBatch(config, {layer}, pieces).pieces});
    }
    if (cuts.empty()) error = first_problem.empty() ? "a model of one layer cannot be cut" : first_problem;
    return cuts;
}

StageFit FindStageFit(const TrainingConfiguration& config, const ModelLayers& whole, const std::vector<StageCut>& cuts,
                      size_t pieces, const std::function<bool(const ModelMemoryEstimate&)>& fits) {
    ModelLayers part;
    part.contract = whole.contract;
    part.no_contract = whole.no_contract;
    const auto part_fits = [&](size_t first, size_t end) {
        TakeStageLayers(whole, {first, end}, part);
        return fits(EstimateTrainingMemory(config, part, pieces));
    };
    StageFit fit;
    for (size_t start = 0; start <= cuts.size(); ++start) {
        const size_t first = start == 0 ? 0 : cuts[start - 1].layer;
        StageFit::From from{first, part_fits(first, config.layers.size())};
        for (size_t end = start; end < cuts.size() && part_fits(first, cuts[end].layer); ++end) from.up_to = cuts[end].layer;
        fit.from.push_back(from);
    }
    return fit;
}

}  // namespace cyxwiz
