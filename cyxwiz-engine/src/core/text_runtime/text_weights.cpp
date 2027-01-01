#include "core/text_runtime/text_weights.h"

#include "core/formats/cyxmodel_format.h"

#include <cyxwiz/sequential.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <utility>

namespace cyxwiz {
namespace {

std::set<std::string> NamesOf(const TextPlan& plan) {
    std::set<std::string> names;
    for (const TextPlanWeight& weight : plan.weights) names.insert(weight.name);
    return names;
}

// The row of a token that the token table gives zeros for. A table that is
// loaded puts zeros there whatever its file holds, and an output that shares
// the table reads them for that token's score.
void ZeroRow(const TextPlan& plan, const std::string& name, std::vector<uint8_t>& data) {
    const TextPlanOp& table = plan.ops.front();
    if (table.zero_row < 0 || name != table.weight) return;
    const size_t row = table.width * sizeof(float), start = static_cast<size_t>(table.zero_row) * row;
    if (start + row <= data.size()) std::fill_n(data.begin() + static_cast<std::ptrdiff_t>(start), row, uint8_t{0});
}

}  // namespace

TextWeights WeightsOfModel(SequentialModel& model) {
    return [&model](const TextPlan& plan, const TakeTextWeight& take) {
        const std::set<std::string> wanted = NamesOf(plan);
        for (size_t i = 0; i < model.Size(); ++i) {
            Module& layer = *model.GetModule(i);
            if (!layer.HasParameters()) continue;
            // One layer's weights on this side at a time
            for (const auto& [key, weight] : layer.GetParameters()) {
                const std::string name = "layer" + std::to_string(i) + "." + key;
                if (wanted.count(name)) take(name, weight.Shape(), weight.ReadData<float>(), weight.NumElements());
            }
        }
    };
}

uint64_t WeightBytesOf(const SequentialModel& model) {
    try {
        uint64_t numbers = 0;
        for (const TextPlanWeight& weight : MakeTextPlan(model).plan.weights) {
            uint64_t count = 1;
            for (const size_t size : weight.shape) count *= size;
            numbers += count;
        }
        return numbers * sizeof(float);  // as the layers hold them
    } catch (const std::exception& error) {
        spdlog::warn("Text runtime: the memory of the model's own weights is not known: {}", error.what());
        return 0;
    }
}

TextWeights WeightsOfPackage(std::string package) {
    return [package = std::move(package)](const TextPlan& plan, const TakeTextWeight& take) {
        formats::CyxModelFormat format;
        ModelManifest manifest;
        TrainingConfig config;
        WeightsManifest weights;
        std::string graph;
        if (!format.ReadContents(package, manifest, graph, config, weights))
            throw std::runtime_error("The package " + package + " cannot be read again for the text runtime: " + format.GetLastError());
        // A package may hold more than the plan computes with
        const std::set<std::string> wanted = NamesOf(plan);
        std::erase_if(weights.tensors, [&](const TensorMeta& weight) { return !wanted.count(weight.name); });
        const auto give = [&](const TensorMeta& weight, std::vector<uint8_t>&& data) {
            if (weight.dtype != TensorDType::Float32) throw std::runtime_error("The weight \"" + weight.name + "\" is not kept as 32-bit floats.");
            ZeroRow(plan, weight.name, data);
            const std::vector<size_t> shape(weight.shape.begin(), weight.shape.end());
            take(weight.name, shape, reinterpret_cast<const float*>(data.data()), data.size() / sizeof(float));
        };
        if (!format.ReadWeights(package, weights, give)) throw std::runtime_error(format.GetLastError());
    };
}

}  // namespace cyxwiz
