#pragma once

// A supervised model's chains of Dense layers, run fused (TOFIX116 S5 item 3).
//
// Where the registry of record names a provider for DenseMatmul on the
// device (CUDA), a sequential model's training runs each chain of consecutive
// Dense layers and their activations as one fused call of the provider's
// small-network kernels (cyxwiz/fused_mlp.h): one launch forward, one
// backward, in place of several per layer. Elsewhere (the CPU, OpenCL,
// oneAPI) nothing changes: ArrayFire runs every layer, by design.
//
// One plan, read from the compiled layers, serves Compile's report, the run's
// placement plan and the run itself (dense_chain_runner.h builds the fused
// calls from it and checks the model it built against it), so the forecast
// and the run say the same.
//
// A chain:
//  - holds consecutive Dense layers, each with at most one of the fused
//    activations after it (ReLU, Leaky ReLU, ELU, SELU, GELU, Swish, Tanh,
//    Sigmoid; one slope and one alpha per chain); any other layer (Dropout,
//    a normalization, Softmax, ...) ends it;
//  - takes what the provider's contract takes (up to 8 Dense layers, an input
//    up to 1,024 wide, layers up to 512 wide): a layer the provider declines
//    starts a new chain, or runs alone on ArrayFire with the provider's reason;
//  - stays under kDenseChainCeilingWork rows x weights per call: above it the
//    fused kernels measured slower than ArrayFire, so the chain is cut there,
//    and a single layer above it runs on ArrayFire (dense_chain_above_ceiling).
// A branched graph's Dense layers (the graph runtime) run on ArrayFire.
// GUI-free, header-only (the Compile report and the placement plan include it).

#include "dense_activation_configuration_policy.h"
#include "provider_placement.h"

#include <cyxwiz/backend_fallback_reason.h>
#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// The most rows x weights one fused call of a chain takes (the call's rows
// times the sum over its Dense layers of inputs x units). On a GTX 1050 Ti
// the fused kernels' forward and backward were 2x to 3x faster than
// ArrayFire's under 4 million (0.14 ms against 0.28 ms for 784-128-10 at 32
// rows, 3.2 million), 1.2x at 8.7 million, even at 13 million and 0.5x at 17
// million (tests/unit/test_neural_device_resident.cpp, [dense_cost]). The
// chain planner's own ceiling: the provider takes larger calls. The
// reinforcement learning networks keep their own, measured on whole learner
// updates, in the same measure and with the same reason
// (rl::kFusedNetworkLimitWork, rl/learner_networks.h).
inline constexpr uint64_t kDenseChainCeilingWork = 8'000'000;

struct DenseChain {
    // Compiled layer indices (config.layers): the Dense layers and their
    // activations, in order
    std::vector<size_t> layers;
    // The chain as a request: mlp_layers, mlp_widths, mlp_activations,
    // mlp_negative_slope, mlp_elu_alpha (as FusedMlp::DescribeChain reads it
    // from the built model)
    NeuralOpRequest chain;
    size_t rows = 1;              // the rows of one call: the run's batch size
    uint64_t work = 0;            // rows x weights of one call
    bool input_gradient = false;  // layers before it: its backward also returns dX
    // A provider takes every call of the chain: the run fuses it
    bool fused = false;
    std::string provider_id;
    std::shared_ptr<INeuralNetworkProvider> provider;
    // Why it runs on ArrayFire: a BackendFallbackReason name where one
    // exists, and plain words
    std::string reason;
    std::string detail;

    size_t DenseLayers() const { return chain.mlp_layers; }
    // The calls a training step makes: the forward kept for the backward, and
    // the backward with the parameters' gradients (and dX when input_gradient)
    std::vector<FusedMlpCall> Calls() const {
        FusedMlpCall forward;
        forward.networks = {0};
        forward.rows = rows;
        forward.keep = true;
        FusedMlpCall backward = forward;
        backward.op = NeuralOp::MlpBackward;
        backward.keep = false;
        backward.parameter_gradients = true;
        backward.input_gradient = input_gradient;
        return {forward, backward};
    }
};

struct DenseChainPlan {
    // Whether the registry of record names a provider for DenseMatmul on the
    // device: false on the CPU, OpenCL and oneAPI, where nothing is planned
    bool offered = false;
    // Every Dense layer of the model is in one chain (a lone layer is a chain
    // of one); a chain that is not fused says why
    std::vector<DenseChain> chains;

    // The chain compiled layer `index` belongs to, or null
    const DenseChain* ChainOfLayer(size_t index) const {
        for (const auto& c : chains)
            for (size_t l : c.layers)
                if (l == index) return &c;
        return nullptr;
    }
    size_t FusedChains() const {
        size_t n = 0;
        for (const auto& c : chains) n += c.fused ? 1 : 0;
        return n;
    }
};

namespace dense_chain_plan_detail {

inline std::string Grouped(uint64_t value) {
    std::string digits = std::to_string(value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return digits;
}

inline std::optional<NeuralActivation> FusedActivation(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::ReLU: return NeuralActivation::Relu;
        case gui::NodeType::LeakyReLU: return NeuralActivation::LeakyRelu;
        case gui::NodeType::ELU: return NeuralActivation::Elu;
        case gui::NodeType::SELU: return NeuralActivation::Selu;
        case gui::NodeType::GELU: return NeuralActivation::Gelu;
        case gui::NodeType::Swish: return NeuralActivation::Swish;
        case gui::NodeType::Tanh: return NeuralActivation::Tanh;
        case gui::NodeType::Sigmoid: return NeuralActivation::Sigmoid;
        default: return std::nullopt;
    }
}

// One Dense layer of a run of candidates, with the activation after it
struct Item {
    size_t dense = 0;                  // its compiled index
    std::optional<size_t> activation;  // the activation's compiled index
    size_t inputs = 0, units = 0;
    NeuralActivation act = NeuralActivation::None;
    float slope = -1.0f, alpha = -1.0f;  // set for Leaky ReLU / ELU
};

inline std::string LayerName(const TrainingConfiguration& config, size_t index) {
    const auto& layer = config.layers[index];
    return layer.name.empty() ? "layer " + std::to_string(index) : layer.name;
}

// The chain of items [first, end) as a request, its work and its layers
inline DenseChain ChainOf(const std::vector<Item>& items, size_t first, size_t end, size_t rows) {
    DenseChain c;
    c.rows = rows;
    NeuralOpRequest& r = c.chain;
    r.op = NeuralOp::MlpForward;
    r.device_resident = true;
    r.dtype = DataType::Float32;
    r.batch = 1;
    r.mlp_layers = end - first;
    for (size_t i = first; i < end; ++i) {
        const Item& item = items[i];
        const size_t l = i - first;
        r.mlp_widths[l] = item.inputs;
        r.mlp_widths[l + 1] = item.units;
        r.mlp_activations[l] = item.act;
        if (item.act == NeuralActivation::LeakyRelu) r.mlp_negative_slope = item.slope;
        if (item.act == NeuralActivation::Elu) r.mlp_elu_alpha = item.alpha;
        c.work += static_cast<uint64_t>(rows) * item.inputs * item.units;
        c.layers.push_back(item.dense);
        if (item.activation) c.layers.push_back(*item.activation);
    }
    c.input_gradient = items[first].dense > 0;
    return c;
}

// Whether item `next` can join a chain whose last item is `items[end - 1]`
// beginning at `first`: one slope and one alpha per chain
inline bool SameParameters(const std::vector<Item>& items, size_t first, size_t end, const Item& next) {
    for (size_t i = first; i < end; ++i) {
        if (next.act == NeuralActivation::LeakyRelu && items[i].act == NeuralActivation::LeakyRelu &&
            items[i].slope != next.slope)
            return false;
        if (next.act == NeuralActivation::Elu && items[i].act == NeuralActivation::Elu && items[i].alpha != next.alpha)
            return false;
    }
    return true;
}

// Asks the providers for every call of `c` on `target`: fused, or why not
inline void Ask(DenseChain& c, const NeuralDeviceTarget& target) {
    const FusedMlp::Plan plan = FusedMlp::PlanChains({c.chain}, c.Calls(), target, false);
    if (plan.launch == FusedMlp::Plan::Launch::ArrayFire) {
        c.fused = false;
        c.provider_id.clear();
        c.provider.reset();
        c.reason = plan.refusal.reason;
        c.detail = plan.refusal.text;
        return;
    }
    c.fused = true;
    c.provider_id = plan.provider_id;
    c.reason.clear();
    c.detail.clear();
    for (const auto& serving : NeuralProviderRegistry::Instance().ListServing(target))
        if (plan.provider_id == serving->ProviderId()) c.provider = serving;
}

inline void AboveCeiling(DenseChain& c, const TrainingConfiguration& config) {
    c.fused = false;
    c.reason = BackendFallbackReasonName(BackendFallbackReason::DenseChainAboveCeiling);
    c.detail = LayerName(config, c.layers.front()) + " is " + Grouped(c.work) +
               " rows x weights per call, above the " + Grouped(kDenseChainCeilingWork) +
               " under which the fused small-network kernels are faster than ArrayFire";
}

// The chains of one run of candidate items, cut greedily: a chain grows while
// the provider takes it, it has at most kMaxMlpLayers Dense layers and its
// call stays under the ceiling
inline void PlanRun(const TrainingConfiguration& config, const std::vector<Item>& items, size_t rows,
                    const NeuralDeviceTarget& target, std::vector<DenseChain>& chains) {
    size_t first = 0;
    while (first < items.size()) {
        DenseChain chain = ChainOf(items, first, first + 1, rows);
        if (chain.work > kDenseChainCeilingWork) {
            AboveCeiling(chain, config);
            chains.push_back(std::move(chain));
            ++first;
            continue;
        }
        Ask(chain, target);
        if (!chain.fused) {  // the provider declines the layer itself
            chains.push_back(std::move(chain));
            ++first;
            continue;
        }
        size_t end = first + 1;
        while (end < items.size() && end - first < NeuralOpRequest::kMaxMlpLayers &&
               SameParameters(items, first, end, items[end])) {
            DenseChain longer = ChainOf(items, first, end + 1, rows);
            if (longer.work > kDenseChainCeilingWork) break;
            Ask(longer, target);
            if (!longer.fused) break;
            chain = std::move(longer);
            ++end;
        }
        chains.push_back(std::move(chain));
        first = end;
    }
}

}  // namespace dense_chain_plan_detail

// The chains of `config`'s model on `target` (the run's bound device; the
// active route's device for Compile's report), for calls of the run's batch
// size. Nothing is planned where the registry of record names no provider
// for DenseMatmul on the device.
inline DenseChainPlan PlanDenseChains(const TrainingConfiguration& config, const NeuralDeviceTarget& target) {
    using namespace dense_chain_plan_detail;
    DenseChainPlan plan;
    const DeclaredComputePath* declared = FindDeclaredComputePath(GpuOperationFamily::DenseMatmul, target.platform);
    plan.offered = declared && ComputePathRunsOnProvider(*declared);
    if (!plan.offered) return plan;
    const size_t rows = static_cast<size_t>(std::max(1, config.batch_size));

    // A branched graph runs on the graph runtime, layer by layer
    if (!config.graph_op_node_ids.empty() || !config.multi_input_layer_node_ids.empty()) {
        for (size_t i = 0; i < config.layers.size(); ++i) {
            if (config.layers[i].type != gui::NodeType::Dense) continue;
            DenseChain c;
            c.rows = rows;
            c.layers = {i};
            c.detail = "a branched graph's Dense layers run layer by layer on ArrayFire";
            plan.chains.push_back(std::move(c));
        }
        return plan;
    }

    std::vector<Item> run;
    const auto flush = [&]() {
        PlanRun(config, run, rows, target, plan.chains);
        run.clear();
    };
    std::optional<size_t> width;  // the running feature width, where known
    if (config.input_size > 0) width = config.input_size;
    for (size_t i = 0; i < config.layers.size(); ++i) {
        const CompiledLayer& layer = config.layers[i];
        DenseActivationConfiguration resolved;
        const bool valid = !ResolveDenseActivationConfiguration(layer.type, layer.parameters, resolved, layer.units,
                                                                layer.negative_slope, layer.alpha);
        if (layer.type == gui::NodeType::Dense) {
            std::optional<size_t> inputs;
            if (layer.input_shape.size() == 1) inputs = layer.input_shape[0];
            else if (layer.input_shape.empty()) inputs = width;
            if (!valid || !inputs || *inputs == 0) {
                // Over a sequence or an image (more than one axis per row), or
                // of a width not known before the run: layer by layer
                flush();
                DenseChain c;
                c.rows = rows;
                c.layers = {i};
                c.detail = "the Dense layer's input is not one row of features per sample";
                plan.chains.push_back(std::move(c));
                width = layer.output_shape.size() == 1 ? std::optional<size_t>(layer.output_shape[0]) : std::nullopt;
                continue;
            }
            Item item;
            item.dense = i;
            item.inputs = *inputs;
            item.units = resolved.dense_units;
            run.push_back(item);
            width = item.units;
            continue;
        }
        const auto act = FusedActivation(layer.type);
        if (act && valid && !run.empty() && !run.back().activation && run.back().dense + 1 == i) {
            Item& item = run.back();
            item.activation = i;
            item.act = *act;
            if (*act == NeuralActivation::LeakyRelu) item.slope = resolved.negative_slope;
            if (*act == NeuralActivation::Elu) item.alpha = resolved.elu_alpha;
            continue;
        }
        flush();  // any other layer ends the chain
        if (layer.output_shape.size() == 1) width = layer.output_shape[0];
        else if (!layer.output_shape.empty()) width.reset();
        else if (!(IsExecutableActivationNode(layer.type) || layer.type == gui::NodeType::Dropout)) width.reset();
    }
    flush();
    return plan;
}

// "Dense layers dense_1, dense_2 and their activations" for a chain
inline std::string DenseChainNames(const TrainingConfiguration& config, const DenseChain& chain) {
    std::string names;
    for (size_t l : chain.layers) {
        if (l >= config.layers.size()) continue;
        names += (names.empty() ? "" : ", ") + dense_chain_plan_detail::LayerName(config, l);
    }
    return names;
}

// Stamps the placement entry of compiled layer `index` with its chain's path
// (family DenseMatmul): the provider for a layer of a fused chain (its
// activations included), ArrayFire with why for a Dense layer of a chain
// that is not fused. Returns the fused chain the layer is in, else null; an
// activation outside a fused chain keeps its own family.
inline const DenseChain* StampDenseChainPath(BackendPlacementEntry& placement, const TrainingConfiguration& config,
                                             const DenseChainPlan& plan, size_t index, DeviceType requested) {
    if (!plan.offered || index >= config.layers.size()) return nullptr;
    const DenseChain* chain = plan.ChainOfLayer(index);
    if (!chain) return nullptr;
    if (chain->fused) {
        StampComputePath(placement, GpuOperationFamily::DenseMatmul, requested, chain->provider_id);
        placement.explanation += " Runs with " + DenseChainNames(config, *chain) + " as one fused call of " +
                                 ComputeProviderDisplayName(chain->provider_id) + " (" + chain->provider_id +
                                 ") forward and one backward, in training.";
        return chain;
    }
    if (config.layers[index].type != gui::NodeType::Dense) return nullptr;
    StampComputePath(placement, GpuOperationFamily::DenseMatmul, requested, "arrayfire", chain->reason, chain->detail);
    if (!chain->detail.empty()) placement.explanation += " On ArrayFire: " + chain->detail + ".";
    return nullptr;
}

}  // namespace cyxwiz
