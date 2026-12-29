// A supervised model's chains of Dense layers, fused on CUDA (the NVIDIA
// provider's small-network kernels) and on ArrayFire elsewhere.
//
// Everywhere (plan level, no GPU needed; a stub takes the provider's place
// when none serves CUDA here):
//  - the chain planner (dense_chain_plan.h): chains of up to 8 Dense layers
//    and their fused activations, cut at any other layer, at a slope or
//    alpha that differs, where the provider declines a layer and at the
//    fused kernels' size limit (the 8,000,000 rows x weights reference figure,
//    or Verify's measure of the GPU, said as such); a branched graph and a
//    Dense layer over a sequence are not fused; nothing is planned on the CPU;
//  - the placement plan and Compile's forecast stamp the same chains
//    (family dense_matmul, an experimental path: Strict + path starts above
//    the ceiling, the record says why);
//  - the runner on the run's device: what stands aside (a layer observer,
//    the model's forward observer, evaluation, a batch it does not take),
//    and a provider that fails (latched for the run: the layers give the
//    model's own result; under Strict the run stops).
// Where a provider serves the run's device (CUDA):
//  - the runner's forward, dX and every layer's gradients against the
//    model's layers, with two chains around a layer that is not fused, and
//    the per-layer trace's one event per fused span;
//  - a whole run fused against providers off: the loss curves, the record,
//    and evaluation of the trained parameters in a model built anew.

#include "../../cyxwiz-backend/src/algorithms/providers/neural_mlp_contract.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/compute_path_part.h"
#include "../src/core/compute_path_record.h"
#include "../src/core/dense_chain_plan.h"
#include "../src/core/dense_chain_runner.h"
#include "../src/core/executable_model.h"
#include "../src/core/execution_placement_plan.h"
#include "../src/core/model_builder.h"
#include "../src/core/training_executor.h"
#include "../src/core/debug_run_paths.h"
#include "oracle/oracle_test.h"
#include "route_qualification_test_fixture.h"
#include "support/test_device_switch.h"

#include <cyxwiz/debug_hooks.h>
#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

using cyxwiz::DeviceType;
using cyxwiz::NeuralOp;

// ---------------------------------------------------------------- stubs

// Takes the fused MLP ops on its platform by the providers' own contract
// (neural_mlp_contract.h); runs nothing (a call fails: the caller's ArrayFire
// path, or under Strict the run's stop)
class ContractStub final : public cyxwiz::INeuralNetworkProvider {
public:
    ContractStub(const char* id, DeviceType platform) : id_(id), platform_(platform) {}
    const char* ProviderId() const override { return id_; }
    DeviceType Platform() const override { return platform_; }
    std::string Version() const override { return std::string(id_) + " 0.0.1"; }
    cyxwiz::NeuralCapability QueryCapability(const cyxwiz::NeuralOpRequest& request) const override {
        cyxwiz::NeuralCapability capability;
        if (request.op != NeuralOp::MlpForward && request.op != NeuralOp::MlpBackward) {
            capability.detail = "the stub takes the fused MLP ops only";
            return capability;
        }
        const std::string error = cyxwiz::mlp_contract::Error(request);
        if (!error.empty()) {
            capability.reason = cyxwiz::BackendFallbackReason::NvidiaProviderUnsupportedContract;
            capability.detail = error;
            return capability;
        }
        capability.supported = true;
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(const cyxwiz::NeuralOpRequest&) const override { return {}; }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest&, cyxwiz::NeuralOpBuffers&) override {
        cyxwiz::NeuralOpStatus status;
        status.detail = "the stub runs nothing";
        return status;
    }

private:
    const char* id_;
    DeviceType platform_;
};

// Registered for the scope; unregistered after
struct ScopedStub {
    std::string id;
    ScopedStub(const char* provider_id, DeviceType platform) : id(provider_id) {
        cyxwiz::NeuralProviderRegistry::Instance().Register(std::make_shared<ContractStub>(provider_id, platform));
    }
    ~ScopedStub() { cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting(id); }
};

// ---------------------------------------------------------------- configs

cyxwiz::CompiledLayer Dense(int units) {
    cyxwiz::CompiledLayer layer;
    layer.type = gui::NodeType::Dense;
    layer.units = units;
    layer.parameters["units"] = std::to_string(units);
    return layer;
}

cyxwiz::CompiledLayer Layer(gui::NodeType type) {
    cyxwiz::CompiledLayer layer;
    layer.type = type;
    return layer;
}

cyxwiz::CompiledLayer Leaky(float slope) {
    cyxwiz::CompiledLayer layer = Layer(gui::NodeType::LeakyReLU);
    layer.negative_slope = slope;
    layer.parameters["negative_slope"] = std::to_string(slope);
    return layer;
}

// Names each layer "<type><index>" and its node id, as the compiler does
cyxwiz::TrainingConfiguration Config(size_t inputs, int batch, std::vector<cyxwiz::CompiledLayer> layers,
                                     size_t outputs = 0) {
    cyxwiz::TrainingConfiguration config;
    config.input_size = inputs;
    config.input_shape = {inputs};
    config.batch_size = batch;
    config.output_size = outputs;
    for (size_t i = 0; i < layers.size(); ++i) {
        layers[i].node_id = 100 + static_cast<int>(i);
        layers[i].name = "L" + std::to_string(i);
    }
    config.layers = std::move(layers);
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.05f;
    return config;
}

std::string Describe(const cyxwiz::DenseChainPlan& plan) {
    std::string text;
    for (const auto& c : plan.chains) {
        text += "[";
        for (size_t l : c.layers) text += std::to_string(l) + " ";
        text += c.fused ? "fused " + c.provider_id : "arrayfire " + c.reason + ": " + c.detail;
        text += "] ";
    }
    return text;
}

// ---------------------------------------------------------------- planning

void TestPlanning(const cyxwiz::NeuralDeviceTarget& cuda) {
    using gui::NodeType;
    // Nothing on the CPU: the registry names no provider for Dense layers there
    {
        const auto config = Config(784, 32, {Dense(128), Layer(NodeType::ReLU), Dense(10)});
        const auto plan = cyxwiz::PlanDenseChains(config, {DeviceType::CPU, 0});
        Check(!plan.offered && plan.chains.empty(), "nothing is planned on the CPU");
        const auto opencl = cyxwiz::PlanDenseChains(config, {DeviceType::OPENCL, 0});
        Check(!opencl.offered && opencl.chains.empty(), "nothing is planned on OpenCL (ArrayFire by design)");
    }
    // One chain: 784-128 ReLU-10 at 32 rows (3.2 million rows x weights)
    {
        const auto config = Config(784, 32, {Dense(128), Layer(NodeType::ReLU), Dense(10)});
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(plan.offered && plan.chains.size() == 1 && plan.chains[0].fused &&
                  plan.chains[0].layers == std::vector<size_t>{0, 1, 2} && plan.chains[0].DenseLayers() == 2 &&
                  !plan.chains[0].input_gradient && plan.chains[0].rows == 32 &&
                  plan.chains[0].work == 32u * (784u * 128u + 128u * 10u),
              "784-128-10: one fused chain of two Dense layers and the ReLU: " + Describe(plan));
    }
    // Any other layer ends a chain; the second chain sends dX back
    {
        const auto config = Config(20, 16, {Dense(64), Layer(NodeType::ReLU), Layer(NodeType::Dropout), Dense(10)});
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(plan.chains.size() == 2 && plan.chains[0].fused && plan.chains[1].fused &&
                  plan.chains[0].layers == std::vector<size_t>{0, 1} &&
                  plan.chains[1].layers == std::vector<size_t>{3} && !plan.chains[0].input_gradient &&
                  plan.chains[1].input_gradient && plan.chains[1].chain.mlp_widths[0] == 64,
              "Dropout splits the chain: " + Describe(plan));
    }
    // Every fused activation; a Mish ends the chain
    {
        const NodeType fused[] = {NodeType::ReLU, NodeType::LeakyReLU, NodeType::ELU, NodeType::SELU,
                                  NodeType::GELU, NodeType::Swish, NodeType::Tanh, NodeType::Sigmoid};
        for (const NodeType act : fused) {
            const auto config = Config(16, 8, {Dense(32), Layer(act), Dense(4), Layer(act)});
            const auto plan = cyxwiz::PlanDenseChains(config, cuda);
            Check(plan.chains.size() == 1 && plan.chains[0].fused && plan.chains[0].layers.size() == 4,
                  std::string("an activation of type ") + std::to_string(static_cast<int>(act)) +
                      " is fused, also after the last layer: " + Describe(plan));
        }
        const auto config = Config(16, 8, {Dense(32), Layer(NodeType::Mish), Dense(4)});
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(plan.chains.size() == 2 && plan.chains[0].layers == std::vector<size_t>{0} &&
                  plan.chains[1].layers == std::vector<size_t>{2},
              "Mish is not fused: it ends the chain: " + Describe(plan));
    }
    // The fused kernels always add a bias: a layer without one ends the chain
    {
        auto unbiased = Dense(32);
        unbiased.parameters["use_bias"] = "false";
        const auto config = Config(16, 8, {Dense(32), Layer(NodeType::ReLU), unbiased, Layer(NodeType::ReLU), Dense(4)});
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(plan.chains.size() == 3 && plan.chains[0].fused && !plan.chains[1].fused && plan.chains[2].fused &&
                  plan.chains[1].layers == std::vector<size_t>{2} &&
                  plan.chains[1].detail.find("Bias") != std::string::npos,
              "a Dense layer without Bias runs on ArrayFire and says why: " + Describe(plan));
    }
    // One slope per chain
    {
        const auto config = Config(16, 8, {Dense(32), Leaky(0.1f), Dense(32), Leaky(0.2f), Dense(4)});
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(plan.chains.size() == 2 && plan.chains[0].layers == std::vector<size_t>{0, 1} &&
                  plan.chains[1].layers == std::vector<size_t>{2, 3, 4} &&
                  plan.chains[1].chain.mlp_negative_slope == 0.2f,
              "a second slope starts a new chain: " + Describe(plan));
    }
    // At most 8 Dense layers per chain
    {
        std::vector<cyxwiz::CompiledLayer> layers;
        for (int i = 0; i < 9; ++i) {
            layers.push_back(Dense(16));
            layers.push_back(Layer(NodeType::Tanh));
        }
        const auto plan = cyxwiz::PlanDenseChains(Config(16, 8, layers), cuda);
        Check(plan.chains.size() == 2 && plan.chains[0].DenseLayers() == 8 && plan.chains[1].DenseLayers() == 1 &&
                  plan.chains[0].fused && plan.chains[1].fused,
              "nine Dense layers: chains of 8 and 1: " + Describe(plan));
    }
    // The ceiling: 784-256 at 32 rows is 6.4 million, the next 256-256 would
    // make it 8.5: two chains. 784-128 at 128 rows is 12.8 million: alone on ArrayFire.
    {
        const auto config =
            Config(784, 32, {Dense(256), Layer(NodeType::ReLU), Dense(256), Layer(NodeType::ReLU), Dense(10)});
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(plan.chains.size() == 2 && plan.chains[0].layers == std::vector<size_t>{0, 1} &&
                  plan.chains[1].layers == std::vector<size_t>{2, 3, 4} && plan.chains[0].fused &&
                  plan.chains[1].fused && plan.chains[0].work <= cyxwiz::kSupervisedChainReferenceWork,
              "the ceiling cuts the chain: " + Describe(plan));
        const auto big = cyxwiz::PlanDenseChains(Config(784, 128, {Dense(128), Layer(NodeType::ReLU), Dense(10)}), cuda);
        Check(big.chains.size() == 2 && !big.chains[0].fused &&
                  big.chains[0].reason == "dense_chain_above_ceiling" &&
                  big.chains[0].detail.find("12,845,056 rows x weights") != std::string::npos &&
                  big.chains[1].fused && big.chains[1].layers == std::vector<size_t>{2},
              "a layer above the ceiling runs alone on ArrayFire, with why: " + Describe(big));
    }
    // The limit is the lookup's (fused_work_limit.h): the reference figure,
    // said as such, until Verify measured the GPU; then the measure times the
    // supervised chains' factor, said with the GPU and the day
    {
        const auto config = Config(784, 128, {Dense(128), Layer(NodeType::ReLU), Dense(10)});  // 12,845,056
        const auto reference = cyxwiz::PlanDenseChains(config, cuda);
        Check(!reference.chains.empty() && !reference.chains[0].fused &&
                  reference.chains[0].detail ==
                      "L0 is 12,845,056 rows x weights per call. The fused small-network kernels are faster up to "
                      "8,000,000 rows x weights (a reference figure from a GTX 1050 Ti; Verify measures your GPU)",
              "the reference figure's words: " + Describe(reference));
        struct Restore {
            ~Restore() { cyxwiz::SetMeasuredFusedSpeeds({}); }
        } restore;
        // A faster GPU's measure: the chain is under it, fused whole
        const auto measure = [](double limit) {
            return static_cast<std::uint64_t>(limit / cyxwiz::kSupervisedChainSpeedFactor);
        };
        cyxwiz::SetMeasuredFusedSpeeds({{cuda, measure(14e6), "NVIDIA GeForce Test GPU", "2026-12-11"}});
        const auto faster = cyxwiz::PlanDenseChains(config, cuda);
        Check(faster.chains.size() == 1 && faster.chains[0].fused,
              "under a faster GPU's measured limit the chain is fused whole: " + Describe(faster));
        // A slower GPU's: the first layer alone on ArrayFire, in the measure's words
        cyxwiz::SetMeasuredFusedSpeeds({{cuda, measure(4e6), "NVIDIA GeForce Test GPU", "2026-12-11"}});
        const auto slower = cyxwiz::PlanDenseChains(config, cuda);
        const cyxwiz::FusedWorkLimit limit =
            cyxwiz::FusedWorkLimitFor(cuda, cyxwiz::FusedWorkConsumer::SupervisedChains);
        Check(limit.measured && !slower.chains.empty() && !slower.chains[0].fused &&
                  slower.chains[0].reason == "dense_chain_above_ceiling" &&
                  slower.chains[0].detail == "L0 is 12,845,056 rows x weights per call. On NVIDIA GeForce Test GPU, "
                                             "the fused small-network kernels are faster up to " +
                                                 cyxwiz::GroupedWork(limit.work) +
                                                 " rows x weights (measured by Verify on 2026-12-11)",
              "a slower GPU's measured limit, in its words: " + Describe(slower));
        // Another device keeps the reference figure
        const cyxwiz::NeuralDeviceTarget second{cuda.platform, cuda.device_id + 1};
        Check(!cyxwiz::FusedWorkLimitFor(second, cyxwiz::FusedWorkConsumer::SupervisedChains).measured,
              "another GPU keeps the reference figure");
    }
    // What the provider declines: a layer wider than 512 runs alone on ArrayFire
    {
        const auto plan = cyxwiz::PlanDenseChains(Config(32, 8, {Dense(600), Layer(NodeType::ReLU), Dense(10)}), cuda);
        Check(plan.chains.size() == 2 && !plan.chains[0].fused && !plan.chains[0].reason.empty() &&
                  !plan.chains[0].detail.empty() && plan.chains[1].fused,
              "a 600-wide layer is declined by the provider, the next one fused: " + Describe(plan));
    }
    // A Dense layer over a sequence, and a branched graph: layer by layer
    {
        auto config = Config(8, 4, {Dense(16), Layer(NodeType::ReLU), Dense(4)});
        config.layers[0].input_shape = {10, 8};
        config.layers[0].output_shape = {10, 16};
        const auto plan = cyxwiz::PlanDenseChains(config, cuda);
        Check(!plan.chains.empty() && !plan.chains[0].fused && plan.chains[0].layers == std::vector<size_t>{0} &&
                  plan.chains[0].detail.find("not one row of features") != std::string::npos,
              "a Dense layer over a sequence is not fused: " + Describe(plan));
        auto graph = Config(8, 4, {Dense(16), Layer(NodeType::ReLU), Dense(4)});
        graph.graph_op_node_ids = {900};
        const auto graph_plan = cyxwiz::PlanDenseChains(graph, cuda);
        Check(graph_plan.chains.size() == 2 && graph_plan.FusedChains() == 0 &&
                  graph_plan.chains[0].detail.find("branched graph") != std::string::npos,
              "a branched graph's Dense layers are not fused: " + Describe(graph_plan));
    }
}

// ---------------------------------------------------------------- placement

cyxwiz::ExecutionDeviceContext CudaContext(cyxwiz::ExecutionPolicy policy) {
    cyxwiz::ExecutionDeviceContext context;
    context.requested_backend = "arrayfire_cuda";
    context.effective_backend = "arrayfire_cuda";
    context.device_name = "Contract CUDA";
    context.physical_fingerprint = "pci:test:0000:01:00.0";
    context.valid = true;
    context.execution_policy = policy;
    return context;
}

const cyxwiz::BackendPlacementEntry* Entry(const cyxwiz::ExecutionPlacementPlan& plan, int node_id) {
    for (const auto& entry : plan.entries)
        if (entry.node_id == node_id) return &entry;
    return nullptr;
}

void TestPlacement() {
    using gui::NodeType;
    using cyxwiz::ExecutionPolicy;
    // Two chains: one fused, one above the ceiling (Strict + path still starts)
    const auto config = Config(784, 64,
                               {Dense(96), Layer(NodeType::ReLU), Layer(NodeType::Dropout), Dense(10),
                                Layer(NodeType::Softmax)},
                               10);
    // 784 x 96 x 64 rows = 4.8 million: fused; 96 x 10 x 64: fused too. A
    // second configuration puts the first above the ceiling.
    auto above = config;
    above.batch_size = 128;  // 784 x 96 x 128 = 9.6 million
    for (const bool strict_path : {false, true}) {
        const auto context = CudaContext(strict_path ? ExecutionPolicy::StrictPath : ExecutionPolicy::Strict);
        const auto plan = cyxwiz::BuildExecutionPlacementPlan(config, context);
        const auto* d0 = Entry(plan, 100);
        const auto* relu = Entry(plan, 101);
        const auto* d3 = Entry(plan, 103);
        const auto* softmax = Entry(plan, 104);
        Check(d0 && d0->compute_family == "dense_matmul" && d0->expected_path == "cyxwiz.nvidia-cublas-cell" &&
                  d0->expected_path_status == "experimental" && cyxwiz::IsProviderComputePath(d0->planned_path) &&
                  d0->status == cyxwiz::ExecutionPlacementStatus::Provider,
              "a fused chain's Dense layer is placed on the provider");
        Check(relu && relu->compute_family == "dense_matmul" && relu->planned_path == d0->planned_path,
              "the chain's ReLU runs in the fused call too");
        Check(d3 && d3->compute_family == "dense_matmul" && cyxwiz::IsProviderComputePath(d3->planned_path),
              "the Dense layer after Dropout is its own fused chain");
        Check(softmax && softmax->compute_family != "dense_matmul", "Softmax is not in a chain");
        Check(plan.IsStrictlyExecutable(), "a fused plan starts under every policy");

        const auto above_plan = cyxwiz::BuildExecutionPlacementPlan(above, context);
        const auto* a0 = Entry(above_plan, 100);
        const auto* arelu = Entry(above_plan, 101);
        Check(a0 && a0->compute_family == "dense_matmul" && a0->planned_path == "arrayfire" &&
                  a0->path_reason == "dense_chain_above_ceiling" && !a0->path_detail.empty() &&
                  !cyxwiz::IsStrictPathBlocker(*a0),
              "a chain above the ceiling is placed on ArrayFire with why, no Strict + path blocker");
        Check(arelu && arelu->compute_family != "dense_matmul", "its ReLU keeps its own family");
        Check(above_plan.IsStrictlyExecutable(),
              std::string("a run whose chain is above the ceiling starts under ") +
                  (strict_path ? "Strict + path" : "Strict") + ": " + above_plan.StrictBlockerSummary());
        // The record: the Dense layers' row says ArrayFire and why. When the
        // ceiling is all that keeps them off the expected provider (the other
        // chain on it), that is by design (the ceiling is the path's own), not
        // a deviation; where the other chain runs elsewhere (this test's stub
        // provider off CUDA), that takes them off the path, as information
        // (the path is experimental)
        const auto* a3 = Entry(above_plan, 103);
        const bool only_ceiling = a3 && a3->planned_path == a3->expected_path;
        const auto record = cyxwiz::JoinComputePathRecord(above_plan, {}, context, true);
        const auto row = std::find_if(record.rows.begin(), record.rows.end(),
                                      [](const cyxwiz::ComputePathRecordRow& r) { return r.family == "dense_matmul"; });
        Check(row != record.rows.end() && row->deviation != only_ceiling && row->size_limited == only_ceiling &&
                  !row->required && row->ran == "arrayfire" &&
                  row->reason == "dense_chain_above_ceiling" && !record.OffExpectedPath() &&
                  cyxwiz::ComputePathRecordRowText(*row).find("dense_chain_above_ceiling: ") != std::string::npos,
              "the record names the ceiling as the reason, by design where it alone keeps them off the provider: " +
                  (row == record.rows.end() ? std::string("no row")
                                            : cyxwiz::ComputePathRecordRowText(*row) + " (deviation " +
                                                  std::to_string(row->deviation) + ", L3 planned " +
                                                  (a3 ? a3->planned_path : std::string("-")) + ")"));
    }
    // Compile's report stamps the same chains (AddBackendPlacementReports
    // plans from the same function): StampDenseChainPath on its entries
    {
        cyxwiz::BackendPlacementEntry entry;
        const auto plan = cyxwiz::PlanDenseChains(config, {DeviceType::CUDA, 0});
        const cyxwiz::DenseChain* chain = cyxwiz::StampDenseChainPath(entry, config, plan, 0, DeviceType::CUDA);
        Check(chain && chain->fused && entry.compute_family == "dense_matmul" &&
                  entry.explanation.find("one fused call") != std::string::npos,
              "Compile's entry for a chained Dense layer names the fused call");
    }
    // The CPU: unchanged
    {
        cyxwiz::ExecutionDeviceContext cpu;
        cpu.requested_backend = cpu.effective_backend = "arrayfire_cpu";
        cpu.valid = true;
        cpu.execution_policy = ExecutionPolicy::StrictPath;
        const auto plan = cyxwiz::BuildExecutionPlacementPlan(config, cpu);
        const auto* d0 = Entry(plan, 100);
        Check(d0 && d0->compute_family == "dense_matmul" && d0->expected_path == "arrayfire" &&
                  d0->planned_path == "arrayfire" && d0->path_reason.empty(),
              "on the CPU a Dense layer is on ArrayFire, as expected");
    }
}

// ---------------------------------------------------------------- runner

cyxwiz::Tensor Random(const std::vector<size_t>& shape, unsigned seed) {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& f : v) f = dist(rng);
    return cyxwiz::Tensor(shape, v.data(), cyxwiz::DataType::Float32);
}

double Difference(const cyxwiz::Tensor& got, const cyxwiz::Tensor& want) {
    if (got.Shape() != want.Shape()) return 1e30;
    const float* a = got.ReadData<float>();
    const float* b = want.ReadData<float>();
    double diff = 0.0, scale = 1e-6;
    for (size_t i = 0; i < want.NumElements(); ++i) {
        diff = std::max(diff, static_cast<double>(std::fabs(a[i] - b[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(b[i])));
    }
    return diff / scale;
}

// 20 -> [32 ReLU 16 Tanh] Mish [8 GELU 3]: two chains around a layer that is not fused
cyxwiz::TrainingConfiguration TwoChains(int batch) {
    using gui::NodeType;
    return Config(20, batch,
                  {Dense(32), Layer(NodeType::ReLU), Dense(16), Layer(NodeType::Tanh), Layer(NodeType::Mish), Dense(8),
                   Layer(NodeType::GELU), Dense(3)},
                  3);
}

struct Built {
    std::unique_ptr<cyxwiz::IExecutableModel> model;
    std::vector<cyxwiz::BuiltModuleProvenance> provenance;
    cyxwiz::SequentialExecutableModel* sequential = nullptr;
};

Built Build(const cyxwiz::TrainingConfiguration& config) {
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Built out;
    Check(built.ok(), "the model builds: " + built.error_message);
    out.model = std::move(built.model);
    out.provenance = std::move(built.module_provenance);
    out.sequential = dynamic_cast<cyxwiz::SequentialExecutableModel*>(out.model.get());
    Check(out.sequential != nullptr, "a sequential model");
    return out;
}

double GradientDifference(cyxwiz::IExecutableModel& got, cyxwiz::IExecutableModel& want) {
    double gd = 0.0;
    const auto g = got.GetGradients();
    for (const auto& [name, w] : want.GetGradients())
        gd = g.count(name) ? std::max(gd, Difference(g.at(name), w)) : 1e30;
    return gd;
}

// Bias off: a weight only, and the plain matrix products forward and backward
void TestWithoutBias() {
    auto layer = Dense(2);
    layer.parameters["use_bias"] = "false";
    Built built = Build(Config(3, 4, {layer}, 2));
    const auto parameters = built.model->GetParameters();
    Check(parameters.size() == 1 && parameters.count("layer0.weight") == 1, "a Dense without Bias has its weight only");
    const auto x = Random({4, 3}, 11), dy = Random({4, 2}, 12), w = Random({2, 3}, 13);
    built.model->SetParameters({{"layer0.weight", w}});
    built.model->SetTraining(true);
    std::vector<float> y(8, 0.0f), dw(6, 0.0f), dx(12, 0.0f);
    for (size_t row = 0; row < 4; ++row)
        for (size_t out = 0; out < 2; ++out)
            for (size_t in = 0; in < 3; ++in) {
                const float weight = w.ReadData<float>()[out * 3 + in], input = x.ReadData<float>()[row * 3 + in];
                const float gradient = dy.ReadData<float>()[row * 2 + out];
                y[row * 2 + out] += weight * input;
                dw[out * 3 + in] += gradient * input;
                dx[row * 3 + in] += gradient * weight;
            }
    const auto of = [](const std::vector<size_t>& shape, const std::vector<float>& values) {
        return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
    };
    Check(Difference(built.model->Forward(x), of({4, 2}, y)) < 1e-5, "its output is input times weight");
    Check(Difference(built.model->Backward(dy), of({4, 3}, dx)) < 1e-5, "its input's gradient");
    const auto gradients = built.model->GetGradients();
    Check(gradients.size() == 1 && Difference(gradients.at("layer0.weight"), of({2, 3}, dw)) < 1e-5, "its weight's gradient");
}

// On a device no provider serves, a stub takes the chains and fails each
// call: the runner latches and the layers give the model's own result,
// exactly; what stands aside makes no call at all
void TestRunnerStandsAside(const cyxwiz::NeuralDeviceTarget& cuda) {
    const cyxwiz::NeuralDeviceTarget device = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    if (!cyxwiz::NeuralProviderRegistry::Instance().ListServing(device).empty()) return;  // a real one: below
    const ScopedStub stub("cyxwiz.test-dense-device-stub", device.platform);
    const auto config = TwoChains(16);
    const auto plan = cyxwiz::PlanDenseChains(config, cuda);  // the chains a CUDA run would fuse
    Check(plan.FusedChains() == 2, "two chains planned: " + Describe(plan));
    Built fused = Build(config), reference = Build(config);
    if (!fused.sequential || !reference.sequential) return;
    reference.model->SetParameters(fused.model->GetParameters());
    auto runner = std::make_shared<cyxwiz::DenseChainRunner>(*fused.sequential->AsSequentialModel(), config, plan,
                                                             fused.provenance);
    Check(runner->FusedChains() == 2, "the runner matches both chains to the built modules");
    fused.sequential->SetDenseChains(runner);
    fused.model->SetTraining(true);
    reference.model->SetTraining(true);
    const auto x = Random({16, 20}, 1), dy = Random({16, 3}, 2);

    const cyxwiz::NeuralDispatchTally tally;
    // Evaluation: no provider call
    fused.model->SetTraining(false);
    reference.model->SetTraining(false);
    Check(Difference(fused.model->Forward(x), reference.model->Forward(x)) == 0.0 && tally.Entries().empty(),
          "evaluation runs the layers, without a provider call");
    fused.model->SetTraining(true);
    reference.model->SetTraining(true);
    // A layer observer: every layer seen, no provider call
    size_t seen = 0;
    fused.model->SetLayerForwardObserver([&seen](size_t, const cyxwiz::Tensor&, const cyxwiz::Tensor&, float) { ++seen; });
    const auto observed = fused.model->Forward(x);
    fused.model->SetLayerForwardObserver(nullptr);
    Check(seen == fused.model->LayerCount() && tally.Entries().empty(),
          "with a layer observer every layer is seen, and no provider call is made");
    // The model's forward observer (training health): no provider call
    fused.sequential->AsSequentialModel()->SetForwardObserver([](size_t, const cyxwiz::Module&, const cyxwiz::Tensor&) {});
    fused.model->Forward(x);
    fused.sequential->AsSequentialModel()->SetForwardObserver({});
    Check(tally.Entries().empty(), "with the model's forward observer no provider call is made");
    // More rows than planned: no provider call
    fused.model->Forward(Random({17, 20}, 3));
    Check(tally.Entries().empty(), "a batch above the planned rows makes no provider call");

    // Strict: the failure stops the run
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        bool stopped = false;
        try {
            fused.model->Forward(x);
        } catch (const std::exception& e) {
            stopped = cyxwiz::IsNeuralProviderRouteError(e);
        }
        Check(stopped, "under Strict a failed fused call stops the run");
    }
    // Compatibility: latched, the layers' own result
    const auto want = reference.model->Forward(x);
    reference.model->Backward(dy);
    const auto got = fused.model->Forward(x);
    fused.model->Backward(dy);
    Check(Difference(got, want) == 0.0 && GradientDifference(*fused.model, *reference.model) == 0.0,
          "after a failed fused call the layers give the model's own forward and gradients");
    const cyxwiz::ComputePathPart part = runner->Part(tally, device.platform);
    Check(part.family == "dense_matmul" && part.provider_id.empty() && part.reason == "provider_latched" &&
              part.detail.find("layer observer") != std::string::npos &&
              part.detail.find("does not take") != std::string::npos,
          "the run's part says the provider was latched off, and what stood aside: " + part.reason + " / " +
              part.detail);
    // From then on: no call
    const size_t calls = tally.Entries().size();
    fused.model->Forward(x);
    fused.model->Backward(dy);
    Check(tally.Entries().size() == calls, "a latched chain makes no more calls");
    (void)observed;
}

// Where a provider serves the device: the runner against the layers
void TestRunnerParity() {
    const cyxwiz::NeuralDeviceTarget device = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    const auto config = TwoChains(64);
    const auto plan = cyxwiz::PlanDenseChains(config, device);
    if (plan.FusedChains() == 0) {
        std::printf("runner parity not run: no provider fuses Dense chains on this device\n");
        return;
    }
    Built fused = Build(config), reference = Build(config);
    if (!fused.sequential || !reference.sequential) return;
    reference.model->SetParameters(fused.model->GetParameters());
    auto runner = std::make_shared<cyxwiz::DenseChainRunner>(*fused.sequential->AsSequentialModel(), config, plan,
                                                             fused.provenance);
    Check(runner->FusedChains() == 2, "two chains run fused");
    fused.sequential->SetDenseChains(runner);
    fused.model->SetTraining(true);
    reference.model->SetTraining(true);
    const cyxwiz::NeuralDispatchTally tally;
    for (const size_t rows : {64u, 41u, 1u}) {  // the planned rows, a last partial batch, one row
        const auto x = Random({rows, 20}, 10 + static_cast<unsigned>(rows));
        const auto dy = Random({rows, 3}, 20 + static_cast<unsigned>(rows));
        const auto want = reference.model->Forward(x);
        reference.model->Backward(dy);
        const auto got = fused.model->Forward(x);
        Check(runner->Pending(), "the forward ran fused");
        fused.model->Backward(dy);
        const double fd = Difference(got, want);
        const double gd = GradientDifference(*fused.model, *reference.model);
        Check(fd < 1e-5, std::to_string(rows) + " rows: forward differs by " + std::to_string(fd));
        Check(gd < 1e-4, std::to_string(rows) + " rows: gradients differ by " + std::to_string(gd));
        std::printf("two chains x%zu: forward %.2g, gradients %.2g\n", rows, fd, gd);
    }
    // dX of the second chain reaches the first: checked above through the
    // first chain's gradients; the whole model's dX is not asked (a chain at
    // the input): the backward returns an empty tensor
    {
        const auto x = Random({8, 20}, 31), dy = Random({8, 3}, 32);
        fused.model->Forward(x);
        Check(fused.model->Backward(dy).Shape().empty(), "a chain at the model's input returns no dX");
    }
    // The first chain frozen: a training step ends above it, with the same
    // gradients, and leaves no chain waiting for its backward
    {
        const auto freeze = [&](bool frozen) {
            for (size_t i = 0; i < 4; ++i) {
                fused.model->LayerModule(i)->SetTrainable(!frozen);
                reference.model->LayerModule(i)->SetTrainable(!frozen);
            }
        };
        freeze(true);
        const auto x = Random({64, 20}, 34), dy = Random({64, 3}, 35);
        reference.model->Forward(x);
        reference.model->Backward(dy);
        fused.model->Forward(x);
        Check(runner->Pending(), "a frozen chain's forward runs fused");
        std::vector<std::string> spans;
        cyxwiz::BackendDebugHooks::SetDebugEventCallback([&spans](const std::string& stage, const std::string& message) {
            if (stage == "ModelBackward") spans.push_back(message);
        });
        {
            const cyxwiz::InputGradientUnwanted weights_only(*fused.model);
            Check(fused.model->Backward(dy).Shape().empty(), "a step that ends early returns no dX");
        }
        cyxwiz::BackendDebugHooks::SetDebugEventCallback({});
        Check(spans.size() == 1, "only the chain that trains runs backward (" + std::to_string(spans.size()) + " events)");
        Check(!runner->Pending(), "no chain waits after a step that ended early");
        const double off = GradientDifference(*fused.model, *reference.model);
        Check(off < 1e-4, "a frozen first chain: gradients differ by " + std::to_string(off));
        freeze(false);
    }
    // The per-layer trace: one event per fused span, the other modules each their own
    {
        std::vector<std::string> names;
        cyxwiz::BackendDebugHooks::SetDebugEventCallback([&names](const std::string& stage, const std::string& message) {
            if (stage != "ModelForward") return;
            const auto at = message.find("name=");
            if (at != std::string::npos) names.push_back(message.substr(at + 5, message.find(' ', at) - at - 5));
        });
        fused.model->Forward(Random({8, 20}, 33));
        cyxwiz::BackendDebugHooks::SetDebugEventCallback({});
        const bool spans = std::count(names.begin(), names.end(), "FusedModules(0-3)") == 1 &&
                           std::count(names.begin(), names.end(), "FusedModules(5-7)") == 1;
        Check(spans && names.size() == 3, "the trace has the two fused spans and the Mish layer (" +
                                              std::to_string(names.size()) + " events)");
    }
    const cyxwiz::ComputePathPart part = runner->Part(tally, device.platform);
    Check(part.family == "dense_matmul" && cyxwiz::IsProviderComputePath(part.provider_id) && part.ran > 0 &&
              !part.mixed,
          "the part names the provider that ran the chains: " + part.provider_id + " " + part.detail);
}

// ---------------------------------------------------------------- whole run

std::shared_ptr<arrow::Array> Floats(const std::vector<float>& values) {
    arrow::FloatBuilder builder;
    Check(builder.AppendValues(values).ok(), "append");
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "finish");
    return array;
}

// 384 rows of 12 features, 4 classes from a fixed linear rule
std::shared_ptr<cyxwiz::ArrowDataset> Dataset() {
    const size_t rows = 384, features = 12;
    std::mt19937 rng(5);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> columns(features, std::vector<float>(rows));
    std::vector<float> labels(rows);
    for (size_t r = 0; r < rows; ++r) {
        float a = 0.0f, b = 0.0f;
        for (size_t f = 0; f < features; ++f) {
            columns[f][r] = dist(rng);
            a += (f % 2 ? 1.0f : -0.5f) * columns[f][r];
            b += (f % 3 ? 0.7f : -1.0f) * columns[f][r];
        }
        labels[r] = static_cast<float>((a > 0.0f ? 1 : 0) + (b > 0.0f ? 2 : 0));
    }
    arrow::FieldVector fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (size_t f = 0; f < features; ++f) {
        fields.push_back(arrow::field("x" + std::to_string(f), arrow::float32()));
        arrays.push_back(Floats(columns[f]));
    }
    fields.push_back(arrow::field("label", arrow::float32()));
    arrays.push_back(Floats(labels));
    return std::make_shared<cyxwiz::ArrowDataset>(
        arrow::Table::Make(arrow::schema(fields), arrays, static_cast<int64_t>(rows)), "dense_chains");
}

struct Trained {
    cyxwiz::TrainingMetrics metrics;
    std::unique_ptr<cyxwiz::IExecutableModel> model;
    size_t snapshots = 0;        // layer captures taken (the Studio Debugger's)
    size_t captured_layers = 0;  // layers in the last capture
};

Trained Train(const std::shared_ptr<cyxwiz::ArrowDataset>& dataset, bool providers) {
    using gui::NodeType;
    auto config = Config(12, 32,
                         {Dense(48), Layer(NodeType::ReLU), Dense(24), Layer(NodeType::Tanh), Layer(NodeType::Dropout),
                          Dense(4)},
                         4);
    config.layers[4].dropout_rate = 0.0f;
    config.layers[4].parameters["rate"] = "0";
    config.dataset_name = "dense_chains";
    config.optimizer_type = NodeType::Adam;
    config.learning_rate = 0.01f;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.shuffle = false;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 1;
    config.model_seed = 11;
    cyxwiz::SetNeuralProvidersDisabledForTesting(!providers);
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    // A layer capture every second epoch and at the end, as the Studio Debugger takes them
    cyxwiz::TrainingExecutor::LayerSnapshotSchedule capture;
    capture.every_epochs = 2;
    capture.source_index = 0;  // the first eight items, as Studio picks them by number
    capture.source_count = 8;
    capture.save = false;
    executor.EnableLayerSnapshots(std::move(capture));
    Trained trained;
    executor.Train(4, 32, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { trained.metrics = m; });
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    Check(trained.metrics.terminal_status == "completed", "the run completes: " + trained.metrics.terminal_reason);
    const auto snapshots = executor.LayerSnapshots();
    trained.snapshots = snapshots.size();
    if (!snapshots.empty() && snapshots.back().capture)
        trained.captured_layers = snapshots.back().capture->Layers().size();
    trained.model = executor.ReleaseModel();
    return trained;
}

// The last epoch's mean gradient norms, by parameter
std::map<std::string, double> GradientNorms(const cyxwiz::TrainingMetrics& metrics) {
    std::map<std::string, double> norms;
    if (metrics.health.epochs.empty()) return norms;
    for (const auto& w : metrics.health.epochs.back().weights) norms[w.parameter] = w.mean_gradient_norm;
    return norms;
}

void TestWholeRun() {
    const auto dataset = Dataset();
    Trained fused_run = Train(dataset, true);
    const Trained layers_run = Train(dataset, false);
    const cyxwiz::TrainingMetrics& fused = fused_run.metrics;
    const cyxwiz::TrainingMetrics& layers = layers_run.metrics;
    std::unique_ptr<cyxwiz::IExecutableModel>& fused_model = fused_run.model;
    const bool cpu = cyxwiz::test::ProcessTestDevice().type == DeviceType::CPU;
    Check(fused.loss_history.size() == 4 && layers.loss_history.size() == 4, "four epochs each");
    double worst = 0.0;
    for (size_t i = 0; i < fused.loss_history.size() && i < layers.loss_history.size(); ++i) {
        const double a = fused.loss_history[i], b = layers.loss_history[i];
        const double d = std::abs(a - b) / std::max(1.0, std::abs(b));
        worst = std::max(worst, d);
        // Fused sums differ from ArrayFire's in the last bits; four epochs of
        // Adam keep the curves within 1e-3 of each other
        Check(cpu ? a == b : d <= 1e-3,
              "epoch " + std::to_string(i + 1) + " loss fused " + std::to_string(a) + ", layers " + std::to_string(b));
    }
    std::printf("whole run: loss curves differ by up to %.2g (relative); fused: %s; layers: %s\n", worst,
                fused.compute_path.c_str(), layers.compute_path.c_str());
    // Training health reads the gradients the fused backward set in the layers
    const auto fused_norms = GradientNorms(fused), layer_norms = GradientNorms(layers);
    bool norms_agree = !fused_norms.empty() && fused_norms.size() == layer_norms.size();
    for (const auto& [name, norm] : fused_norms) {
        const auto other = layer_norms.find(name);
        norms_agree = norms_agree && other != layer_norms.end() && norm > 0.0 &&
                      (cpu ? norm == other->second
                           : std::abs(norm - other->second) <= 1e-3 * std::max(1.0, std::abs(other->second)));
    }
    Check(norms_agree, "training health: every weight's gradient norm, fused as with the layers (" +
                           std::to_string(fused_norms.size()) + " weights)");
    Check(!fused.health.epochs.empty() && !fused.health.epochs.back().relus.empty(),
          "training health: the ReLU's dead units are counted on the validation pass");
    // The Studio Debugger's layer capture sees every layer of a fused run
    Check(fused_run.snapshots >= 2 && fused_run.captured_layers == layers_run.captured_layers &&
              fused_run.captured_layers > 0,
          "layer captures every second epoch see every layer (" + std::to_string(fused_run.captured_layers) +
              " layers, " + std::to_string(fused_run.snapshots) + " captures)");
    const cyxwiz::NeuralDeviceTarget device{cyxwiz::test::ProcessTestDevice().type, cyxwiz::test::ProcessTestDevice().id};
    const auto fusing = cyxwiz::PlanDenseChains(Config(12, 32, {Dense(48)}), device);
    if (fusing.FusedChains() > 0) {
        Check(fused.compute_path.find("Dense layers") != std::string::npos ||
                  fused.compute_path.find("L0") != std::string::npos,
              "the record names the Dense layers: " + fused.compute_path);
        Check(!fused.compute_path_off_expected, "a fused run keeps its expected path: " + fused.compute_path);
        Check(layers.compute_path.find("L0, L2, L5: expected the NVIDIA provider (experimental), planned ArrayFire, "
                                       "ran ArrayFire") != std::string::npos,
              "with the providers off the record says the Dense layers ran on ArrayFire, off their experimental "
              "provider: " + layers.compute_path);
    }
    // The trained parameters evaluate the same in a model built anew (what a
    // checkpoint and inference do): evaluation runs the layers
    if (fused_model) {
        auto config = Config(12, 32,
                             {Dense(48), Layer(gui::NodeType::ReLU), Dense(24), Layer(gui::NodeType::Tanh),
                              Layer(gui::NodeType::Dropout), Dense(4)},
                             4);
        Built anew = Build(config);
        if (anew.model) {
            anew.model->SetParameters(fused_model->GetParameters());
            anew.model->SetTraining(false);
            fused_model->SetTraining(false);
            const auto x = Random({9, 12}, 41);
            Check(Difference(anew.model->Forward(x), fused_model->Forward(x)) == 0.0,
                  "the trained parameters evaluate the same in a model built anew");
        }
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_dense_chains")) return EXIT_FAILURE;
    // A run's device preflight reads the qualified routes, as an installed Engine's
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(std::filesystem::temp_directory_path() /
                                                                  "cyxwiz_test_dense_chains" / "debug_runs");
    // Planning and placement ask the providers about a CUDA device: the
    // NVIDIA provider where it serves one, else a stub with its contract
    const cyxwiz::NeuralDeviceTarget cuda{DeviceType::CUDA, 0};
    std::unique_ptr<ScopedStub> cuda_stub;
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(cuda).empty())
        cuda_stub = std::make_unique<ScopedStub>("cyxwiz.test-dense-cuda-stub", DeviceType::CUDA);
    try {
        TestPlanning(cuda);
        TestPlacement();
        TestWithoutBias();
        TestRunnerStandsAside(cuda);
        cuda_stub.reset();
        TestRunnerParity();
        TestWholeRun();
    } catch (const std::exception& e) {
        Check(false, std::string("unexpected exception: ") + e.what());
    }
    if (failures == 0) std::printf("test_dense_chains: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
