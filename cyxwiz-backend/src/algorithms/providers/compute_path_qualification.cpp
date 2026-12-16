// QualifyDeclaredComputePath: whether a declared provider path of the
// registry of record is met on one device (the compute path standard's
// Verify stage, TOFIX116 S4.2). Kept apart from the dispatch because it calls
// the layers and the learners, which themselves call the dispatch.

#include "cyxwiz/neural_provider_dispatch.h"

#include "cyxwiz/fused_mlp.h"
#include "cyxwiz/layers/attention.h"
#include "cyxwiz/layers/convolution.h"
#include "cyxwiz/layers/recurrent.h"
#include "cyxwiz/optimizers/adam.h"
#include "cyxwiz/rl/ppo.h"
#include "cyxwiz/sequential.h"
#include "cyxwiz/tensor.h"
#include "../arrayfire_host_materialization.h"
#include "../device_random.h"
#include "neural_provider_modules.h"

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

// A tensor's values on the host, to give the same inputs and parameters to
// the run on the device and to the reference on ArrayFire's CPU backend.
struct HostTensor {
    std::vector<size_t> shape;
    std::vector<float> values;
};
using HostTensors = std::map<std::string, HostTensor>;

HostTensor ToHost(const Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return {tensor.Shape(), std::vector<float>(data, data + tensor.NumElements())};
}

Tensor OnActiveBackend(const HostTensor& host) {
    return Tensor(host.shape, host.values.data(), DataType::Float32);
}

size_t ElementCount(const std::vector<size_t>& shape) {
    size_t count = 1;
    for (const size_t extent : shape) count *= extent;
    return count;
}

// Values drawn on the active backend from a fixed seed. Drawn once, on the
// device under test, and given to both runs.
HostTensor Random(std::vector<size_t> shape, unsigned long long seed, float scale, float shift = 0.0f) {
    const dim_t count = static_cast<dim_t>(ElementCount(shape));
    af::randomEngine engine = DeviceRandomEngine(seed);
    af::array values = DeviceNormal(af::dim4(count), f32, engine) * scale + shift;
    HostTensor host{std::move(shape), std::vector<float>(static_cast<size_t>(count))};
    values.eval();
    MaterializeArrayFireToHost(values, host.values.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "compute path check sample", "arrayfire_column_major");
    return host;
}

// 1 with the given probability, else 0 (episode ends for GAE)
HostTensor RandomFlags(std::vector<size_t> shape, unsigned long long seed, float probability) {
    const dim_t count = static_cast<dim_t>(ElementCount(shape));
    af::randomEngine engine = DeviceRandomEngine(seed);
    af::array flags = (af::randu(af::dim4(count), f32, engine) < probability).as(f32);
    HostTensor host{std::move(shape), std::vector<float>(static_cast<size_t>(count))};
    flags.eval();
    MaterializeArrayFireToHost(flags, host.values.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "compute path check sample", "arrayfire_column_major");
    return host;
}

// What a family's sample shares between its two runs: the inputs, drawn on
// the device, and the parameters of its layers, taken from the device run.
struct Sample {
    HostTensors inputs;
    HostTensors parameters;
};

const Tensor& Input(const std::map<std::string, Tensor>& tensors, const char* name) { return tensors.at(name); }

std::map<std::string, Tensor> OnActiveBackend(const HostTensors& host) {
    std::map<std::string, Tensor> tensors;
    for (const auto& [name, values] : host) tensors.emplace(name, OnActiveBackend(values));
    return tensors;
}

// The parameters of a layer or model: kept from the device run, given to the
// reference run, so both compute with the same weights.
template <typename WithParameters>
void ShareParameters(WithParameters& owner, const std::string& key, Sample& sample, bool device) {
    if (device) {
        for (const auto& [name, tensor] : owner.GetParameters()) sample.parameters[key + "/" + name] = ToHost(tensor);
        return;
    }
    std::map<std::string, Tensor> parameters;
    const std::string prefix = key + "/";
    for (const auto& [name, values] : sample.parameters)
        if (name.rfind(prefix, 0) == 0) parameters.emplace(name.substr(prefix.size()), OnActiveBackend(values));
    owner.SetParameters(parameters);
}

HostTensor LayerForward(Layer& layer, const std::string& key, Sample& sample, bool device, const Tensor& input) {
    layer.SetTraining(false);
    ShareParameters(layer, key, sample, device);
    return ToHost(layer.Forward(input));
}

int AsInt(unsigned value) { return static_cast<int>(value); }

// ---- One sample per family, through the run's own entry point ---------------
// Each runs on the thread's active backend: first on the device under test
// (`device`), then on ArrayFire's CPU backend with the same inputs and
// parameters. It returns its outputs on the host. A refusal on the device
// throws, with what was refused.

HostTensors RecurrentSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) sample.inputs["x"] = Random({ref.batch, ref.seq, ref.input}, 11, 1.0f);
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    const int layers = AsInt((std::max)(1u, ref.layers));
    RNNLayer rnn(AsInt(ref.input), AsInt(ref.hidden), layers, true, false, "tanh");
    LSTMLayer lstm(AsInt(ref.input), AsInt(ref.hidden), layers, true);
    GRULayer gru(AsInt(ref.input), AsInt(ref.hidden), layers, true);
    HostTensors out;
    out["RNN"] = LayerForward(rnn, "RNN", sample, device, Input(in, "x"));
    out["LSTM"] = LayerForward(lstm, "LSTM", sample, device, Input(in, "x"));
    out["GRU"] = LayerForward(gru, "GRU", sample, device, Input(in, "x"));
    return out;
}

HostTensors AttentionSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    const unsigned embed = ref.heads * ref.head_dim;
    if (device) sample.inputs["x"] = Random({ref.batch, ref.seq, embed}, 21, 0.5f);
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    MultiHeadAttentionLayer attention(AsInt(embed), AsInt(ref.heads), 0.0f, true);
    // Self-attention with no mask, declared: the fused form a layer may take
    attention.DeclareStandardMask(false);
    HostTensors out;
    out["output"] = LayerForward(attention, "MultiHeadAttention", sample, device, Input(in, "x"));
    if (device && !attention.LastForwardUsedFusedAttention())
        throw std::runtime_error("the attention layer did not take its fused form");
    return out;
}

HostTensors ConvolutionSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) sample.inputs["x"] = Random({ref.height, ref.width, ref.input, ref.batch}, 31, 1.0f);
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    Conv2DLayer conv(AsInt(ref.input), AsInt(ref.hidden), AsInt(ref.kernel), 1, AsInt(ref.kernel / 2), true);
    HostTensors out;
    out["output"] = LayerForward(conv, "Conv2D", sample, device, Input(in, "x"));
    return out;
}

// A trainer's network: Dense layers with tanh between them, run fused where
// a provider takes it, else layer by layer (what the RL learners do).
HostTensors MlpSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) sample.inputs["x"] = Random({ref.batch, ref.input}, 41, 1.0f);
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    SequentialModel model;
    size_t width = ref.input;
    for (unsigned l = 0; l < ref.layers; ++l) {
        model.Add<LinearModule>(width, static_cast<size_t>(ref.hidden), true);
        model.Add<TanhModule>();
        width = ref.hidden;
    }
    model.Add<LinearModule>(width, static_cast<size_t>(ref.output), true);
    model.SetTraining(false);
    ShareParameters(model, "model", sample, device);
    FusedMlp::Refusal refusal;
    const std::unique_ptr<FusedMlp> fused = FusedMlp::For(model, refusal);
    if (device && !fused) throw std::runtime_error("the network was not fused: " + refusal.text);
    HostTensors out;
    out["output"] = ToHost(fused ? fused->Forward(Input(in, "x"), false) : model.Forward(Input(in, "x")));
    return out;
}

// A supervised model's chain of Dense layers (ReLU between them) in training:
// the forward kept and the backward with both gradients into the layers, run
// fused where a provider takes it, else layer by layer (what a sequential
// model's training does)
HostTensors DenseChainSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) {
        sample.inputs["x"] = Random({ref.batch, ref.input}, 45, 1.0f);
        sample.inputs["dy"] = Random({ref.batch, ref.output}, 46, 1.0f);
    }
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    SequentialModel model;
    size_t width = ref.input;
    for (unsigned l = 0; l < ref.layers; ++l) {
        model.Add<LinearModule>(width, static_cast<size_t>(ref.hidden), true);
        model.Add<ReLUModule>();
        width = ref.hidden;
    }
    model.Add<LinearModule>(width, static_cast<size_t>(ref.output), true);
    model.SetTraining(true);
    ShareParameters(model, "model", sample, device);
    FusedMlpCall forward;
    forward.networks = {0};
    forward.rows = ref.batch;
    forward.keep = true;
    FusedMlpCall backward = forward;
    backward.op = NeuralOp::MlpBackward;
    backward.input_gradient = true;
    FusedMlp::Planned planned = FusedMlp::PlanModules(model, 0, model.Size(), {forward, backward});
    if (device && planned.networks.empty())
        throw std::runtime_error("the chain was not fused: " + planned.plan.refusal.text);
    HostTensors out;
    if (!planned.networks.empty()) {
        FusedMlp& fused = *planned.networks.front();
        out["output"] = ToHost(fused.Forward(Input(in, "x"), true));
        out["input_gradient"] = ToHost(fused.BackwardIntoLayers(Input(in, "dy"), true));
    } else {
        out["output"] = ToHost(model.Forward(Input(in, "x")));
        out["input_gradient"] = ToHost(model.Backward(Input(in, "dy")));
    }
    for (const auto& [name, gradient] : model.GetGradients()) out["d" + name] = ToHost(gradient);
    return out;
}

// One Adam step over `tensors` tensors, together where a provider runs it,
// else each optimizer's own Step (what the learners do)
HostTensors AdamSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    std::vector<std::string> names;
    for (unsigned t = 0; t < ref.tensors; ++t) names.push_back((t < 10 ? "t0" : "t") + std::to_string(t));
    if (device) {
        for (unsigned t = 0; t < ref.tensors; ++t) {
            // weights and biases, as a network's
            const std::vector<size_t> shape =
                t % 2 == 0 ? std::vector<size_t>{16, 8} : std::vector<size_t>{16};
            sample.inputs["p:" + names[t]] = Random(shape, 51 + t, 0.5f);
            sample.inputs["g:" + names[t]] = Random(shape, 151 + t, 0.1f);
        }
    }
    std::map<std::string, Tensor> parameters, gradients;
    for (const std::string& name : names) {
        parameters.emplace(name, OnActiveBackend(sample.inputs.at("p:" + name)));
        gradients.emplace(name, OnActiveBackend(sample.inputs.at("g:" + name)));
    }
    AdamOptimizer optimizer(3e-4, 0.9, 0.999, 1e-5);
    std::string why;
    const bool together = AdamOptimizer::StepTogether({{&optimizer, &parameters, &gradients}}, 0.0f, why);
    if (device && !together) throw std::runtime_error("the joint Adam step did not run: " + why);
    if (!together) optimizer.Step(parameters, gradients);
    HostTensors out;
    for (const auto& [name, tensor] : parameters) out[name] = ToHost(tensor);
    return out;
}

void DrawPolicy(const GpuReferenceRequest& ref, Sample& sample, unsigned long long seed) {
    sample.inputs["mean"] = Random({ref.batch, ref.output}, seed, 1.0f);
    sample.inputs["log_std"] = Random({ref.output}, seed + 1, 0.3f, -0.5f);
    sample.inputs["value"] = Random({ref.batch, 1}, seed + 2, 1.0f);
}

// A rollout step's draw. The provider draws from its own generator, which
// ArrayFire's sampling does not reproduce, so the reference takes the
// device's draws: the values passed through, and ArrayFire's log-probability
// of the drawn actions (GaussianLogProb, the ArrayFire path's own).
HostTensors PpoSampleSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) DrawPolicy(ref, sample, 61);
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    const size_t rows = ref.batch, width = ref.output;
    HostTensors out;
    if (device) {
        const HostTensor packed = ToHost(
            rl::PpoSampleStep(Input(in, "mean"), Input(in, "value"), Input(in, "log_std"), false, 7));
        if (packed.values.size() != rows * (2 + width))
            throw std::runtime_error("the sampling step gave " + std::to_string(packed.values.size()) +
                                     " values, not " + std::to_string(rows * (2 + width)));
        const auto at = [&packed](size_t offset) { return packed.values.begin() + static_cast<std::ptrdiff_t>(offset); };
        out["values"] = {{rows}, std::vector<float>(at(0), at(rows))};
        out["log_prob"] = {{rows}, std::vector<float>(at(rows), at(2 * rows))};
        sample.inputs["actions"] = {{rows, width}, std::vector<float>(at(2 * rows), packed.values.end())};
        return out;
    }
    out["values"] = {{rows}, sample.inputs.at("value").values};
    out["log_prob"] = ToHost(rl::GaussianLogProb(Input(in, "mean"), Input(in, "log_std"), Input(in, "actions")));
    return out;
}

HostTensors PpoLossSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) {
        DrawPolicy(ref, sample, 71);
        sample.inputs["actions"] = Random({ref.batch, ref.output}, 74, 1.0f);
        sample.inputs["old_log_prob"] = Random({ref.batch}, 75, 0.3f, -8.0f);
        sample.inputs["advantages"] = Random({ref.batch}, 76, 2.0f, 0.3f);
        sample.inputs["returns"] = Random({ref.batch}, 77, 1.0f);
        sample.inputs["old_values"] = Random({ref.batch}, 78, 1.0f);
    }
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    rl::PpoBatch batch;
    batch.actions = Input(in, "actions");
    batch.old_log_prob = Input(in, "old_log_prob");
    batch.advantages = Input(in, "advantages");
    batch.returns = Input(in, "returns");
    batch.old_values = Input(in, "old_values");
    const rl::PpoLossResult loss = rl::PpoGaussianLoss(Input(in, "mean"), Input(in, "log_std"),
                                                       Input(in, "value"), batch, rl::PpoLossSettings{});
    HostTensors out;
    out["statistics"] = ToHost(loss.statistics);
    out["log_prob"] = ToHost(loss.log_prob);
    out["grad_policy_output"] = ToHost(loss.grad_policy_output);
    out["grad_log_std"] = ToHost(loss.grad_log_std);
    out["grad_value_output"] = ToHost(loss.grad_value_output);
    return out;
}

HostTensors PpoGaeSample(const GpuReferenceRequest& ref, Sample& sample, bool device) {
    if (device) {
        sample.inputs["rewards"] = Random({ref.steps, ref.batch}, 81, 1.0f);
        sample.inputs["values"] = Random({ref.steps, ref.batch}, 82, 1.0f);
        sample.inputs["dones"] = RandomFlags({ref.steps, ref.batch}, 83, 1.0f / 7.0f);
        sample.inputs["last_values"] = Random({ref.batch}, 84, 1.0f);
    }
    const std::map<std::string, Tensor> in = OnActiveBackend(sample.inputs);
    Tensor advantages, returns;
    rl::ComputeGae(Input(in, "rewards"), Input(in, "values"), Input(in, "dones"), Input(in, "last_values"), 0.99f,
                   0.95f, advantages, returns);
    HostTensors out;
    out["advantages"] = ToHost(advantages);
    out["returns"] = ToHost(returns);
    return out;
}

using SampleRun = HostTensors (*)(const GpuReferenceRequest&, Sample&, bool);

// The family's sample, and the provider ops it must have run
struct FamilySample {
    SampleRun run = nullptr;
    std::vector<NeuralOp> ops;
};

FamilySample SampleOf(GpuOperationFamily family) {
    switch (family) {
        case GpuOperationFamily::Recurrent:
            return {&RecurrentSample, {NeuralOp::RnnForward, NeuralOp::LstmForward, NeuralOp::GruForward}};
        case GpuOperationFamily::FusedAttention: return {&AttentionSample, {NeuralOp::AttentionForward}};
        case GpuOperationFamily::Convolution2d: return {&ConvolutionSample, {NeuralOp::Conv2dForward}};
        case GpuOperationFamily::FusedMlp: return {&MlpSample, {NeuralOp::MlpForward}};
        case GpuOperationFamily::DenseMatmul: return {&DenseChainSample, {NeuralOp::MlpForward, NeuralOp::MlpBackward}};
        case GpuOperationFamily::JointAdam: return {&AdamSample, {NeuralOp::AdamStep}};
        case GpuOperationFamily::PpoSample: return {&PpoSampleSample, {NeuralOp::PpoSample}};
        case GpuOperationFamily::PpoLoss: return {&PpoLossSample, {NeuralOp::PpoLoss}};
        case GpuOperationFamily::PpoGae: return {&PpoGaeSample, {NeuralOp::PpoGae}};
        case GpuOperationFamily::DeviceProbe: return {nullptr, {NeuralOp::DeviceProbe}};  // exact, no reference
        default: return {};
    }
}

// Whether the tally shows every op of the sample run on `provider_id` on the
// device family, and only there; else why not.
bool RanOnProvider(const NeuralDispatchTally& tally, const std::vector<NeuralOp>& ops, DeviceType platform,
                   const std::string& provider_id, std::string& why) {
    for (const NeuralOp op : ops) {
        uint64_t ran = 0;
        for (const auto& entry : tally.Entries()) {
            if (entry.op_code != op || entry.platform != platform) continue;
            const char* outcome = entry.failed ? "failed" : entry.declined ? "declined" : entry.not_served ? "not served" : nullptr;
            if (outcome) {
                why = std::string(NeuralOpName(op)) + " in " + entry.layer + " was " + outcome + " (" + entry.reason +
                      "): " + entry.detail;
                return false;
            }
            if (entry.ran > 0 && entry.provider_id != provider_id) {
                why = std::string(NeuralOpName(op)) + " in " + entry.layer + " ran on " + entry.provider_id + ", not on " +
                      provider_id;
                return false;
            }
            ran += entry.ran;
        }
        if (ran == 0) {
            why = std::string(NeuralOpName(op)) + " never reached a provider: the run's entry point computed it on "
                  "ArrayFire without asking";
            return false;
        }
    }
    return true;
}

// The ArrayFire CPU backend for the reference, then the device again
class ReferenceOnArrayFireCpu {
public:
    ReferenceOnArrayFireCpu() : backend_(af::getActiveBackend()), device_(af::getDevice()) {}
    ~ReferenceOnArrayFireCpu() { Leave(); }
    ReferenceOnArrayFireCpu(const ReferenceOnArrayFireCpu&) = delete;
    ReferenceOnArrayFireCpu& operator=(const ReferenceOnArrayFireCpu&) = delete;

    bool Enter(std::string& error) {
        try {
            af::setBackend(AF_BACKEND_CPU);
            entered_ = true;
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }
    void Leave() {
        if (!entered_) return;
        entered_ = false;
        try {
            af::setBackend(backend_);
            af::setDevice(device_);
        } catch (...) {
        }
    }

private:
    af::Backend backend_;
    int device_;
    bool entered_ = false;
};

// The largest difference of `got` from `want`, relative to want's largest
// magnitude, over every output, computed on the active backend (ArrayFire's
// CPU). `problem` is set for an output that is missing, of another size, or
// not finite; `reference_problem` for a reference that is not finite.
struct Comparison {
    double largest = 0.0;
    std::string worst;
    std::string problem;
    std::string reference_problem;
};

Comparison Compare(const HostTensors& got, const HostTensors& want) {
    Comparison comparison;
    for (const auto& [name, reference] : want) {
        const auto found = got.find(name);
        if (found == got.end()) {
            comparison.problem = "the device gave no " + name;
            return comparison;
        }
        const size_t count = reference.values.size();
        if (found->second.values.size() != count) {
            comparison.problem = name + " has " + std::to_string(found->second.values.size()) + " values on the device and " +
                                 std::to_string(count) + " in the reference";
            return comparison;
        }
        if (count == 0) continue;
        const af::array a(static_cast<dim_t>(count), found->second.values.data());
        const af::array b(static_cast<dim_t>(count), reference.values.data());
        if (af::anyTrue<bool>(af::isNaN(b) || af::isInf(b))) {
            comparison.reference_problem = "the reference " + name + " is not finite";
            return comparison;
        }
        if (af::anyTrue<bool>(af::isNaN(a) || af::isInf(a))) {
            comparison.problem = name + " is not finite on the device";
            return comparison;
        }
        const double difference = af::max<float>(af::abs(a - b));
        const double scale = (std::max)(1e-6, static_cast<double>(af::max<float>(af::abs(b))));
        const double relative = difference / scale;
        if (comparison.worst.empty() || relative > comparison.largest) {
            comparison.largest = relative;
            comparison.worst = name;
        }
    }
    return comparison;
}

std::string Words(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g", value);
    return text;
}

// The device probe (y = 2x): exact, compared on the device
bool RunDeviceProbe(const NeuralOpRequest& request, std::string& why) {
    const HostTensor x = Random({request.elements}, 91, 1.0f);
    const Tensor input = OnActiveBackend(x);
    std::vector<Tensor> outputs;
    const bool ran = DispatchNeuralProviderOp(request, "device probe", [&](INeuralNetworkProvider& provider) {
        return ExecuteNeuralOpOnDevice(provider, request, {&input}, {{request.elements}}, outputs);
    });
    if (!ran) return true;  // the tally says why
    if (outputs.size() != 1 || outputs[0].NumElements() != request.elements) {
        why = "the device probe gave no output of " + std::to_string(request.elements) + " values";
        return false;
    }
    const float error = af::max<float>(af::abs(outputs[0].GetSemanticArray() - 2.0f * input.GetSemanticArray()));
    if (error != 0.0f) {
        why = "the device probe is not exact: y differs from 2x by up to " + Words(error);
        return false;
    }
    return true;
}

void Decide(ComputePathCheck& check, ComputePathCheckResult result, const char* stage, std::string detail) {
    check.result = result;
    check.stage = stage;
    check.detail = std::move(detail);
    if (result == ComputePathCheckResult::Failed)
        check.reason = BackendFallbackReasonName(BackendFallbackReason::ProviderFailedVerification);
}

bool ProviderUnavailableHere(BackendFallbackReason reason) {
    return reason == BackendFallbackReason::NvidiaProviderUnavailable ||
           reason == BackendFallbackReason::OpenclProviderUnavailable ||
           reason == BackendFallbackReason::OneapiProviderUnavailable;
}

void Check(const DeclaredComputePath& entry, const NeuralDeviceTarget& target, ComputePathCheck& check) {
    if (!ComputePathRunsOnProvider(entry)) {
        Decide(check, ComputePathCheckResult::NotChecked, "contract",
               "the entry names no provider that exists today: " + std::string(DeclaredComputePathName(entry)) +
                   " is its path");
        return;
    }
    if (entry.device != target.platform) {
        Decide(check, ComputePathCheckResult::NotChecked, "device",
               std::string("the entry is for ") + NeuralDevicePlatformName(entry.device) + " devices, the target is " +
                   NeuralDevicePlatformName(target.platform) + " device " + std::to_string(target.device_id));
        return;
    }
    NeuralDeviceTarget thread;
    std::string error;
    if (!QueryArrayFireNeuralTarget(thread, error) || !SameNeuralDeviceTarget(thread, target)) {
        Decide(check, ComputePathCheckResult::NotChecked, "device",
               error.empty() ? std::string("ArrayFire's active device is ") + NeuralDevicePlatformName(thread.platform) +
                                   " device " + std::to_string(thread.device_id) + ", not the device to check"
                             : "ArrayFire's active device could not be read: " + error);
        return;
    }
    const std::vector<NeuralOpRequest> requests = ReferenceProviderRequests(entry, target);
    const FamilySample family = SampleOf(entry.family);
    if (requests.empty() || family.ops.empty()) {
        Decide(check, ComputePathCheckResult::NotChecked, "contract", "the entry has no reference request to check");
        return;
    }

    // A provider serves the device, and it is the entry's
    std::shared_ptr<INeuralNetworkProvider> provider;
    for (const auto& serving : NeuralProviderRegistry::Instance().ListServing(target))
        if (std::string_view(entry.provider_id) == serving->ProviderId()) provider = serving;
    if (!provider) {
        const NeuralProviderAbsence absence = WhyNoNeuralProviderServes(target, requests.front().op);
        check.result = ComputePathCheckResult::Absent;
        check.reason = BackendFallbackReasonName(absence.reason);
        check.stage = "contract";
        check.detail = absence.Sentence();
        return;
    }

    // It takes every reference request, and the registry finds it for each
    for (const NeuralOpRequest& request : requests) {
        const NeuralCapability capability = provider->QueryCapability(request);
        if (!capability.supported && ProviderUnavailableHere(capability.reason)) {
            // Registered, and has no use of this device (no GPU of its own here)
            check.result = ComputePathCheckResult::Absent;
            check.reason = BackendFallbackReasonName(capability.reason);
            check.stage = "contract";
            check.detail = capability.detail;
            return;
        }
        if (!capability.supported) {
            Decide(check, ComputePathCheckResult::Failed, "contract",
                   std::string(entry.provider_id) + " declines " + NeuralOpName(request.op) + " at the reference size (" +
                       BackendFallbackReasonName(capability.reason) + "): " + capability.detail);
            return;
        }
        const auto found = NeuralProviderRegistry::Instance().FindSupporting(request);
        if (found && std::string_view(entry.provider_id) != found->ProviderId()) {
            Decide(check, ComputePathCheckResult::NotChecked, "path",
                   std::string(found->ProviderId()) + " takes " + NeuralOpName(request.op) +
                       " first on this device, so the entry's provider is not what runs");
            return;
        }
    }

    // The sample on the device: a provider failure stops it (Fail policy),
    // and the tally must show the entry's provider ran each op
    Sample sample;
    HostTensors on_device;
    {
        const ScopedNeuralProviderFailurePolicy fail(NeuralProviderFailurePolicy::Fail);
        const NeuralDispatchTally tally;
        try {
            if (family.run) {
                on_device = family.run(entry.reference, sample, true);
            } else if (std::string why; !RunDeviceProbe(requests.front(), why)) {
                Decide(check, ComputePathCheckResult::Failed, "parity", why);
                return;
            }
        } catch (const std::exception& e) {
            Decide(check, ComputePathCheckResult::Failed, "sample", e.what());
            return;
        } catch (...) {
            Decide(check, ComputePathCheckResult::Failed, "sample", "the sample threw an unknown exception");
            return;
        }
        if (std::string why; !RanOnProvider(tally, family.ops, target.platform, entry.provider_id, why)) {
            Decide(check, ComputePathCheckResult::Failed, "path", why);
            return;
        }
    }
    if (!family.run) {
        check.result = ComputePathCheckResult::Verified;
        return;
    }

    // The same code on ArrayFire's CPU backend, where no provider runs
    ReferenceOnArrayFireCpu reference;
    if (!reference.Enter(error)) {
        Decide(check, ComputePathCheckResult::NotChecked, "reference",
               "ArrayFire's CPU backend could not be used for the reference: " + error);
        return;
    }
    try {
        HostTensors on_cpu;
        {
            const NeuralDispatchTally tally;
            on_cpu = family.run(entry.reference, sample, false);
            for (const auto& ran : tally.Entries()) {
                if (ran.ran == 0) continue;
                Decide(check, ComputePathCheckResult::NotChecked, "reference",
                       ran.provider_id + " ran " + ran.op + " on the CPU, so the reference is not ArrayFire's");
                return;
            }
        }
        const Comparison comparison = Compare(on_device, on_cpu);
        if (!comparison.reference_problem.empty()) {
            Decide(check, ComputePathCheckResult::NotChecked, "reference", comparison.reference_problem);
            return;
        }
        if (!comparison.problem.empty()) {
            Decide(check, ComputePathCheckResult::Failed, "parity", comparison.problem);
            return;
        }
        check.largest_difference = comparison.largest;
        if (comparison.largest > kComputePathCheckTolerance) {
            Decide(check, ComputePathCheckResult::Failed, "parity",
                   comparison.worst + " differs from ArrayFire's CPU backend by " + Words(comparison.largest) +
                       " of its largest value (at most " + Words(kComputePathCheckTolerance) + " is accepted)");
            return;
        }
    } catch (const std::exception& e) {
        Decide(check, ComputePathCheckResult::NotChecked, "reference",
               std::string("the reference on ArrayFire's CPU backend failed: ") + e.what());
        return;
    }
    check.result = ComputePathCheckResult::Verified;
}

// ---- The fused small networks' speed beside ArrayFire -----------------------
// Measured after the fused MLP check passed (the compute path standard's
// per-device size limits, TOFIX116): where the fused kernels' time, which
// grows with rows x weights, meets ArrayFire's, which stays nearly flat. The
// Engine scales it per consumer (fused_work_limit.h) against whole runs.

// One network: 64 inputs, two hidden layers of `hidden` with ReLU, 16
// outputs, at 256 rows. The widths put a call near 2, 8, 16 and 32 million
// rows x weights (256 x (64h + h^2 + 16h)).
constexpr unsigned kSpeedRows = 256;
constexpr unsigned kSpeedInputs = 64;
constexpr unsigned kSpeedOutputs = 16;
constexpr unsigned kSpeedHidden[] = {56, 141, 213, 316};
// Each path's timing at each size, twice (the faster kept): about 0.6 s in all
constexpr double kSpeedBudgetMs = 35.0;
constexpr int kSpeedLeastSteps = 4;

uint64_t SpeedWork(unsigned hidden) {
    const uint64_t h = hidden;
    return kSpeedRows * (kSpeedInputs * h + h * h + h * kSpeedOutputs);
}

// The mean time of one `step` in milliseconds: two steps first (kernels
// compiled, memory taken), then steps until the budget is spent
template <typename Step>
double StepMilliseconds(const Step& step) {
    step();
    step();
    int steps = 0;
    const auto start = std::chrono::steady_clock::now();
    double spent = 0.0;
    do {
        step();
        ++steps;
        spent = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    } while (steps < kSpeedLeastSteps || spent < kSpeedBudgetMs);
    return spent / steps;
}

// One size: the step on the provider and as the layers on ArrayFire. The
// point's fused time stays 0 when the provider does not take the size.
FusedSpeedPoint MeasureSpeedAt(unsigned hidden, FusedSpeedMeasure& measure) {
    FusedSpeedPoint point;
    point.work = SpeedWork(hidden);
    SequentialModel model;
    model.Add<LinearModule>(kSpeedInputs, hidden, true);
    model.Add<ReLUModule>();
    model.Add<LinearModule>(hidden, hidden, true);
    model.Add<ReLUModule>();
    model.Add<LinearModule>(hidden, kSpeedOutputs, true);
    model.SetTraining(true);
    FusedMlpCall forward;
    forward.networks = {0};
    forward.rows = kSpeedRows;
    forward.keep = true;
    FusedMlpCall backward = forward;
    backward.op = NeuralOp::MlpBackward;
    backward.keep = false;
    FusedMlp::Planned planned = FusedMlp::PlanFor({&model}, {forward, backward}, false);
    if (planned.networks.empty()) {
        if (measure.note.empty())
            measure.note = "the provider does not take " + std::to_string(point.work) +
                           " rows x weights: " + planned.plan.refusal.text;
        return point;
    }
    FusedMlp& fused = *planned.networks.front();
    const Tensor x = OnActiveBackend(Random({kSpeedRows, kSpeedInputs}, 101, 1.0f));
    const Tensor dy = OnActiveBackend(Random({kSpeedRows, kSpeedOutputs}, 102, 0.1f));
    // A training step's calls, synchronised once at its end as a step is
    const auto on_provider = [&]() {
        fused.Forward(x, true);
        fused.BackwardIntoLayers(dy, false);
        af::sync();
    };
    const auto on_arrayfire = [&]() {
        model.Forward(x);
        model.Backward(dy);
        af::sync();
    };
    double fused_ms = 0.0, arrayfire_ms = 0.0;
    for (int round = 0; round < 2; ++round) {
        const double f = StepMilliseconds(on_provider);
        const NeuralDispatchTally tally;
        const double a = StepMilliseconds(on_arrayfire);
        for (const auto& entry : tally.Entries())
            if (entry.ran > 0)  // not a size the provider declined: the whole measure is void
                throw std::logic_error(entry.provider_id + " ran " + entry.op +
                                       " in the layers' own path, so ArrayFire's time is not ArrayFire's");
        fused_ms = round == 0 ? f : (std::min)(fused_ms, f);
        arrayfire_ms = round == 0 ? a : (std::min)(arrayfire_ms, a);
    }
    point.fused_ms = fused_ms;
    point.arrayfire_ms = arrayfire_ms;
    return point;
}

void MeasureFusedSpeed(ComputePathCheck& check) {
    FusedSpeedMeasure& measure = check.fused_speed;
    const auto started = std::chrono::steady_clock::now();
    try {
        for (const unsigned hidden : kSpeedHidden) {
            FusedSpeedPoint point;
            try {
                point = MeasureSpeedAt(hidden, measure);
            } catch (const std::runtime_error& e) {
                // A fused call that did not run at this size: the provider
                // does not take it (the dispatch said why)
                point = FusedSpeedPoint{SpeedWork(hidden), 0.0, 0.0};
                if (measure.note.empty()) measure.note = e.what();
            }
            measure.points.push_back(point);
            if (point.fused_ms == 0.0) break;  // larger sizes are not taken either
        }
        DecideFusedSpeed(measure);
        if (measure.bound == FusedSpeedMeasure::Bound::None && measure.note.empty())
            measure.note = "no size was timed on both paths";
    } catch (const std::exception& e) {
        measure = FusedSpeedMeasure{};
        measure.note = std::string("not measured: ") + e.what();
    } catch (...) {
        measure = FusedSpeedMeasure{};
        measure.note = "not measured: an unknown exception";
    }
    measure.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

}  // namespace

const char* FusedSpeedBoundName(FusedSpeedMeasure::Bound bound) {
    switch (bound) {
        case FusedSpeedMeasure::Bound::Crossed: return "crossed";
        case FusedSpeedMeasure::Bound::FasterAtEverySize: return "faster_at_every_size";
        case FusedSpeedMeasure::Bound::SlowerAtEverySize: return "slower_at_every_size";
        case FusedSpeedMeasure::Bound::None: return "none";
    }
    return "none";
}

void DecideFusedSpeed(FusedSpeedMeasure& measure) {
    measure.bound = FusedSpeedMeasure::Bound::None;
    measure.faster_up_to = 0;
    const FusedSpeedPoint* before = nullptr;  // the last timed size where the fused kernels were faster
    for (const FusedSpeedPoint& point : measure.points) {
        if (point.fused_ms <= 0.0 || point.arrayfire_ms <= 0.0) continue;
        if (point.fused_ms < point.arrayfire_ms) {
            before = &point;
            continue;
        }
        if (!before) {
            measure.bound = FusedSpeedMeasure::Bound::SlowerAtEverySize;
            measure.faster_up_to = point.work;
            return;
        }
        // Where fused - ArrayFire reaches 0, linearly in work between the two
        const double lead = before->arrayfire_ms - before->fused_ms;      // > 0
        const double lag = point.fused_ms - point.arrayfire_ms;           // >= 0
        const double span = static_cast<double>(point.work - before->work);
        measure.bound = FusedSpeedMeasure::Bound::Crossed;
        measure.faster_up_to = before->work + static_cast<uint64_t>(span * lead / (lead + lag));
        return;
    }
    if (before) {
        measure.bound = FusedSpeedMeasure::Bound::FasterAtEverySize;
        measure.faster_up_to = before->work;
    }
}

const char* ComputePathCheckResultName(ComputePathCheckResult result) {
    switch (result) {
        case ComputePathCheckResult::Verified: return "verified";
        case ComputePathCheckResult::Failed: return "failed";
        case ComputePathCheckResult::Absent: return "absent";
        case ComputePathCheckResult::NotChecked: return "not_checked";
    }
    return "not_checked";
}

ComputePathCheck QualifyDeclaredComputePath(const DeclaredComputePath& entry, const NeuralDeviceTarget& target) {
    const auto started = std::chrono::steady_clock::now();
    ComputePathCheck check;
    check.family = entry.family;
    check.device = target.platform;
    check.provider_id = entry.provider_id;
    check.status = entry.status;
    try {
        if (const auto module = provider_modules::DescribeNeuralProviderModule(target.platform)) {
            check.module_file = module->file_name;
            check.module_version = module->version;
            check.module_abi = module->abi;
            check.module_sha256 = module->sha256;
        }
        Check(entry, target, check);
    } catch (const std::exception& e) {
        Decide(check, ComputePathCheckResult::NotChecked, "contract", std::string("the check could not run: ") + e.what());
    } catch (...) {
        Decide(check, ComputePathCheckResult::NotChecked, "contract", "the check could not run");
    }
    if (check.result == ComputePathCheckResult::Verified) {
        check.stage.clear();
        check.reason.clear();
    }
    check.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (entry.family == GpuOperationFamily::FusedMlp && check.result == ComputePathCheckResult::Verified)
        MeasureFusedSpeed(check);
    return check;
}

}  // namespace cyxwiz
