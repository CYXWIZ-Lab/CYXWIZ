#include "dense_chain_runner.h"

#include "compute_path_part.h"

#include <cyxwiz/neural_provider_dispatch.h>

#include <spdlog/spdlog.h>

#include <stdexcept>

namespace cyxwiz {

namespace {

// Whether two chain descriptions are the same chain
bool SameChain(const NeuralOpRequest& a, const NeuralOpRequest& b) {
    if (a.mlp_layers != b.mlp_layers) return false;
    for (size_t l = 0; l < a.mlp_layers; ++l) {
        if (a.mlp_widths[l] != b.mlp_widths[l] || a.mlp_activations[l] != b.mlp_activations[l]) return false;
        if (a.mlp_activations[l] == NeuralActivation::LeakyRelu && a.mlp_negative_slope != b.mlp_negative_slope)
            return false;
        if (a.mlp_activations[l] == NeuralActivation::Elu && a.mlp_elu_alpha != b.mlp_elu_alpha) return false;
    }
    return a.mlp_widths[a.mlp_layers] == b.mlp_widths[b.mlp_layers];
}

std::string Count(uint64_t n, const char* what) {
    return std::to_string(n) + " " + what + (n == 1 ? "" : "s");
}

}  // namespace

DenseChainRunner::DenseChainRunner(SequentialModel& model, const TrainingConfiguration& config,
                                   const DenseChainPlan& plan, const std::vector<BuiltModuleProvenance>& provenance)
    : model_(model) {
    const auto module_of = [&provenance](size_t compiled) -> std::optional<size_t> {
        for (const auto& p : provenance)
            if (p.compiled_layer_index == compiled) return p.module_index;
        return std::nullopt;
    };
    for (const DenseChain& planned : plan.chains) {
        if (!planned.fused) continue;
        Chain c;
        c.planned = planned;
        c.names = DenseChainNames(config, planned);
        // Its modules: one per compiled layer, consecutive
        bool consecutive = true;
        std::optional<size_t> previous;
        for (size_t compiled : planned.layers) {
            const auto module = module_of(compiled);
            if (!module || (previous && *module != *previous + 1)) {
                consecutive = false;
                break;
            }
            if (!previous) c.first = *module;
            previous = module;
        }
        if (!consecutive || !previous) {
            c.why = "the model's modules for " + c.names + " are not one run of Dense layers and activations";
        } else {
            c.end = *previous + 1;
            NeuralOpRequest built;
            std::string why;
            if (!FusedMlp::DescribeChain(model_, c.first, c.end, built, why)) {
                c.why = "the model's modules for " + c.names + " are not a chain: " + why;
            } else if (!SameChain(built, planned.chain)) {
                c.why = "the model's modules for " + c.names + " are not the planned chain";
            } else {
                // dX only where modules before the chain need it
                c.planned.input_gradient = c.first > 0;
                FusedMlp::Planned fused = FusedMlp::PlanModules(model_, c.first, c.end, c.planned.Calls());
                if (fused.networks.empty()) c.why = fused.plan.refusal.text;
                else c.fused = std::move(fused.networks.front());
            }
        }
        if (!c.fused)
            spdlog::warn("TrainingExecutor: {} run on ArrayFire, not fused: {}", c.names, c.why);
        else
            spdlog::info("TrainingExecutor: {} run as one fused call ({}), modules {}-{}", c.names,
                         c.fused->ProviderId(), c.first, c.end - 1);
        chains_.push_back(std::move(c));
    }
}

DenseChainRunner::~DenseChainRunner() = default;

size_t DenseChainRunner::FusedChains() const {
    size_t n = 0;
    for (const auto& c : chains_) n += c.fused ? 1 : 0;
    return n;
}

bool DenseChainRunner::Pending() const {
    for (const auto& c : chains_)
        if (c.ran) return true;
    return false;
}

bool DenseChainRunner::TakesBatch(const Chain& c, const Tensor& x) {
    const auto& shape = x.Shape();
    return shape.size() == 2 && shape[1] == c.planned.chain.mlp_widths[0] && shape[0] > 0 &&
           shape[0] <= c.planned.rows && x.GetDataType() == DataType::Float32;
}

void DenseChainRunner::Latch(const std::exception& error) {
    latched_ = true;
    latched_why_ = error.what();
    spdlog::warn("TrainingExecutor: the fused Dense layers failed ({}); they run on ArrayFire for the rest of the run",
                 latched_why_);
}

Tensor DenseChainRunner::RunForward(Chain& c, const Tensor& x) {
    return model_.TraceModules(false, c.first, c.end, x, [&]() { return c.fused->Forward(x, true); });
}

Tensor DenseChainRunner::RunBackward(Chain& c, const Tensor& grad) {
    return model_.TraceModules(true, c.first, c.end, grad,
                               [&]() { return c.fused->BackwardIntoLayers(grad, c.planned.input_gradient); });
}

bool DenseChainRunner::Training() const {
    for (const auto& c : chains_)
        if (c.fused) return model_.GetModule(c.first)->IsTraining();
    return false;
}

void DenseChainRunner::NoteStoodAside(uint64_t& count) {
    for (auto& c : chains_) c.ran = false;
    if (Training()) ++count;
}

Tensor DenseChainRunner::Forward(const Tensor& input) {
    for (auto& c : chains_) c.ran = false;
    if (FusedChains() == 0) return model_.Forward(input);
    const bool observed = model_.HasForwardObserver();
    const Tensor* x = &input;
    Tensor current;
    size_t position = 0;
    bool any = false;
    bool stood_aside_observed = false;  // counted once a step, not once a chain
    for (auto& c : chains_) {
        if (!c.fused) continue;
        if (position < c.first) {
            current = model_.ForwardModules(*x, position, c.first);
            x = &current;
        }
        position = c.end;
        // The fused path is a training step's: evaluation runs the layers
        if (model_.GetModule(c.first)->IsTraining()) {
            bool fuse = !latched_;  // after a failure: ArrayFire (the record says so)
            if (fuse && observed) {
                if (!stood_aside_observed) ++stood_aside_observed_;
                stood_aside_observed = true;
                fuse = false;
            } else if (fuse && !TakesBatch(c, *x)) {
                ++stood_aside_shape_;
                fuse = false;
            }
            if (fuse) {
                try {
                    current = RunForward(c, *x);
                    x = &current;
                    c.ran = true;
                    any = true;
                    continue;
                } catch (const std::exception& e) {
                    if (IsNeuralProviderRouteError(e)) throw;  // Strict: the run stops
                    Latch(e);
                }
            }
        }
        current = model_.ForwardModules(*x, c.first, c.end);
        x = &current;
    }
    if (any) ++fused_steps_;
    if (position < model_.Size()) return model_.ForwardModules(*x, position, model_.Size());
    return x == &input ? input : current;
}

Tensor DenseChainRunner::Backward(const Tensor& grad_output, size_t lowest) {
    if (!Pending()) {
        Tensor grad = model_.BackwardModules(grad_output, lowest, model_.Size());
        return lowest == 0 ? grad : Tensor();
    }
    const Tensor* g = &grad_output;
    Tensor current;
    size_t position = model_.Size();
    for (auto it = chains_.rbegin(); it != chains_.rend(); ++it) {
        Chain& c = *it;
        if (!c.ran) continue;  // its modules ran: they go back with the others
        if (c.end <= lowest) {  // nothing in it, or before it, trains
            c.ran = false;
            continue;
        }
        if (c.end < position) {
            current = model_.BackwardModules(*g, c.end, position);
            g = &current;
        }
        position = c.first;
        c.ran = false;
        try {
            current = RunBackward(c, *g);
            g = &current;
            continue;
        } catch (const std::exception& e) {
            if (IsNeuralProviderRouteError(e)) throw;
            Latch(e);
        }
        // The layers keep nothing of the fused forward: run it again through
        // them, then their backward
        (void)model_.ForwardModules(c.fused->KeptInput(), c.first, c.end);
        current = model_.BackwardModules(*g, c.first, c.end);
        g = &current;
    }
    if (lowest > 0) {
        if (position > lowest) (void)model_.BackwardModules(*g, lowest, position);
        return Tensor();
    }
    if (position > 0) return model_.BackwardModules(*g, 0, position);
    return g == &grad_output ? grad_output : current;
}

ComputePathPart DenseChainRunner::Part(const NeuralDispatchTally& tally, DeviceType device) const {
    ComputePathPart part;
    part.what = "Dense layers";
    part.family = GpuOperationFamilyName(GpuOperationFamily::DenseMatmul);
    part.arrayfire = "ArrayFire, layer by layer";
    std::string provider;
    for (const auto& c : chains_)
        if (c.fused && provider.empty()) provider = c.fused->ProviderId();
    for (const NeuralOp op : {NeuralOp::MlpForward, NeuralOp::MlpBackward}) {
        const NeuralDispatchTally::Entry* entry = tally.Find("fused MLP", op, device);
        if (!entry) continue;
        part.ran += entry->ran;
        part.declined += entry->declined;
        part.failed += entry->failed;
        part.not_served += entry->not_served;
        if (entry->ran == 0 || !entry->reason.empty()) {
            if (part.reason.empty()) part.reason = entry->reason;
            if (part.detail.empty()) part.detail = entry->detail;
        }
    }
    // What ran on ArrayFire, and why: chains, then training steps
    std::vector<std::string> aside;
    for (const auto& c : chains_)
        if (!c.fused) aside.push_back(c.names + " on ArrayFire: " + c.why);
    if (stood_aside_observed_ > 0)
        aside.push_back(Count(stood_aside_observed_, "training step") + " on ArrayFire while a layer observer was set");
    if (stood_aside_shape_ > 0)
        aside.push_back(Count(stood_aside_shape_, "call") + " on ArrayFire for a batch the chain does not take");
    if (stood_aside_sparse_ > 0)
        aside.push_back(Count(stood_aside_sparse_, "batch") + " with sparse features on ArrayFire");
    std::string words;
    for (const auto& a : aside) words += (words.empty() ? "" : "; ") + a;
    if (latched_) {
        part.provider_id = provider;
        if (part.detail.empty()) part.detail = latched_why_;
        MarkProviderLatched(part);
        if (!words.empty()) part.detail += "; " + words;
        return part;
    }
    if (part.ran > 0) {
        part.provider_id = provider;
        part.mixed = !aside.empty() || part.declined + part.failed + part.not_served > 0;
    } else if (fused_steps_ == 0 && aside.empty() && part.declined + part.failed + part.not_served == 0) {
        part.idle = true;  // no training step ran
        part.detail = "no training step ran";
        return part;
    }
    if (!words.empty()) part.detail = part.detail.empty() ? words : part.detail + "; " + words;
    return part;
}

}  // namespace cyxwiz
