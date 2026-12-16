// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// A SequentialModel that is a small chain of Dense layers and activations,
// or such a run of modules inside a larger model, run as whole-network
// kernels on the active device's neural provider (NeuralOp::MlpForward /
// MlpBackward): one launch forward, and one backward for the parameters'
// gradients and dX together (BackwardIntoLayers) or one for each, instead of
// several per layer. The model keeps its parameters; each call reads them from the
// chain's Dense layers, so optimizer steps on the model apply. Gradients are
// named as the model names them ("layer<i>.weight").

#include "api_export.h"
#include "neural_provider.h"
#include "tensor.h"

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class SequentialModel;

// One kind of call a run sends to its networks (FusedMlp::PlanFor), at the
// most rows it sends it with: the provider is asked about each before the
// run, so a call it would decline is known before the first one is sent.
// Rows are a maximum: every limit a provider sets on the rows is one, so the
// same call with fewer rows (a short last minibatch) is taken too.
struct FusedMlpCall {
    std::vector<size_t> networks;     // the plan's networks the call runs: one, or two in one launch
    NeuralOp op = NeuralOp::MlpForward;
    size_t rows = 1;
    bool keep = false;                // MlpForward: kept for a backward
    bool parameter_gradients = true;  // MlpBackward: the parameters' gradients
    bool input_gradient = false;      // MlpBackward: the input's gradient
};

class CYXWIZ_API FusedMlp {
public:
    ~FusedMlp();
    FusedMlp(const FusedMlp&) = delete;
    FusedMlp& operator=(const FusedMlp&) = delete;

    // Why For gave no fused form. The three causes are told apart:
    //  - the model is not a fusable chain: `text` says what is in the way;
    //  - a provider serves the device and declines this network: `text` names
    //    it and gives its reason, `reason` is its reason code;
    //  - no provider serves the device: `no_provider` is set, `absence` is
    //    WhyNoNeuralProviderServes' answer (not built, not installed, another
    //    ABI, turned off, or none offered), `reason` its code, and `text` its
    //    name with what to do.
    struct Refusal {
        std::string text;
        std::string reason;  // BackendFallbackReasonName; empty for a chain that is not fusable
        bool no_provider = false;
        NeuralProviderAbsence absence;
    };

    // How networks that run together (PPO's policy and value networks, SAC's
    // actor and critics) compute for a whole run, decided once before it from
    // every call it will send (FusedMlpCall):
    //  - Together: a provider takes every call as sent, two networks in one
    //    launch where a call has two;
    //  - OneByOne: it declines a call with two networks and takes each of
    //    them alone, so the run sends them one by one (only when asked for);
    //  - ArrayFire: a call is declined, or the networks are not chains, or no
    //    provider serves the device: their layers run on ArrayFire, for why.
    struct Plan {
        enum class Launch { Together, OneByOne, ArrayFire };
        Launch launch = Launch::ArrayFire;
        std::string provider_id;    // Together, OneByOne: the provider asked
        Refusal refusal;            // ArrayFire: why
        std::string detail;         // a provider declined a call: its own reason
        std::vector<size_t> refused;  // the networks the refusal is about
        NeuralOpRequest declined;   // the call no provider took (a provider's refusal)
    };
    // Each network's chain is a NeuralOpRequest's mlp_layers, mlp_widths,
    // mlp_activations, mlp_negative_slope and mlp_elu_alpha; every call is
    // asked of the registry for `target`. Asks nothing else and tells no one
    // (Compile's forecast, before a run).
    static Plan PlanChains(const std::vector<NeuralOpRequest>& chains, const std::vector<FusedMlpCall>& calls,
                           const NeuralDeviceTarget& target, bool one_by_one);
    // The plan for `models` on the active device, with their fused forms
    // unless it is ArrayFire (one per model, in order). A model that is not
    // a Dense/activation chain (another layer, a layer without bias, two
    // activations in a row) is refused before any provider is asked. When a
    // provider declined a call, the thread's dispatch observer is told
    // (layer "fused MLP").
    struct Planned {
        Plan plan;
        std::vector<std::unique_ptr<FusedMlp>> networks;
    };
    static Planned PlanFor(const std::vector<SequentialModel*>& models, const std::vector<FusedMlpCall>& calls,
                           bool one_by_one);

    // The fused form of `model` alone on the active device, planned for one
    // row forward and backward (PlanFor), or null with the reason: not a
    // chain, outside the provider's limits (at most 8 layers, inputs up to
    // 1024, layers up to 512 units), or no provider serves it on this device.
    static std::unique_ptr<FusedMlp> For(SequentialModel& model, Refusal& refusal);
    // The same, with the reason in words only.
    static std::unique_ptr<FusedMlp> For(SequentialModel& model, std::string& why);

    // Modules [first, end) of `model` as one network: a chain inside a larger
    // model (a supervised model's Dense layers between other layers), planned
    // as PlanFor plans a whole model, for `calls` (each call's networks are
    // {0}). Its gradients are named as the model names them
    // ("layer<i>.weight", i the module's index in `model`).
    static Planned PlanModules(SequentialModel& model, size_t first, size_t end,
                               const std::vector<FusedMlpCall>& calls);
    // The chain of modules [first, end) as a request's mlp_layers,
    // mlp_widths, mlp_activations, mlp_negative_slope and mlp_elu_alpha; false
    // with what is in the way when they are not a chain PlanModules takes.
    static bool DescribeChain(SequentialModel& model, size_t first, size_t end, NeuralOpRequest& chain,
                              std::string& why);

    // Y [rows, outputs] for X [rows, inputs]. `keep` keeps what Backward
    // needs. Each call goes through DispatchNeuralProviderOp (the run's
    // dispatch observer sees it, layer "fused MLP"). Throws
    // std::runtime_error when the call did not run (the provider failed or
    // declined it): the caller then runs the model's layers. Under the Fail
    // provider policy (a Strict run) a failure throws NeuralProviderRouteError
    // instead, which the caller lets through.
    Tensor Forward(const Tensor& x, bool keep);
    // The parameters' gradients for dY [rows, outputs] after a kept
    // Forward, each summed over the rows. Throws as Forward does.
    std::map<std::string, Tensor> Backward(const Tensor& dy);
    // The input's gradient dX [rows, inputs] for dY after a kept Forward,
    // without the parameters' (SAC's actor loss reaches the action through
    // the critics' input). Throws as Forward does.
    Tensor InputGradient(const Tensor& dy);
    // The backward of a kept Forward as the network's own layers run it, in
    // one launch: each Dense layer's gradients go into the layer
    // (LinearModule::SetGradients; the model's GetGradients reports them),
    // and the input's gradient dX [rows, inputs] comes back when
    // `input_gradient`, else a default Tensor, with no shape (a chain at a model's input,
    // whose dX nothing reads). Throws as Forward does; the layers keep the
    // gradients they had when it throws.
    Tensor BackwardIntoLayers(const Tensor& dy, bool input_gradient);
    // The input the last kept Forward read (empty before one): a caller whose
    // backward failed runs the layers again on it.
    const Tensor& KeptInput() const;

    // Two networks over the same X in one launch forward and two backward
    // for both (PPO's policy and value networks): the same results as each
    // one's Forward and Backward. Both on one provider; throws as Forward.
    using Gradients = std::map<std::string, Tensor>;
    static std::pair<Tensor, Tensor> ForwardPair(FusedMlp& first, FusedMlp& second, const Tensor& x, bool keep);
    // After a kept ForwardPair of the same two
    static std::pair<Gradients, Gradients> BackwardPair(FusedMlp& first, const Tensor& dy_first, FusedMlp& second,
                                                        const Tensor& dy_second);
    // Each one's InputGradient, in one launch (SAC's twin critics)
    static std::pair<Tensor, Tensor> InputGradientPair(FusedMlp& first, const Tensor& dy_first, FusedMlp& second,
                                                       const Tensor& dy_second);

    // The provider its plan found to run it ("cyxwiz.nvidia-cublas-cell"). Each
    // call asks the dispatch again; with two providers on one platform a
    // forward and its backward could run on different ones (the kept forward
    // follows the request contract, so either can read it).
    std::string ProviderId() const;

private:
    struct Impl;
    explicit FusedMlp(std::unique_ptr<Impl> impl);
    // The chain of modules [first, end) of `model` and the names of its
    // parameters, or null with why
    static std::unique_ptr<Impl> ChainOf(SequentialModel& model, size_t first, size_t end, std::string& why);
    // The plan of PlanFor for chains already read
    static Planned PlanImpls(std::vector<std::unique_ptr<Impl>> impls, const std::vector<FusedMlpCall>& calls,
                             bool one_by_one);
    // The backward's outputs: the parameters' gradients, then the input's
    std::vector<Tensor> RunBackward(const Tensor& dy, bool parameters, bool input);
    static std::vector<Tensor> RunBackwardPair(FusedMlp& first, const Tensor& dy_first, FusedMlp& second,
                                               const Tensor& dy_second, bool parameters);
    std::unique_ptr<Impl> impl_;
};

}  // namespace cyxwiz
