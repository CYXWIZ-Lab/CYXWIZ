#pragma once

// Runs a supervised model's fused chains of Dense layers in training
// (TOFIX116 S5 item 3): the chains dense_chain_plan.h planned, on the model
// the run built. SequentialExecutableModel hands it its Forward and Backward
// (SetDenseChains); the modules between and after the chains run as they
// always do (SequentialModel::ForwardModules / BackwardModules).
//
// A call stands aside, and every layer runs on ArrayFire, when:
//  - a layer observer is set (Studio Debugger, layer capture, Explain), or
//    the model's forward observer (training health's validation pass);
//  - the batch has sparse features (the model's own sparse path runs it);
//  - the model is not training (validation, evaluation, inference): the
//    fused path is a training step's;
//  - the batch is not a 2-D Float32 matrix of the chain's width, or has more
//    rows than were planned;
//  - a provider call failed earlier in the run (the provider is latched off
//    for the run; under the Strict policy the failure stops the run instead).
// The per-layer trace (BackendDebugHooks) gets one event per fused span.

#include "dense_chain_plan.h"
#include "model_builder.h"

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/sequential.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct ComputePathPart;
class NeuralDispatchTally;

class DenseChainRunner {
public:
    // The chains of `plan` the provider fuses, matched to `model`'s modules
    // through the builder's provenance. A chain whose modules are not the
    // planned chain (FusedMlp::DescribeChain) runs on ArrayFire, with why.
    DenseChainRunner(SequentialModel& model, const TrainingConfiguration& config, const DenseChainPlan& plan,
                     const std::vector<BuiltModuleProvenance>& provenance);
    ~DenseChainRunner();
    DenseChainRunner(const DenseChainRunner&) = delete;
    DenseChainRunner& operator=(const DenseChainRunner&) = delete;

    // Chains that will run fused (after the checks against the model)
    size_t FusedChains() const;

    // The model's forward / backward with the fused chains
    Tensor Forward(const Tensor& input);
    // `lowest`: the first module that needs its Backward. Above 0 the input's
    // gradient is not made and the tensor returned is empty.
    Tensor Backward(const Tensor& grad_output, size_t lowest = 0);
    // Whether the last Forward ran a chain fused (its Backward must come here)
    bool Pending() const;
    // The forward runs every layer elsewhere: a layer observer is set on the
    // executable model, or the batch has sparse features (the model's own
    // sparse path). Counted for the record when the model is training.
    void NoteObserved() { NoteStoodAside(stood_aside_observed_); }
    void NoteSparseBatch() { NoteStoodAside(stood_aside_sparse_); }

    // The DenseMatmul part of the run's compute path: the fused calls the
    // tally counted, and why chains or calls ran on ArrayFire
    ComputePathPart Part(const NeuralDispatchTally& tally, DeviceType device) const;

private:
    struct Chain {
        DenseChain planned;
        std::string names;
        size_t first = 0, end = 0;          // modules [first, end)
        std::unique_ptr<FusedMlp> fused;     // null: on ArrayFire
        std::string why;                    // why not fused, in words
        bool ran = false;                   // the last Forward ran it fused
    };
    // Whether the chain takes `x`: [rows, its inputs], Float32, no more rows than planned
    static bool TakesBatch(const Chain& c, const Tensor& x);
    Tensor RunForward(Chain& c, const Tensor& x);
    Tensor RunBackward(Chain& c, const Tensor& grad);
    void Latch(const std::exception& error);
    void NoteStoodAside(uint64_t& count);
    bool Training() const;

    SequentialModel& model_;
    std::vector<Chain> chains_;
    bool latched_ = false;
    std::string latched_why_;
    uint64_t fused_steps_ = 0;
    uint64_t stood_aside_observed_ = 0;
    uint64_t stood_aside_shape_ = 0;
    uint64_t stood_aside_sparse_ = 0;
};

}  // namespace cyxwiz
