#pragma once

// The most device memory one training step holds, for a compiled
// configuration and without holding its model: the sizes come from the cut
// contract (model_cut_contract.h), and a layer only its built module knows
// (what it keeps for the backward pass, an extension's tensors) is built on its
// own and dropped before the next (VisitModelLayers).
//
// Between steps a run holds the weights, their gradients (every module keeps
// its last ones, a frozen layer's too), the optimizer's state and what the last
// forward pass kept. On top of that come, one after the other, the backward
// pass's own values and the optimizer step's; the larger is the peak.
// float32 throughout.
//
// The backward pass takes the layers in turn, each with the gradients of its
// output and input; the graph runtime keeps every gradient until its end. It
// starts at the loss: one that compares every row of the batch with every other
// holds tables of batch x batch there, before the layers' gradients.
// What a module holds only inside its own forward or backward pass is counted
// where the module says it (BackwardWorkingElementsPerSample): convolutions,
// recurrent, attention and Transformer layers do. A layer that the device's
// neural provider runs keeps other values: a recurrent one none, and it works
// in the buffers the provider says it takes (what a bidirectional one keeps
// around its two directions is named in `not_counted`), as a Conv2D does, for as
// many samples at a time as the provider takes; an attention one no
// [heads, steps, steps] weights, and what its provider holds besides is named
// too.
//
// It counts live tensors: not the training data, the compute runtime, nor the
// freed buffers ArrayFire keeps for reuse and gives back when it needs room.
// What it cannot know is named in `not_counted`, never guessed.

#include "model_cut_contract.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class Optimizer;
struct BuiltModuleProvenance;
struct TrainingConfiguration;

struct ModelMemoryEstimate {
    bool available = false;
    std::string unavailable_reason;
    std::vector<std::string> not_counted;  // plain words, each a thing of unknown size
    int batch_size = 0;     // rows in a training batch, each view of a row one
    int batches_ahead = 0;  // made ahead (Prefetch), waiting on the device beside the one trained on

    uint64_t trained_elements = 0;       // learnable parameters
    uint64_t state_elements = 0;         // kept, not trained (BatchNorm running statistics, frozen layers)
    size_t optimizer_tensors_per_parameter = 0;
    // Per sample: the input and the batch's other sounds, every layer's and
    // merge's output and the modules' caches.
    uint64_t activation_elements_per_sample = 0;
    // Per sample: the input and those outputs only (what a layer capture
    // keeps; a layer's output is the next one's input).
    uint64_t output_elements_per_sample = 0;
    // Per sample, during backward: the gradients alive at once and the
    // module's working set, where that is the most.
    uint64_t backward_elements_per_sample = 0;

    // Held all through a step
    uint64_t parameter_bytes = 0;
    uint64_t gradient_bytes = 0;
    uint64_t optimizer_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t activation_bytes = 0;       // for the batch, with the inputs of those made ahead
    // Held for a moment on top of them, never both at once
    uint64_t backward_bytes = 0;
    uint64_t optimizer_step_bytes = 0;
    uint64_t total_bytes = 0;            // the peak
    bool PeaksInOptimizerStep() const { return optimizer_step_bytes > backward_bytes; }

    // The device training would run on, when its memory size is known.
    std::string device_name;
    uint64_t device_memory_bytes = 0;
};

// What one module says it holds, in elements per sample.
struct ModuleMemory {
    size_t compiled_layer_index = 0;
    std::string node_name;
    uint64_t kept = 0;            // Module::CachedElementsPerSample
    uint64_t working = 0;         // Module::BackwardWorkingElementsPerSample
    // Attention storage on a fused route, per full sample. Key and query
    // lengths may differ. Only the regular route needs a score matrix.
    uint64_t fused_kept = 0;
    uint64_t fused_working = 0;
    // Whatever the batch: TransformerDecoderModule::PassGradientElements, and a
    // recurrent module's GradientSumElements
    uint64_t pass_gradients = 0;
    uint64_t gradient_sums = 0;
    bool unfused_overflow = false;
};

// A configuration's modules and tensors as a build would make them.
struct ModelLayers {
    std::vector<BuiltModuleProvenance> provenance;  // BuildExecutableFromConfig's
    std::vector<CutState> state;                    // every tensor, in GetState's order, its shape known
    std::vector<ModuleMemory> memory;               // of the modules that hold anything
    std::vector<std::string> silent_extensions;     // extension layers that say neither
    std::optional<ModelCutContract> contract;       // empty: refused, with why
    std::string no_contract;

    ModelLayers();
    ~ModelLayers();
};

// False with the reason when a layer does not build.
bool ReadModelLayers(const TrainingConfiguration& config, ModelLayers& layers, std::string& error);

// For the calling thread's ArrayFire device (whether the joint Adam step and a
// layer's neural provider run there).
ModelMemoryEstimate EstimateTrainingMemory(const TrainingConfiguration& config, const ModelLayers& layers);
ModelMemoryEstimate EstimateTrainingMemory(const TrainingConfiguration& config);

// The new values an optimizer step holds beside the old at its worst
// (ApplyOptimizerStep, layer by layer). trained: each parameter's name and
// bytes. in_turn: the optimizer steps a tensor of kStepInTurnBytes or more one
// of its tensors at a time (Adam, AdamW). keeps_replaced: old values stay until
// the device is waited for (ArrayFire's CPU queue holds them); a GPU's go back
// to ArrayFire at once, for the next layer's new ones.
uint64_t LayerByLayerStepBytes(const std::map<std::string, uint64_t>& trained, size_t state_tensors, bool in_turn,
                               bool keeps_replaced);

}  // namespace cyxwiz
