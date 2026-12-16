#pragma once

// One part of a run's compute path as it ran: a learner's networks, its Adam
// step, a PPO op, or the layers of one operation family of a model graph.
// The reinforcement learning trainers build theirs from their dispatch tally
// (rl/rl_common.h); a model graph's run builds one per family from its tally
// (compute_path_record.h). The parts every kind of run builds the same way
// (an op through the provider dispatch, the joint Adam step, a latched
// provider) are below. GUI-free, no ArrayFire.

#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cstdint>
#include <optional>
#include <string>

namespace cyxwiz {

struct ComputePathPart {
    std::string what;                     // "networks", "Adam", "PPO sample"; a graph: the layer kinds ("LSTM")
    std::string provider_id;              // the provider that runs it; empty: ArrayFire
    bool mixed = false;                   // the provider runs it, and some calls ran on ArrayFire
    std::string reason;                   // why ArrayFire (BackendFallbackReasonName), where a code exists
    std::string detail;                   // why ArrayFire, in words
    std::string arrayfire = "ArrayFire";  // how it runs there ("ArrayFire, per tensor")
    // For the run's record (compute_path_record.h): the operation family of
    // the registry of record this part belongs to (GpuOperationFamilyName),
    // and what the provider dispatch counted for it. not_served counts
    // reports, not calls: the dispatch reports it once per op and run.
    std::string family;
    uint64_t ran = 0;
    uint64_t declined = 0;
    uint64_t failed = 0;
    uint64_t not_served = 0;
    // The part did no work in this run (a learner that ended before its first
    // optimizer step): neither its provider nor ArrayFire ran it, so the
    // record does not judge it. `detail` says why in words.
    bool idle = false;
};

// What a part whose provider this run's latch turned off says after the failure
inline constexpr const char* kProviderLatchedWords = "turned off for this run after a provider failure";

// The part of an op that goes through the provider dispatch, from what the
// run's tally counted on the run's device family: the provider when every
// call ran there, ArrayFire with the last reason when none did, both when
// some did. unasked: why it runs on ArrayFire when the dispatch was never asked.
ComputePathPart DispatchedPart(const char* what, const NeuralDispatchTally& tally, const char* layer, NeuralOp op,
                               DeviceType device, const std::string& unasked = {});

// A part whose provider this run's latch turned off after a failure: ArrayFire
// from then on, reason provider_latched, the failure and "turned off for this
// run after a provider failure" in its detail.
void MarkProviderLatched(ComputePathPart& part);

// Whether a run's optimizers step together in one provider launch (the joint
// Adam step, AdamOptimizer::StepTogether; StepAdamTogether in
// optimizer_step.h), and why not once they do not.
struct AdamRoute {
    bool together = true;  // still tried: one launch while the provider takes it
    std::string why;       // why the optimizers step per tensor, once they do
};

// The Adam part of a run's compute path, as PPO and the off-policy learners
// report it: what the run's tally counted for the joint step on `device`.
// Once the optimizers step per tensor it is ArrayFire with why, whatever ran
// before: a joint step refused before any provider call (shapes, differing
// hyperparameters, an optimizer that is not plain Adam) is never in the
// tally, so the refusal itself makes the part, and CYXWIZ_EXPECT_PATH fails on
// it. Nullopt only while the optimizers are still tried together and no step
// has been asked for yet: nothing is known.
// A joint step whose provider call failed is provider_latched.
std::optional<ComputePathPart> AdamPart(const NeuralDispatchTally& tally, DeviceType device, const AdamRoute& adam);

// The same for a model graph's training run, with one difference: its
// optimizer step is any model's, so a step refused before any provider call
// (more tensors than one launch takes, a gradient that does not match its
// parameter) is outside the joint Adam family by the family's own definition.
// That part did no joint work (idle, with why): each tensor stepped on
// ArrayFire, the optimizer family's path, and the record does not judge it.
std::optional<ComputePathPart> GraphAdamPart(const NeuralDispatchTally& tally, DeviceType device,
                                             const AdamRoute& adam);

}  // namespace cyxwiz
