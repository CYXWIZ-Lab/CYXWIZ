#pragma once

// Pieces every Engine learner shares (PPO, SAC, TD3, DQN): its own host
// random draws, the fused-kernel form of a small network, and the words for
// how a run computes (its compute path). GUI-free.

#include "../compute_path_part.h"
#include "../executable_model.h"
#include "../execution_policy.h"

#include "learner_networks.h"

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/rl/ppo.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {
// The active trace's provider dispatch observer (training_trace_collector.h)
void RecordNeuralDispatchForActiveTrace(const NeuralDispatchEvent& event);
}  // namespace cyxwiz

namespace cyxwiz::rl {

// SplitMix64: a learner's own host draws (action, sample and noise seeds,
// minibatch orders, DQN's random choices), the same on every compiler
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}
    uint64_t Next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // A SplitMix64 made with it draws what this one draws next
    uint64_t State() const { return state_; }

private:
    uint64_t state_;
};

// The seed of what a run's layers draw (Dropout's masks) in its update or
// gradient step `step`: of the two alone, so a run that goes on from a
// checkpoint draws the same
inline uint64_t LayerSeed(uint64_t run_seed, int64_t step) {
    return SplitMix64(SplitMix64(run_seed).Next() ^ static_cast<uint64_t>(step)).Next();
}

// A draw's bits as a uniform value in [0, 1): its top 53 bits, a double's precision
inline double UniformFromBits(uint64_t bits) { return static_cast<double>(bits >> 11) * (1.0 / 9007199254740992.0); }

// How many elements of the tensors are NaN or infinite, counted on the device: one read
float NonFiniteCount(const std::vector<Tensor>& tensors);

// The first of `count` host values that is NaN or infinite; `count` when all
// are finite. What an environment gives and what a learner asks of it, each
// step: one pass without a branch when all are finite.
size_t FirstNonFinite(const float* values, size_t count);

// How a learner's networks compute, and why when that is not a provider.
struct NetworkRoute {
    // "fused small-network kernels (<provider>)" or "ArrayFire operations (<why>)"
    std::string text = "ArrayFire operations";
    std::string provider_id;  // the provider that runs them; empty: ArrayFire
    std::string reason;       // why ArrayFire, as a reason code where one exists (BackendFallbackReasonName)
    std::string detail;       // why ArrayFire, in words
    // "<name>. <fix>" when the cause is a provider that is missing and can be
    // supplied ("NVIDIA provider not installed. Install the CUDA GPU pack.");
    // empty for every other cause (the network's shape, a failed call, a
    // device family no provider is offered for)
    std::string missing_provider;
    // The networks are not a chain of Dense layers and fused activations (a
    // Layer Norm, a Dropout, another model form): they are outside the fused
    // small-network family by its own definition, so ArrayFire is their
    // designed path, not a deviation from the provider's.
    bool not_a_chain = false;
};
NetworkRoute FusedNetworkRoute(const FusedMlp& fused);
// which: the network the refusal is about ("policy"), named when the cause is
// that network's own; empty when the learner has one kind of reason
NetworkRoute ArrayFireNetworkRoute(const FusedMlp::Refusal& refusal, const std::string& which = {});
// A fused call failed mid-run: ArrayFire from then on (provider_latched)
NetworkRoute FailedNetworkRoute(const std::exception& e);

// A learner's small Dense/activation networks on the device provider's
// fused kernels (a few launches per forward and backward instead of several
// per layer), planned once for the whole run from every call it will send
// (learner_networks.h; FusedMlp::PlanFor). `models` in the order of
// `learner`'s networks. ArrayFire for all of them, with the route's reason
// naming the network, when one is not a fusable chain, a call is above the
// fused networks' size limit on the device (AboveFusedNetworkLimit, by
// design), the device's provider declines a call (its size, its contract) or
// no provider serves the device: a declined call is known before the run,
// never met in it.
struct PlannedNetworks {
    std::vector<std::unique_ptr<FusedMlp>> fused;  // in the order of the networks; empty: ArrayFire
    bool one_by_one = false;                       // a pair's networks are sent one at a time
    NetworkRoute route;
};
PlannedNetworks PlanNetworks(const LearnerNetworks& learner, const std::vector<IExecutableModel*>& models);

// One part of a run's compute path: its networks, its Adam step, a PPO op
// (compute_path_part.h: a model graph's run reports the same parts).
using ComputePathPart = cyxwiz::ComputePathPart;
// The networks' part. With the run's tally, also what the dispatch counted
// for the fused kernels on `device` (the forward and the backward together).
ComputePathPart NetworksPart(const NetworkRoute& route);
ComputePathPart NetworksPart(const NetworkRoute& route, const NeuralDispatchTally& tally, DeviceType device);
// An op's part through the dispatch, the joint Adam step's route and part, and
// a latched provider's part are every run's: DispatchedPart, AdamRoute,
// AdamPart and MarkProviderLatched (compute_path_part.h).
// A learner tells the joint Adam step it really makes (`actual` tensors with a
// gradient) beside the count the shared definition gives for it
// (joint_adam_steps.h, which the run's placement plan asks the registry
// with). A difference is logged once per learner as a warning and counted:
// the plan and the run would then ask the provider different questions.
void NoteJointAdamStep(const char* learner, size_t actual, size_t planned);
// Test-only: how many joint Adam steps differed from their planned count in this process.
long long JointAdamStepMismatchesForTesting();

// "<networks>; Adam: <where>; PPO sample, PPO loss, PPO GAE: <where>". It
// starts with the networks' text, so a path on the fused kernels starts with
// "fused". A reason the networks already gave is not repeated.
std::string FormatComputePath(const NetworkRoute& route, const std::vector<ComputePathPart>& ops);
// The networks' part first (with what the tally counted for it), then the ops
std::vector<ComputePathPart> ComputePathParts(const NetworkRoute& route, const std::vector<ComputePathPart>& ops,
                                              const NeuralDispatchTally& tally, DeviceType device);

// Call first in a handler that falls back from the fused kernels: a Strict
// run's NeuralProviderRouteError is not a failure to fall back from, so it is
// rethrown and stops the run (TOFIX233 B). Anything else returns.
void RethrowProviderRouteError(const std::exception& e);

// What a thread that runs a trained policy's networks outside training opens
// for as long as it runs (policy playback, the stress test), as a training
// run does: the device the policy's networks live on as its provider target,
// the provider dispatch observer, the failure policy (Strict: a provider
// failure stops it instead of falling back) and its own PPO latch.
// observer: the active trace, when one records (playback, the stress test);
// null for a thread whose calls must never reach a trace, such as a training
// run's preview, which plays beside the running training and would book its
// calls into that training's trace.
class PolicyRunScopes {
public:
    PolicyRunScopes(DeviceType device_type, int device_id, ExecutionPolicy policy,
                    NeuralDispatchObserver observer = &RecordNeuralDispatchForActiveTrace);
    PolicyRunScopes(const PolicyRunScopes&) = delete;
    PolicyRunScopes& operator=(const PolicyRunScopes&) = delete;

private:
    ScopedNeuralRunTarget target_;
    ScopedNeuralDispatchObserver observer_;
    ScopedNeuralProviderFailurePolicy failure_policy_;
    ScopedPpoProviderRun ppo_run_;
};

}  // namespace cyxwiz::rl
