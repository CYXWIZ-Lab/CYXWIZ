#pragma once

// How large a call the fused small-network kernels take before ArrayFire is
// faster, on one device (the compute path standard's per-device size limits,
// TOFIX116). It is speed, not memory: a call above it runs on ArrayFire by
// design, never fails a run, and is never a Strict + path blocker.
//
// One lookup, FusedWorkLimitFor(device, consumer), read by every planner that
// keeps such a limit, and by Compile's forecast of the same plan, so the two
// read the same answer:
//  - measured: Verify times the fused kernels beside ArrayFire on each GPU
//    route after the fused MLP check passed (FusedSpeedEvidence in the route's
//    evidence). ApplyComputePathEvidence hands the current, Verified measures
//    to this lookup (SetMeasuredFusedSpeeds): evidence for another provider
//    module or a route that is not current is never used. Verify's measure is
//    per call; each consumer scales it by its factor, calibrated against
//    whole runs on a GTX 1050 Ti (below);
//  - else the consumer's reference figure, measured on a GTX 1050 Ti, said
//    as such to the user.
// Measured units: rows x weights, the call's rows times the sum over the
// network's layers of inputs x units.
// A consumer has a limit only on the device families listed in
// FusedWorkLimitFor; the OpenCL provider keeps its own ceiling for now
// (opencl_mlp_ceiling.h), and a consumer for it can read the same measure.

#include <cyxwiz/neural_provider.h>

#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

enum class FusedWorkConsumer {
    // A sequential model's chains of Dense layers in training
    // (dense_chain_plan.h): one chain's forward and backward per call
    SupervisedChains,
    // A reinforcement learning learner's networks (rl/learner_networks.h):
    // per network per call, a pair's two networks counted one by one
    RlNetworks,
};

// ---- Reference figures (no measure on the device yet) ----------------------

// Supervised chains. On a GTX 1050 Ti the fused kernels' forward and backward
// were 2x to 3x faster than ArrayFire's under 4 million (0.14 ms against 0.28
// ms for 784-128-10 at 32 rows, 3.2 million), 1.2x at 8.7 million, even at 13
// million and 0.5x at 17 million (tests/unit/test_neural_device_resident.cpp,
// [dense_cost]). The chain planner's own limit: the provider takes larger
// calls.
inline constexpr std::uint64_t kSupervisedChainReferenceWork = 8'000'000;

// Reinforcement learning networks. Measured over whole SAC and TD3 updates on
// HalfCheetah on a GTX 1050 Ti (cyxwiz-rl-stability-gate, ms per update
// between two step counts, the joint Adam step on the provider either way):
// ArrayFire's networks took 1.3x to 1.7x the fused kernels' time up to 12
// million (SAC 128-128 and 200-200 at 256 rows, 256-256 at 100; TD3 300-300
// at 100), the same at 18.4 and 18.7 million (TD3 and SAC 256-256 at 256),
// and 0.69x to 0.75x at 25 million (300-300 at 256) and 0.55x at 33 million
// (TD3 400-300 at 256). ArrayFire's time stays nearly flat with the size
// (launch bound) while the fused kernels' grows with it. One call's networks
// are counted one by one: counted so, SAC (whose actor is called alone) and
// TD3 (whose critics are its largest networks, called in pairs) cross over at
// the same size, and so does the critics' pair call alone (per-call costs in
// tests/unit/test_neural_device_resident.cpp, [rl_cost]). Higher than the
// supervised chains' figure: a learner's update has more host work between
// its network calls, which ArrayFire's many launches hide behind.
inline constexpr std::uint64_t kRlNetworkReferenceWork = 20'000'000;

// ---- Calibration: Verify's per-call measure to each consumer's limit -------

// Verify's measure (one network's forward kept and backward per synchronised
// step) crosses over lower than whole runs do: a run's other work overlaps
// ArrayFire's launches. Each factor makes measured x factor sit at or under
// the whole-run crossover on the GTX 1050 Ti where both were measured.
// ArrayFire's time follows the CPU's speed and the fused kernels' the GPU's,
// so the crossover moves with the PC's state, and Verify's measure moved with
// it, in two states of that one PC:
//  - slower CPU state: Verify measured 15.5 and 15.7 million. Reinforcement
//    learning networks crossed over at 20 million per network (the reference
//    figure above): 20 / 15.5 = 1.3. Supervised chains (MNIST 784-h-h-10 at
//    64 rows, whole runs of 400 batches, twice each) were 1.1x to 1.4x faster
//    fused at 6, 10, 14 and 19.9 million: 1.3 puts the limit at the largest
//    size timed faster;
//  - faster CPU state (ArrayFire's calls 0.4 to 0.5 ms, from 1.0 ms): Verify
//    measured 6.1 to 8.7 million over five runs. Supervised chains were even
//    at 14.1 million (0.99x) and slower fused at 22.9 (0.96x), 24.7 (0.87x),
//    30.6 (0.93x) and 42.8 million (0.66x), each timed once: 1.3 puts the
//    limit near 10 million, under the size where the two were even.
// Not timed yet: reinforcement learning in the faster state, and supervised
// chains between 6 and 14 million in it.
inline constexpr double kSupervisedChainSpeedFactor = 1.3;
inline constexpr double kRlNetworkSpeedFactor = 1.3;

struct FusedWorkLimit {
    // Rows x weights per call (per network for RlNetworks); 0: no limit here
    std::uint64_t work = 0;
    // From Verify's measure on this device; false: the reference figure
    bool measured = false;
    std::uint64_t measured_work = 0;  // Verify's per-call crossover, before the factor
    std::string device_name;          // the GPU Verify measured ("NVIDIA GeForce GTX 1050 Ti")
    std::string measured_on;          // the day Verify measured it ("2026-12-11")

    // What the user reads, without a full stop; empty when work is 0.
    // Measured: "On <GPU>, the fused small-network kernels are faster up to
    // N rows x weights (measured by Verify on <date>)". Reference: "The fused
    // small-network kernels are faster up to N rows x weights (a reference
    // figure from a GTX 1050 Ti; Verify measures your GPU)". Both hold
    // rl_device::kFusedNetworkLimitWords, by which the RL dashboard knows a
    // run whose networks are on ArrayFire for their size.
    std::string Sentence() const;
};

// What Verify measured on one device: where the fused kernels stop being
// faster than ArrayFire per call (FusedSpeedEvidence::faster_up_to)
struct MeasuredFusedSpeed {
    NeuralDeviceTarget target;
    std::uint64_t faster_up_to = 0;
    std::string device_name;
    std::string measured_on;
};

// Replaces every device's measure: ApplyComputePathEvidence's, from the
// current, Verified fused MLP entries (compute_path_evidence.h)
void SetMeasuredFusedSpeeds(std::vector<MeasuredFusedSpeed> measured);
std::vector<MeasuredFusedSpeed> MeasuredFusedSpeeds();

// The limit of `consumer` on `target`: measured x the consumer's factor
// (rounded to 100,000) where Verify measured the device, else the reference
// figure. CUDA only for both consumers today; 0 (none) elsewhere.
FusedWorkLimit FusedWorkLimitFor(const NeuralDeviceTarget& target, FusedWorkConsumer consumer);

// Test-only: `work` as the consumer's limit on every device family (0: none)
// for tests and measurements (the RL stability gate and the training profile
// tool run either path with it); ResetFusedWorkLimitsForTesting restores the
// lookup. Never set in production code.
void SetFusedWorkLimitForTesting(FusedWorkConsumer consumer, std::uint64_t work);
void ResetFusedWorkLimitsForTesting();

// 20000000 as "20,000,000"
std::string GroupedWork(std::uint64_t work);

}  // namespace cyxwiz
