#pragma once

// The networks each learner (PPO, SAC, TD3, DQN) runs together, and every
// call it sends them, at the most rows it sends it with. One description:
// the learner plans its run with it (PlanNetworks, rl_common.h) and Compile
// forecasts the run with it (ForecastRLNetworks), so the two ask the provider
// the same questions and cannot disagree. A learner that changes the calls
// it sends changes them here.

#include <cyxwiz/fused_mlp.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::rl {

// Which of an RL graph's chains a network is: the policy (PPO's policy,
// SAC's and TD3's actor), PPO's value network, or a Q network (SAC's and
// TD3's critics on [observation | action], DQN's on the observation)
enum class NetworkRole { Policy, Value, Q };

struct LearnerNetworks {
    std::vector<std::string> names;   // per network, as a run's words name it
    std::vector<NetworkRole> roles;   // per network
    std::vector<FusedMlpCall> calls;  // every call the run sends, at its most rows
    bool one_by_one = false;          // the learner can send a pair's networks one by one
};

// PPO's policy and value network. A rollout step: both forwards over the
// copies' observations in one call, and the value network's own (the last
// observations of cut episodes and of the rollout); a minibatch (its batch
// size, at most the rollout's steps times copies): both forwards kept and
// both backwards. Sent one by one when the pair is declined.
LearnerNetworks PpoNetworkCalls(size_t copies, size_t steps, size_t batch_size);
// SAC's actor, its critics and their targets. A step: the actor over the
// copies' observations; a batch: the actor on the next observations, the
// target critics together, the critics together kept and backward, the
// actor kept, the critics again with their input's gradient only, the
// actor's backward. All or none.
LearnerNetworks SacNetworkCalls(size_t copies, size_t batch_size);
// TD3's actor, its target, the critics and their targets. A step: the actor;
// a batch: the target actor, the target critics together, the critics
// together kept and backward, the actor kept, the first critic kept with its
// input's gradient only, the actor's backward. All or none.
LearnerNetworks Td3NetworkCalls(size_t copies, size_t batch_size);
// DQN's Q network and its target. A step: the Q network; a batch: the
// target, the Q network kept and its backward. Both or neither.
LearnerNetworks DqnNetworkCalls(size_t copies, size_t batch_size);

// The networks a refusal is about, in words ("policy network", "critic and
// twin critic"); empty for none
std::string NetworksNamed(const LearnerNetworks& learner, const std::vector<size_t>& which);

// The size limit of a learner's fused networks on `platform`, in rows x
// weights of one network in one call (the call's rows times the sum over the
// network's layers of inputs x units): above it the fused small-network
// kernels measured slower than the same layers on ArrayFire, so the run's plan
// and Compile's forecast put the networks on ArrayFire. CUDA: the NVIDIA
// provider's kernels' limit (kFusedNetworkLimitWork); 0 (none) elsewhere: the
// OpenCL provider declines larger calls itself, with its own ceiling. A test
// may set another limit on every device family (SetFusedNetworkLimitForTesting).
//
// Measured over whole SAC and TD3 updates on HalfCheetah on a GTX 1050 Ti
// (cyxwiz-rl-stability-gate, ms per update between two step counts, the
// joint Adam step on the provider either way): ArrayFire's networks took
// 1.3x to 1.7x the fused kernels' time up to 12 million (SAC 128-128 and
// 200-200 at 256 rows, 256-256 at 100; TD3 300-300 at 100), the same at 18.4
// and 18.7 million (TD3 and SAC 256-256 at 256), and 0.69x to 0.75x at 25
// million (300-300 at 256) and 0.55x at 33 million (TD3 400-300 at 256).
// ArrayFire's time stays nearly flat with the size (launch bound) while the
// fused kernels' grows with it. One call's networks are counted one by one:
// counted so, SAC (whose actor is called alone) and TD3 (whose critics are
// its largest networks, called in pairs) cross over at the same size, and so
// does the critics' pair call alone (forward and backward even at 18.4
// million per network; per-call costs in
// tests/unit/test_neural_device_resident.cpp, [rl_cost]). The same measure
// as the supervised chains' kDenseChainCeilingWork (dense_chain_plan.h), and
// the same reason (dense_chain_above_ceiling); that one is lower because it
// was measured on one chain's forward and backward, where ArrayFire caught up
// sooner (even at 13 million), and a learner's update was not.
inline constexpr uint64_t kFusedNetworkLimitWork = 20'000'000;
uint64_t FusedNetworkLimitWork(DeviceType platform);
// Test-only: `work` as the limit on every device family (0: none) for tests
// and measurements (the stability gate runs the networks either way with it);
// ResetFusedNetworkLimitForTesting restores the shipped one. Never set in
// production code.
void SetFusedNetworkLimitForTesting(uint64_t work);
void ResetFusedNetworkLimitForTesting();

// Whether a call of `learner` sends one of its networks (`chains`, in the
// learner's order, as FusedMlp reads them) more rows x weights than `limit`
// (0: no limit). A pair's two networks are counted one by one (see
// kFusedNetworkLimitWork): a pair is above the limit when one of its
// networks is. True with `plan` as FusedMlp's plan reads for ArrayFire: the
// reason dense_chain_above_ceiling, the words, and the networks of the
// largest call (both of a pair whose networks are the same size); false,
// `plan` untouched, when every call is at or under it.
bool AboveFusedNetworkLimit(const LearnerNetworks& learner, const std::vector<NeuralOpRequest>& chains, uint64_t limit,
                            FusedMlp::Plan& plan);

}  // namespace cyxwiz::rl
