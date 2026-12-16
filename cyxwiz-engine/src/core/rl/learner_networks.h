#pragma once

// The networks each learner (PPO, SAC, TD3, DQN) runs together, and every
// call it sends them, at the most rows it sends it with. One description:
// the learner plans its run with it (PlanNetworks, rl_common.h) and Compile
// forecasts the run with it (ForecastRLNetworks), so the two ask the provider
// the same questions and cannot disagree. A learner that changes the calls
// it sends changes them here.

#include "../fused_work_limit.h"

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

// Whether a call of `learner` sends one of its networks (`chains`, in the
// learner's order, as FusedMlp reads them) more rows x weights than
// `limit.work` (0: no limit): the fused networks' size limit on the device,
// FusedWorkLimitFor(device, FusedWorkConsumer::RlNetworks) (fused_work_limit.h),
// which the run's plan (PlanNetworks, rl_common.h) and Compile's forecast
// (ForecastRLNetworks) both read. Above it the fused small-network kernels
// are slower than the same layers on ArrayFire, so the networks run there.
// A pair's two networks are counted one by one (see
// kRlNetworkReferenceWork): a pair is above the limit when one of its
// networks is. True with `plan` as FusedMlp's plan reads for ArrayFire: the
// reason dense_chain_above_ceiling, the words (the size, then the limit's
// sentence), and the networks of the largest call (both of a pair whose
// networks are the same size); false, `plan` untouched, when every call is at
// or under it.
bool AboveFusedNetworkLimit(const LearnerNetworks& learner, const std::vector<NeuralOpRequest>& chains,
                            const FusedWorkLimit& limit, FusedMlp::Plan& plan);

}  // namespace cyxwiz::rl
