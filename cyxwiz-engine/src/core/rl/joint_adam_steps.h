#pragma once

// How many tensors each learner's joint Adam step has (AdamOptimizer::
// StepTogether: one provider launch over all of them, up to
// NeuralOpRequest::kMaxAdamTensors). One definition for the two that must
// agree: the run's placement plan asks the registry with these counts before
// the first step (rl_placement_plan.h), and each trainer checks the step it
// really makes against them (NoteJointAdamStep, rl_common.h), so a learner
// that adds a tensor to its step and not here is caught by its own test.
//
// Counts are in parameter tensors of each network (a Dense layer has two: its
// weight and its bias).

#include <algorithm>
#include <cstddef>

namespace cyxwiz::rl {

// PPO: the policy, the value network and, for continuous actions, the log
// standard deviations, in one step.
inline size_t PpoAdamTensors(size_t policy_tensors, size_t value_tensors, bool continuous) {
    return policy_tensors + value_tensors + (continuous ? 1 : 0);
}

// SAC: the entropy weight (when it is learned) with the two critics.
inline size_t SacCriticsAdamTensors(size_t q_tensors, bool ent_coef_auto) {
    return 2 * q_tensors + (ent_coef_auto ? 1 : 0);
}

// TD3: the two critics.
inline size_t Td3CriticsAdamTensors(size_t q_tensors) { return 2 * q_tensors; }

// SAC and TD3: the actor, in a step of its own.
inline size_t ActorAdamTensors(size_t actor_tensors) { return actor_tensors; }

// DQN: its Q network.
inline size_t DqnAdamTensors(size_t q_tensors) { return q_tensors; }

}  // namespace cyxwiz::rl
