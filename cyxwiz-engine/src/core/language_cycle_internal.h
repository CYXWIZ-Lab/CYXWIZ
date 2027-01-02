#pragma once
#include "language_graph.h"
#include "training_checkpoint.h"
namespace cyxwiz::lmppo {
std::string Contract(const Plan &);
Tensor Critic(const CheckpointView &);
TrainingCheckpointState Candidate(const rollout::Request &,
                                  const rollout::Batch &, const Plan &,
                                  const std::string &, Tensor &);
} // namespace cyxwiz::lmppo
namespace cyxwiz::grpo {
TrainingCheckpointState Candidate(const rollout::Request &,
                                  const rollout::Batch &, const Plan &,
                                  const std::string &);
}
