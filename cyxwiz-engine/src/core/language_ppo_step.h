#pragma once
#include "language_ppo.h"
#include "grpo_step.h"
namespace cyxwiz {
class SequentialModel;
namespace lmppo {
constexpr const char *critic_key = "ppo.value";
struct Frozen {
    af::array reward, old_value, returns, advantage;
    std::shared_ptr<const Targets> display;
};
struct Terms {
    af::array policy, value, drift, ratio, hit, bound, dlogp, dvalue;
};
af::array Gae(const af::array &rewards, const af::array &values, const af::array &tail, size_t rows,
              size_t steps, const Plan &);
Terms Objective(const af::array &log_delta, const af::array &value, const af::array &old_value,
                const af::array &returns, const af::array &advantage, const Plan &);
Frozen Freeze(SequentialModel &, Tensor &critic, const rollout::Batch &, const grpo::Layout &, const Plan &,
              const rollout::Hooks &);
Report Replay(SequentialModel &, Tensor &critic, const rollout::Batch &, const grpo::Layout &, const Frozen &,
              const Plan &, const rollout::Hooks &, grpo::Gradients *);
std::vector<float> Download(const af::array &, bool checkpoint = false);
} // namespace lmppo
} // namespace cyxwiz
