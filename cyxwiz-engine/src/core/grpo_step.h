#pragma once
#include "grpo_trainer.h"
#include <cyxwiz/tensor.h>
#include <arrayfire.h>
#include <map>

namespace cyxwiz {
class IExecutableModel;
namespace grpo {
struct Chunk {
    size_t prompt = 0, length = 0;
    std::vector<unsigned> rows;
    std::vector<int64_t> input;
    // Selected logit indices and frozen probabilities in time-major order.
    std::vector<unsigned> indices, positions;
    std::vector<float> old, reference;
};
struct Layout {
    std::vector<Chunk> chunks;
    std::vector<size_t> offsets;
    af::array advantages;
    size_t answers = 0, actions = 0;
};
Layout Prepare(const rollout::Batch &, const Plan &);
class Pass {
    const Layout &layout_;
    const rollout::Snapshot &snapshot_;
    Plan plan_;
    Metrics metrics_;
    af::array sums_, low_, high_, logp_;

  public:
    Pass(const Layout &, const rollout::Snapshot &, const Plan &);
    Tensor Evaluate(const Chunk &, const Tensor &logits, bool gradient);
    Report Finish();
};
using Gradients = std::map<std::string, Tensor>;
// Shared by both language policy trainers. Pack never normalizes scores.
Layout Pack(const rollout::Batch &, int microbatch);
struct Distribution {
    af::array lp, ex, z, indices;
    Tensor Backward(const Chunk &, const af::array &derivative) const;
};
Distribution SelectActions(const Chunk &, const Tensor &, const rollout::Snapshot &);
void Accumulate(Gradients &, Gradients next, bool only);
void RequireFinite(const Gradients &);
Report Replay(IExecutableModel &, const Layout &, const rollout::Snapshot &, const Plan &,
              const rollout::Hooks &, Gradients *gradients);
} // namespace grpo
} // namespace cyxwiz
