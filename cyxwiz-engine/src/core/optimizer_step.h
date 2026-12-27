#pragma once

// One optimizer update of a model from its finished gradients, shared by
// the supervised trainer and the reinforcement learning trainer (TOFIX195
// S4.0): the L1/L2 penalty's gradient, clipping by global norm, the
// optimizer's step and the new parameters back into the model (frozen layers
// excluded: IExecutableModel::GetTrainableParameters), in the order
// torch gives (backward of loss + penalty, clip_grad_norm_, step). The
// weights a layer keeps out of decay (IExecutableModel::GetNoDecayParameterNames)
// take neither the penalty nor the optimizer's weight decay.
//
// And the joint Adam step, taken the same way by every trainer (TOFIX116
// S5): a plain Adam steps all of an update's tensors, with the clip, in one
// provider launch while the run's provider takes it, and per tensor from the
// first refusal on, for the rest of the run.

#include "compute_path_part.h"
#include "executable_model.h"

#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/optimizer_base.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// One joint Adam step (AdamOptimizer::StepTogether) while `route` still
// allows it. False when it does not run: the route is then off for the run,
// with why, said once in the log under `who` ("PPO"), and the caller steps
// per tensor. A group without an optimizer (one that is not an Adam) is
// refused as "only plain Adam steps together". A refusal (the shapes, the
// optimizer, no provider for the device, a provider that declines) falls
// back; a provider failure falls back too, or under the Fail provider policy
// (a Strict run) throws NeuralProviderRouteError, as every provider call of
// a run does. global_norm: as StepTogether's.
bool StepAdamTogether(AdamRoute& route, const std::vector<AdamOptimizer::Group>& groups, float max_grad_norm,
                      const char* who, Tensor* global_norm = nullptr);

struct OptimizerStepSettings {
    float regularization_l1 = 0.0f;
    float regularization_l2 = 0.0f;
    float grad_clip_norm = 0.0f;  // 0: no clipping
    // Sees the gradients after the penalty and before the clip, as torch's
    // .grad (the training health checks).
    std::function<void(const std::map<std::string, Tensor>&)> on_gradients;
    // The run's joint Adam route: while it is on, a plain Adam takes the clip
    // and the step together (StepAdamTogether). Null: per tensor.
    AdamRoute* joint_adam = nullptr;
};

// From this many bytes of trained weights on, a model's Adam steps layer by
// layer: the joint step's three new tensors a weight would be the peak.
inline constexpr size_t kJointAdamLimitBytes = size_t{64} << 20;

// The gradients' global norm before clipping, as the step left it; neither
// value with clipping off.
struct GradientNorm {
    float host = -1.0f;            // the per-tensor clip's, already read
    std::optional<Tensor> device;  // the joint step's: one value, still on the device
};

// gradients: averaged over the batch, by parameter name (changed in place by
// the penalty and, on the per-tensor path, the clip). Per tensor, each layer's
// new weights go into the model before the next layer is stepped.
GradientNorm ApplyOptimizerStep(IExecutableModel& model, Optimizer& optimizer,
                                std::map<std::string, Tensor>& gradients, const OptimizerStepSettings& settings);

}  // namespace cyxwiz
