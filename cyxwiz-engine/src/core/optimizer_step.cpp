#include "optimizer_step.h"

#include <cyxwiz/optimizers/gradient_clipping.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace cyxwiz {

namespace {

// The route off for the rest of the run, said once
void TurnOff(AdamRoute& route, std::string why, const char* who) {
    route.together = false;
    route.why = std::move(why);
    spdlog::info("{}: the optimizers step per tensor ({})", who, route.why);
}

}  // namespace

bool StepAdamTogether(AdamRoute& route, const std::vector<AdamOptimizer::Group>& groups, float max_grad_norm,
                      const char* who, Tensor* global_norm) {
    if (!route.together) return false;
    if (std::any_of(groups.begin(), groups.end(), [](const AdamOptimizer::Group& g) { return !g.optimizer; })) {
        TurnOff(route, "only plain Adam steps together", who);
        return false;
    }
    std::string why;
    if (AdamOptimizer::StepTogether(groups, max_grad_norm, why, global_norm)) return true;
    TurnOff(route, why, who);
    return false;
}

GradientNorm ApplyOptimizerStep(IExecutableModel& model, Optimizer& optimizer,
                                std::map<std::string, Tensor>& gradients, const OptimizerStepSettings& settings) {
    // Frozen layers are neither stepped nor written back (their weights stay
    // as loaded; no penalty, no optimizer state).
    auto params = model.GetTrainableParameters();
    // Regularization node (TOFIX140 A4): the gradient of
    // l1 x sum(|w|) + l2 x sum(w^2), once per step and before clipping, as
    // torch's backward of loss + penalty gives it.
    const float l1 = settings.regularization_l1;
    const float l2 = settings.regularization_l2;
    if (l1 > 0.0f || l2 > 0.0f) {
        for (auto& [name, grad] : gradients) {
            const auto found = params.find(name);
            if (found == params.end()) continue;
            const Tensor weight = found->second.Shape() == grad.Shape()
                ? found->second
                : found->second.Reshape(grad.Shape());
            if (l1 > 0.0f) grad = grad + weight.Sign() * l1;
            if (l2 > 0.0f) grad = grad + weight * (2.0f * l2);
        }
        // A trainable parameter no loss reached this step has no gradient
        // (GraphExecutableModel::GetGradients), but torch's penalty sums over
        // every parameter, so its gradient is the penalty's alone.
        for (const auto& [name, weight] : params) {
            if (gradients.count(name)) continue;
            Tensor penalty = l1 > 0.0f ? weight.Sign() * l1 : weight * (2.0f * l2);
            if (l1 > 0.0f && l2 > 0.0f) penalty = penalty + weight * (2.0f * l2);
            gradients.emplace(name, std::move(penalty));
        }
    }

    if (settings.on_gradients) settings.on_gradients(gradients);

    GradientNorm norm;
    const bool clip = settings.grad_clip_norm > 0.0f;
    // A clip limit that is not finite is refused by the per-tensor clip, as before
    AdamRoute* joint = clip && !std::isfinite(settings.grad_clip_norm) ? nullptr : settings.joint_adam;
    if (joint && joint->together && clip) {
        // The per-tensor clip takes its norm over every gradient; the joint
        // step over those of the parameters it steps. They are the same set
        // only when every gradient has its trainable parameter.
        const auto unpaired = std::find_if(gradients.begin(), gradients.end(),
                                           [&params](const auto& g) { return params.count(g.first) == 0; });
        if (unpaired != gradients.end())
            TurnOff(*joint, "gradient '" + unpaired->first + "' has no trainable parameter to step", "Training");
    }
    if (joint && joint->together) {
        Tensor device_norm;
        if (StepAdamTogether(*joint, {{dynamic_cast<AdamOptimizer*>(&optimizer), &params, &gradients}},
                             settings.grad_clip_norm, "Training", clip ? &device_norm : nullptr)) {
            model.SetParameters(params);
            if (clip) norm.device = std::move(device_norm);
            return norm;
        }
    }

    if (clip) norm.host = ClipGradientsByGlobalNorm(gradients, settings.grad_clip_norm);

    optimizer.Step(params, gradients);
    model.SetParameters(params);
    return norm;
}

}  // namespace cyxwiz
