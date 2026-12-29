#include "optimizer_step.h"

#include <cyxwiz/optimizers/gradient_clipping.h>

#include <spdlog/spdlog.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cyxwiz {

namespace {

// The route off for the rest of the run, said once
void TurnOff(AdamRoute& route, std::string why, const char* who) {
    route.together = false;
    route.why = std::move(why);
    spdlog::info("{}: the optimizers step per tensor ({})", who, route.why);
}

// "layer3.weight" -> "layer3"
std::string LayerOf(const std::string& name) { return name.substr(0, name.find('.')); }

// Steps every parameter and stores each layer's new values once its last
// parameter is stepped, whole layers only: the old and the new weights exist
// together for one layer, not for the model. A step that throws midway leaves
// the layers before it stepped, as it leaves the optimizer's state.
void StepLayerByLayer(IExecutableModel& model, Optimizer& optimizer, std::map<std::string, Tensor>& params,
                      const std::map<std::string, Tensor>& gradients) {
    std::map<std::string, size_t> left;  // of each layer, still to be stepped
    for (const auto& [name, param] : params)
        if (gradients.count(name)) ++left[LayerOf(name)];
    std::map<std::string, std::map<std::string, Tensor>> stepped;
    optimizer.StepEach(params, gradients, [&](const std::string& name, Tensor& param) {
        const std::string layer = LayerOf(name);
        stepped[layer].emplace(name, param);
        if (--left.at(layer) > 0) return;
        model.SetParameters(stepped.at(layer));
        stepped.erase(layer);
        left.erase(layer);
    });
    // An optimizer that does not say when a parameter is stepped
    if (!left.empty()) model.SetParameters(params);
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
    if (!std::isfinite(settings.grad_clip_norm) || settings.grad_clip_norm < 0.0f)
        throw std::invalid_argument("Gradient clipping limit must be finite and nonnegative");
    // Frozen layers are neither stepped nor written back (their weights stay
    // as loaded; no penalty, no optimizer state).
    auto params = model.GetTrainableParameters();
    // The weights a layer keeps out of every decay (a learned scale): the
    // optimizer's own decay and the penalty below read this one list.
    const auto no_decay = model.GetNoDecayParameterNames();
    optimizer.AddNoDecayParameters(no_decay);
    // Regularization node (TOFIX140 A4): the gradient of
    // l1 x sum(|w|) + l2 x sum(w^2), once per step and before clipping, as
    // torch's backward of loss + penalty gives it.
    const float l1 = settings.regularization_l1;
    const float l2 = settings.regularization_l2;
    if (l1 > 0.0f || l2 > 0.0f) {
        for (auto& [name, grad] : gradients) {
            const auto found = params.find(name);
            if (found == params.end() || no_decay.count(name)) continue;
            const Tensor& parameter = found->second;
            std::optional<Tensor> reshaped;
            if (parameter.Shape() != grad.Shape()) reshaped.emplace(parameter.Reshape(grad.Shape()));
            const Tensor& weight = reshaped ? *reshaped : parameter;
            if (l1 > 0.0f) grad = grad + weight.Sign() * l1;
            if (l2 > 0.0f) grad = grad + weight * (2.0f * l2);
        }
        // A trainable parameter no loss reached this step has no gradient
        // (GraphExecutableModel::GetGradients), but torch's penalty sums over
        // every parameter given to it, so its gradient is the penalty's alone.
        for (const auto& [name, weight] : params) {
            if (gradients.count(name) || no_decay.count(name)) continue;
            Tensor penalty = l1 > 0.0f ? weight.Sign() * l1 : weight * (2.0f * l2);
            if (l1 > 0.0f && l2 > 0.0f) penalty = penalty + weight * (2.0f * l2);
            gradients.emplace(name, std::move(penalty));
        }
    }

    if (settings.on_gradients) settings.on_gradients(gradients);

    GradientNorm norm;
    const bool clip = settings.grad_clip_norm > 0.0f;
    AdamRoute* joint = settings.joint_adam;
    if (joint && joint->together) {
        // It holds every new weight and moment beside the old ones, for fewer
        // launches: they are the time of a small model's step only.
        size_t bytes = 0;
        for (const auto& [name, param] : params) {
            const size_t size = param.NumBytes();
            if (size >= kJointAdamLimitBytes - bytes) {
                bytes = kJointAdamLimitBytes;
                break;
            }
            bytes += size;
        }
        if (bytes >= kJointAdamLimitBytes)
            TurnOff(*joint, "a model of this size steps layer by layer, which holds less memory", "Training");
    }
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

    if (clip) {
        if (af::getActiveBackend() == AF_BACKEND_CPU) {
            norm.host = ClipGradientsByGlobalNorm(gradients, settings.grad_clip_norm);
        } else {
            // As with joint Adam, only a reporting batch needs the scalar on the host.
            norm.device = ClipGradientsByGlobalNormOnDevice(gradients, settings.grad_clip_norm);
        }
    }

    StepLayerByLayer(model, optimizer, params, gradients);
    return norm;
}

}  // namespace cyxwiz
