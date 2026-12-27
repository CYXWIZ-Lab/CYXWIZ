#pragma once

// The placement plan of a reinforcement learning run (the compute path
// standard): what each part of the run is placed on for the device the run
// bound, asked of the provider registry before the first step, with the path
// the registry of record expects for it. The same plan type and the same
// Strict blockers as a model graph's run (execution_placement_plan.h).
//
// Its parts carry the names of the run's compute path (rl/rl_common.h):
// "networks", "Adam" and, for PPO, "PPO sample", "PPO loss" and "PPO GAE", so
// the run's record joins the plan with what ran (compute_path_record.h).

#include "execution_placement_plan.h"
#include "dense_activation_configuration_policy.h"
#include "normalization_regularization_configuration_policy.h"
#include "rl/joint_adam_steps.h"
#include "rl_graph_compile.h"

#include <algorithm>
#include <string>
#include <vector>

namespace cyxwiz {

namespace rl_placement_detail {

// The parameter tensors of a network built from `layers` and its output
// layer: a weight and (unless its Bias is off) a bias per Dense layer, both for the head, and the scale
// and shift of each Layer Norm (RMS normalization has no shift)
inline size_t ParameterTensors(const std::vector<CompiledLayer>& layers) {
    size_t tensors = 2;  // the head's output layer
    for (const CompiledLayer& layer : layers) {
        if (layer.type == gui::NodeType::Dense) tensors += DenseHasBias(layer.parameters) ? 2 : 1;
        if (layer.type != gui::NodeType::LayerNorm) continue;
        NormalizationRegularizationConfiguration norm;
        ResolveNormalizationRegularizationConfiguration(layer.type, layer.parameters, norm);
        if (norm.elementwise_affine) tensors += norm.rms_norm ? 1 : 2;
    }
    return tensors;
}

// The tensors of the largest joint Adam step of a run, with the counts each
// trainer checks its own step against (rl/joint_adam_steps.h)
inline size_t JointAdamTensors(const RLTrainingConfiguration& c) {
    const size_t policy = ParameterTensors(c.policy_layers);
    const size_t value = ParameterTensors(c.value_layers);
    const size_t q = ParameterTensors(c.q_layers);
    switch (c.algorithm) {
        case RLAlgorithm::DQN: return rl::DqnAdamTensors(q);
        case RLAlgorithm::SAC:
            return std::max(rl::SacCriticsAdamTensors(q, c.sac.ent_coef_auto), rl::ActorAdamTensors(policy));
        case RLAlgorithm::TD3: return std::max(rl::Td3CriticsAdamTensors(q), rl::ActorAdamTensors(policy));
        case RLAlgorithm::PPO: break;
    }
    return rl::PpoAdamTensors(policy, value, !c.environment.discrete_actions);
}

}  // namespace rl_placement_detail

inline ExecutionPlacementPlan BuildRLExecutionPlacementPlan(const RLTrainingConfiguration& c,
                                                           const ExecutionDeviceContext& context) {
    ExecutionPlacementPlan plan;
    const std::string backend = context.effective_backend.empty() ? "arrayfire_unknown" : context.effective_backend;
    const NeuralDeviceTarget bound = NeuralTargetOfExecutionContext(context);
    const DeviceType requested = RequestedNeuralTargetOfExecutionContext(context).platform;
    const std::string learner = RLAlgorithmName(c.algorithm);
    const int learner_id = c.learner_node_id >= 0 ? c.learner_node_id : -4002;
    auto& registry = NeuralProviderRegistry::Instance();

    AppendExecutionPlacement(
        plan, MakeExecutionPlacementEntry(c.environment_node_id >= 0 ? c.environment_node_id : -4001, "environment",
                                          "RL.Environment", context, ExecutionPlacementStatus::DeclaredHostBoundary,
                                          "environment_step_host", "host",
                                          "The environment steps on the host: observations go to the device and "
                                          "actions come back every step."));

    // A part a provider runs or ArrayFire does, with the registry of record's expectation
    const auto add_part = [&](const char* name, const std::string& type, GpuOperationFamily family,
                              const std::string& provider_id, const std::string& reason, const std::string& detail) {
        const bool on_provider = !provider_id.empty();
        BackendPlacementEntry entry = MakeExecutionPlacementEntry(
            learner_id, name, type, context,
            on_provider ? ExecutionPlacementStatus::Provider : ExecutionPlacementStatus::ArrayFire,
            on_provider ? BackendPlacementReason::NativeProviderSelected : "rl_arrayfire",
            on_provider ? provider_id : backend,
            on_provider ? "Native provider selected on the bound device: " + provider_id + "."
                        : "ArrayFire operations on the bound device" + (detail.empty() ? std::string(".") : ": " + detail));
        StampComputePath(entry, family, requested, on_provider ? provider_id : std::string("arrayfire"), reason, detail);
        if (on_provider) {
            for (const auto& provider : registry.ListServing(bound)) {
                if (provider_id == provider->ProviderId()) {
                    entry.runtime_device = NeuralProviderRuntimeDevice(provider.get(), bound);
                    break;
                }
            }
        }
        AppendExecutionPlacement(plan, std::move(entry));
    };
    // The same for one provider request, asked for the bound device
    const auto add_op = [&](const char* name, const std::string& type, GpuOperationFamily family, NeuralOpRequest request) {
        request.target = bound;
        request.device_resident = true;
        request.dtype = DataType::Float32;
        const LayerProviderSelection selection = SelectLayerProvider({request});
        add_part(name, type, family, selection.provider ? std::string(selection.provider->ProviderId()) : std::string(),
                 selection.reason, selection.detail);
    };

    // The networks: fused whole on a provider, or layer by layer on ArrayFire.
    // Networks that are not a chain of Dense layers and fused activations are
    // not of the fused small-network family: they are a graph's Dense layers,
    // whose expected path is ArrayFire, so they are no deviation and no
    // Strict + path blocker. A chain the provider declines (its size, its
    // contract) stays the fused family's, off its expected path.
    const rl_device::NetworkForecast networks = ForecastRLNetworks(c, bound.platform, bound.device_id);
    add_part("networks", "RL." + learner + ".Networks",
             networks.not_a_chain ? GpuOperationFamily::DenseMatmul : GpuOperationFamily::FusedMlp,
             networks.fused ? networks.provider_id : std::string(), networks.reason, networks.detail);

    // The optimizers: one joint Adam step, or each optimizer tensor by tensor
    {
        NeuralOpRequest adam;
        adam.op = NeuralOp::AdamStep;
        adam.adam_tensors = rl_placement_detail::JointAdamTensors(c);
        adam.adam_learning_rate = 3e-4f;
        adam.adam_bias_correction1 = 1.0f - adam.adam_beta1;
        adam.adam_bias_correction2 = 1.0f - adam.adam_beta2;
        add_op("Adam", "RL." + learner + ".Adam", GpuOperationFamily::JointAdam, adam);
    }

    if (c.algorithm == RLAlgorithm::PPO) {
        const size_t copies = static_cast<size_t>(std::max(c.copies, 1));
        const size_t width = std::max<size_t>(c.policy_outputs, 1);
        const size_t rollout = copies * static_cast<size_t>(std::max(c.ppo.n_steps, 1));
        NeuralOpRequest sample;
        sample.op = NeuralOp::PpoSample;
        sample.batch = copies;
        sample.ppo_discrete = c.environment.discrete_actions;
        sample.ppo_width = width;
        add_op("PPO sample", "RL.PPO.Sample", GpuOperationFamily::PpoSample, sample);
        NeuralOpRequest loss = sample;
        loss.op = NeuralOp::PpoLoss;
        loss.batch = std::min(rollout, static_cast<size_t>(std::max(c.ppo.batch_size, 1)));
        add_op("PPO loss", "RL.PPO.Loss", GpuOperationFamily::PpoLoss, loss);
        NeuralOpRequest gae;
        gae.op = NeuralOp::PpoGae;
        gae.batch = copies;
        gae.ppo_steps = static_cast<size_t>(std::max(c.ppo.n_steps, 1));
        add_op("PPO GAE", "RL.PPO.Gae", GpuOperationFamily::PpoGae, gae);
    } else {
        AppendExecutionPlacement(
            plan, MakeExecutionPlacementEntry(learner_id, "replay buffer", "RL." + learner + ".ReplayBuffer", context,
                                              ExecutionPlacementStatus::ArrayFire, "replay_buffer_arrayfire", backend,
                                              "The replay buffer is kept and sampled on the bound ArrayFire device."));
    }

    FinishExecutionPlacementPlan(plan, context);
    return plan;
}

}  // namespace cyxwiz
