#pragma once

// The device-resident contracts of PPO's three operations (the rollout step's
// sampling, the minibatch loss and the advantages, GAE), shared by every
// provider tenant that serves them (the NVIDIA and OpenCL modules): what a
// request must be for their kernels to take it, and the buffers a call must
// bring. One copy, so the providers cannot drift apart. The layouts are
// documented on NeuralOpRequest (neural_provider.h).

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <string>

namespace cyxwiz::ppo_contract {

// The most rows one sampling call takes, and one loss call (its kernel runs
// as one work-group)
inline constexpr size_t kMaxSampleRows = size_t{1} << 20;
inline constexpr size_t kMaxLossRows = size_t{1} << 16;
// The most choices of a categorical policy, and actions of a Gaussian one
inline constexpr size_t kMaxChoices = 64;
inline constexpr size_t kMaxActions = 32;
// The most steps times copies one GAE call takes: the kernels index with int
inline constexpr size_t kMaxGaeElements = size_t{1} << 26;

// Why the PPO kernels do not take `r`; empty when they do.
inline std::string Error(const NeuralOpRequest& r) {
    const std::string name = NeuralOpName(r.op);
    if (r.op != NeuralOp::PpoSample && r.op != NeuralOp::PpoLoss && r.op != NeuralOp::PpoGae)
        return name + " is not one of PPO's operations";
    if (!r.device_resident) return name + " runs device-resident only";
    if (r.dtype != DataType::Float32) return name + " is Float32 only";
    if (r.op == NeuralOp::PpoGae) {
        if (r.batch < 1 || r.ppo_steps < 1 || r.batch > kMaxGaeElements / r.ppo_steps)
            return "ppo_gae needs 1 to 2^26 steps x copies";
        return {};
    }
    if (r.op == NeuralOp::PpoSample && (r.batch < 1 || r.batch > kMaxSampleRows))
        return "ppo_sample takes 1 to 1,048,576 rows";
    if (r.op == NeuralOp::PpoLoss && (r.batch < 1 || r.batch > kMaxLossRows))
        return "ppo_loss takes 1 to 65,536 rows";
    if (r.ppo_width < 1 || r.ppo_width > (r.ppo_discrete ? kMaxChoices : kMaxActions))
        return name + " takes 1 to 64 choices or 1 to 32 actions";
    return {};
}

// Why `buffers` do not fit `r`, a request Error takes; empty when they do.
inline std::string BufferError(const NeuralOpRequest& r, const NeuralDeviceOpBuffers& buffers) {
    const auto& in = buffers.inputs;
    const auto& out = buffers.outputs;
    const size_t rows = r.batch, width = r.ppo_width;
    if (r.op == NeuralOp::PpoGae) {
        const size_t n = rows * r.ppo_steps;
        if (in.size() != 4 || out.size() != 2 || in[0].elements != n || in[1].elements != n || in[2].elements != n ||
            in[3].elements != rows || out[0].elements != n || out[1].elements != n)
            return "ppo_gae buffers do not match (rewards, values, dones, last_values -> advantages, returns)";
        return {};
    }
    const bool discrete = r.ppo_discrete;
    const size_t actions = discrete ? 1 : width;
    if (r.op == NeuralOp::PpoSample) {
        if (in.size() != (discrete ? 2u : 3u) || out.size() != 1 || in[0].elements != rows * width ||
            in[1].elements != rows || (!discrete && in[2].elements != width) ||
            out[0].elements != rows * (2 + actions))
            return "ppo_sample buffers do not match (head, value[, log_std] -> packed)";
        return {};
    }
    if (in.size() != (discrete ? 7u : 8u) || out.size() != (discrete ? 4u : 5u) || in[0].elements != rows * width ||
        in[1].elements != rows || in[2].elements != rows * actions || in[3].elements != rows ||
        in[4].elements != rows || in[5].elements != rows || in[6].elements != rows ||
        (!discrete && in[7].elements != width) || out[0].elements != rows * width || out[1].elements != rows ||
        out[2].elements != rows || out[3].elements != 6 || (!discrete && out[4].elements != width))
        return "ppo_loss buffers do not match (head, value, actions, old_log_prob, advantages, returns, "
               "old_values[, log_std] -> grad_head, grad_value, log_prob, statistics[, grad_log_std])";
    return {};
}

}  // namespace cyxwiz::ppo_contract
