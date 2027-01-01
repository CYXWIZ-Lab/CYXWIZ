// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Multiply-adds of one sample through a layer (TOFIX129 D11), counted the
// way PyTorch's torch.utils.flop_counter counts FLOPs, halved (one
// multiply-add = two FLOPs): matrix products only; attention as its plain
// matrix products; recurrent layers by their weight matrices times the
// sequence length; pooling, activations, normalization and reshapes count
// nothing. The Engine's Model > Summary (from a compiled graph) and
// pycyxwiz.model.summary (from a Sequential's modules) both fill a
// LayerCostInput and count here, so the two agree; checked against PyTorch
// (the Engine's model_summary truth test).

#include "cyxwiz/api_export.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

enum class LayerCostKind {
    None,             // no multiply-adds (pooling, activations, norms, reshapes)
    Dense,            // also a time-distributed dense: each position separately
    Conv1D,
    Conv2D,
    DepthwiseConv2D,
    Conv3D,
    ConvTranspose2D,
    LSTM,
    GRU,
    RNN,
    Attention,        // multi-head self-attention
    TransformerBlock, // self-attention + feed-forward
    LinearAttention,
    SqueezeExcitation, // the gate's two small dense layers on the pooled channels (hidden = squeeze width)
    AttentivePool      // the two dense layers that score each step (hidden = attention width)
};

// One layer, for one sample. Shapes in CyxWiz's layout: [features],
// [length, width], [H, W, C], [D, H, W, C].
struct CYXWIZ_API LayerCostInput {
    LayerCostKind kind = LayerCostKind::None;
    std::vector<size_t> input, output;
    long long kernel = 0;            // convolutions: the (square / cubic) kernel side
    long long groups = 1;            // Conv1D: channel groups (each output reads C / groups inputs)
    long long hidden = 0;            // recurrent: hidden size; squeeze-excitation: squeeze width; attentive pool: attention width
    long long stacked = 1;           // recurrent: layers stacked in this one; transformer block: passes (repeat)
    bool bidirectional = false;      // recurrent
    long long heads = 1;             // attention
    long long kv_heads = 0;          // attention: key / value heads (0 = heads)
    long long feedforward = 0;       // transformer block: feed-forward width
    bool gated = false;              // transformer block: a gated (3-matrix) feed-forward
    bool context = false;            // attentive pool: each step is read with the row's mean and std (3 x the width)
};

struct CYXWIZ_API LayerCost {
    bool counted = false;  // false: why not is in `formula`
    long long value = 0;   // multiply-adds of one sample
    std::string formula;   // "26·26·32 · 3·3·1 = 194,688"
};

// Distinguish an unrepresentable cost from an operation without an estimate.
// Keep the existing LayerCost layout and the zero placeholder for both.
inline constexpr const char* kMultiplyAddsOutOfRange = "multiply-add count out of range";

CYXWIZ_API LayerCost CountMultiplyAdds(const LayerCostInput& layer);

class Module;

// A SequentialModel module's sizes for the counter (CostInput of the
// convolution, dense, recurrent and attention modules), for one sample's
// input and output shapes. Other modules (pooling, activations, norms,
// reshapes, a Python module) give kind None.
CYXWIZ_API LayerCostInput ModuleCostInput(const Module& module, const std::vector<size_t>& input,
                                          const std::vector<size_t>& output);

}  // namespace cyxwiz
