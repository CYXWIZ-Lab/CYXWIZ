#pragma once

// The device-resident contract of the small-network ops (NeuralOp::MlpForward
// and MlpBackward: a whole chain of Dense layers, biases and activations, one
// or two networks over the same rows, in a few launches), shared by every
// provider tenant that serves them (the NVIDIA and OpenCL modules): what a
// request must be for their kernels to take it, and the buffers a call must
// bring. One copy, so the providers cannot drift apart. The layout is
// documented on NeuralOpRequest (neural_provider.h).

#include "cyxwiz/neural_provider.h"

#include <cstddef>
#include <string>

namespace cyxwiz::mlp_contract {

inline constexpr size_t kMaxInputWidth = 1024;
inline constexpr size_t kMaxLayerWidth = 512;
inline constexpr size_t kMaxRows = size_t{1} << 20;
// The backward's gradient work-items each sum every row: past 65,536 rows a
// launch could outlast the display driver's watchdog
inline constexpr size_t kMaxBackwardRows = size_t{1} << 16;

// Network n's chain of a request (0: mlp_*, 1: mlp2_*)
struct Chain {
    size_t layers;
    const size_t* widths;
    const NeuralActivation* acts;
    float slope;
    float alpha;
};

inline Chain ChainOf(const NeuralOpRequest& r, size_t n) {
    if (n == 0) return {r.mlp_layers, r.mlp_widths, r.mlp_activations, r.mlp_negative_slope, r.mlp_elu_alpha};
    return {r.mlp2_layers, r.mlp2_widths, r.mlp2_activations, r.mlp2_negative_slope, r.mlp2_elu_alpha};
}

// Z's width: every layer's pre-activation, side by side
inline size_t ZWidth(const Chain& c) {
    size_t width = 0;
    for (size_t l = 0; l < c.layers; ++l) width += c.widths[l + 1];
    return width;
}

// Why the small-network kernels do not take `r`; empty when they do. Every
// limit on the rows is a maximum: a request taken at some rows is taken at
// fewer, so a run that plans with its largest calls (FusedMlp::PlanFor) is
// served at every call it makes (a short last minibatch). Keep it so.
inline std::string Error(const NeuralOpRequest& r) {
    if (r.op != NeuralOp::MlpForward && r.op != NeuralOp::MlpBackward)
        return std::string(NeuralOpName(r.op)) + " is not a small-network op";
    if (!r.device_resident) return "mlp ops run device-resident only";
    if (r.dtype != DataType::Float32) return "mlp ops are Float32 only";
    if (r.mlp_networks < 1 || r.mlp_networks > 2) return "mlp runs one or two networks per launch";
    if (r.batch < 1 || r.batch > kMaxRows) return "mlp needs 1 to 1,048,576 rows";
    if (r.op == NeuralOp::MlpBackward && r.batch > kMaxBackwardRows) return "mlp_backward takes up to 65,536 rows";
    if (r.op == NeuralOp::MlpBackward && !r.mlp_parameter_gradients && !r.mlp_input_gradient)
        return "mlp_backward gives the parameters' gradients, the input's, or both";
    if (r.mlp_networks == 2 && r.mlp2_widths[0] != r.mlp_widths[0]) return "two mlp networks need the same input width";
    for (size_t n = 0; n < r.mlp_networks; ++n) {
        const Chain c = ChainOf(r, n);
        if (c.layers < 1 || c.layers > NeuralOpRequest::kMaxMlpLayers) return "mlp needs 1 to 8 layers";
        if (c.widths[0] < 1 || c.widths[0] > kMaxInputWidth) return "mlp input width must be 1 to 1024";
        for (size_t l = 1; l <= c.layers; ++l)
            if (c.widths[l] < 1 || c.widths[l] > kMaxLayerWidth) return "mlp layer widths must be 1 to 512";
        for (size_t l = 0; l < c.layers; ++l) {
            switch (c.acts[l]) {
            case NeuralActivation::None: case NeuralActivation::Relu: case NeuralActivation::Gelu:
            case NeuralActivation::Swish: case NeuralActivation::Elu: case NeuralActivation::Selu:
            case NeuralActivation::Tanh: case NeuralActivation::Sigmoid: case NeuralActivation::LeakyRelu:
                break;
            default:
                return "mlp activation not supported (none, relu, leaky relu, elu, selu, gelu, swish, tanh, sigmoid)";
            }
        }
    }
    return {};
}

// Why `buffers` do not fit `r`, a request Error takes; empty when they do.
//   MlpForward   inputs  X, then each network's W_1, b_1 ... W_L, b_L
//                outputs each network's Y; when training, then each Z
//   MlpBackward  inputs  X, then each network's W_1 ... W_L, Z, dY
//                outputs each network's dW_1, db_1 ... (with the parameters'
//                gradients); with the input's gradient, then each dX
inline std::string BufferError(const NeuralOpRequest& r, const NeuralDeviceOpBuffers& buffers) {
    const size_t nets = r.mlp_networks, rows = r.batch;
    const auto& in = buffers.inputs;
    const auto& out = buffers.outputs;
    if (r.op == NeuralOp::MlpForward) {
        size_t weights_in = 0;
        for (size_t n = 0; n < nets; ++n) weights_in += 2 * ChainOf(r, n).layers;
        bool ok = in.size() == 1 + weights_in && out.size() == nets * (r.training ? 2u : 1u) &&
                  in[0].elements == rows * r.mlp_widths[0];
        for (size_t n = 0, i = 1; ok && n < nets; ++n) {
            const Chain c = ChainOf(r, n);
            for (size_t l = 0; ok && l < c.layers; ++l, i += 2)
                ok = in[i].elements == c.widths[l + 1] * c.widths[l] && in[i + 1].elements == c.widths[l + 1];
            ok = ok && out[n].elements == rows * c.widths[c.layers] &&
                 (!r.training || out[nets + n].elements == rows * ZWidth(c));
        }
        if (!ok) return "mlp_forward buffers do not match the request (X, each network's W_1, b_1 ... -> each Y[, each Z])";
        return {};
    }
    size_t inputs = 1, gradients = 0;
    for (size_t n = 0; n < nets; ++n) {
        const Chain c = ChainOf(r, n);
        inputs += c.layers + 2;
        if (r.mlp_parameter_gradients) gradients += 2 * c.layers;
    }
    const size_t outputs = gradients + (r.mlp_input_gradient ? nets : 0);  // the dX outputs follow the gradients
    bool ok = in.size() == inputs && out.size() == outputs && in[0].elements == rows * r.mlp_widths[0];
    for (size_t n = 0, i = 1, o = 0; ok && n < nets; ++n) {
        const Chain c = ChainOf(r, n);
        for (size_t l = 0; ok && l < c.layers; ++l, ++i) {
            const size_t weights = c.widths[l + 1] * c.widths[l];
            ok = in[i].elements == weights;
            if (!r.mlp_parameter_gradients) continue;
            ok = ok && out[o].elements == weights && out[o + 1].elements == c.widths[l + 1];
            o += 2;
        }
        ok = ok && in[i].elements == rows * ZWidth(c) && in[i + 1].elements == rows * c.widths[c.layers];
        i += 2;
        if (ok && r.mlp_input_gradient) ok = out[gradients + n].elements == rows * r.mlp_widths[0];
    }
    if (!ok) {
        return "mlp_backward buffers do not match the request (X, each network's W_1 ... W_L, Z, dY -> "
               "each network's dW_1, db_1 ...[, each dX])";
    }
    return {};
}

}  // namespace cyxwiz::mlp_contract
