#include "cyxwiz/layers/recurrent.h"
#include "cyxwiz/neural_provider.h"
#include "cyxwiz/neural_provider_dispatch.h"
#include "layer_arrayfire_utils.h"
#include "layer_recurrent_utils.h"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>
#include "../arrayfire_matmul.h"

namespace cyxwiz {

namespace {

int LstmAfBackwardEvalInterval() {
    const char* value = std::getenv("CYXWIZ_LSTM_AF_BACKWARD_EVAL_INTERVAL");
    if (!value || value[0] == '\0') {
        return 1;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return parsed > 0 ? static_cast<int>(parsed) : 1;
}

}  // namespace

Tensor LSTMLayer::Backward(const Tensor& grad_output) {
    if (bidirectional_) {
        return recurrent_detail::BidirectionalBackward(
            forward_levels_, reverse_levels_, grad_output, batch_first_,
            static_cast<size_t>(hidden_size_), dropout_masks_, forward_lengths_.get());
    }
    if (forward_lengths_) {
        // A padded batch: no gradient reaches a step past its row's length
        return BackwardArrayFire(recurrent_detail::MaskPastLength(grad_output, *forward_lengths_));
    }
    if (provider_forward_used_) {
        provider_forward_used_ = false;
        Tensor grad_input;
        if (TryProviderBackward(grad_output, grad_input)) {
            return grad_input;
        }
        // The provider forward left no device caches: run the ArrayFire
        // forward for this input and stay off the provider for this layer.
        provider_disabled_after_failure_ = true;
        ForwardArrayFire(cached_input_, false);
    }
    return BackwardArrayFire(grad_output);
}

bool LSTMLayer::TryProviderBackward(const Tensor& grad_output, Tensor& grad_input) {
    const auto& in_shape = cached_input_.Shape();
    const size_t gate_width = static_cast<size_t>(4 * hidden_size_);
    const size_t hidden = static_cast<size_t>(hidden_size_);
    const NeuralOpRequest provider_request = RecurrentProviderRequest(
        NeuralOp::LstmBackward, CaptureCurrentNeuralDeviceTarget(),
        {in_shape[0], in_shape[1], in_shape[2], hidden, static_cast<size_t>(num_layers_)});
    Tensor result(in_shape);
    NeuralOpBuffers buffers;
    buffers.inputs = {&cached_input_, &grad_output};
    buffers.outputs = {&result};
    for (size_t l = 0; l < static_cast<size_t>(num_layers_); ++l) {
        const size_t in = l == 0 ? in_shape[2] : hidden;
        grad_W_ih_[l] = Tensor::Zeros({gate_width, in});
        grad_W_hh_[l] = Tensor::Zeros({gate_width, hidden});
        grad_b_ih_[l] = Tensor::Zeros({gate_width});
        grad_b_hh_[l] = Tensor::Zeros({gate_width});
        buffers.weights.push_back(&W_ih_[l]);
        buffers.weights.push_back(&W_hh_[l]);
        buffers.weights.push_back(&b_ih_[l]);
        buffers.weights.push_back(&b_hh_[l]);
        buffers.gradients.push_back(&grad_W_ih_[l]);
        buffers.gradients.push_back(&grad_W_hh_[l]);
        buffers.gradients.push_back(&grad_b_ih_[l]);
        buffers.gradients.push_back(&grad_b_hh_[l]);
    }
    if (!DispatchNeuralProviderOp(provider_request, "LSTM", [&](INeuralNetworkProvider& provider) {
            return provider.Execute(provider_request, buffers);
        })) {
        return false;
    }
    grad_input = result;
    return true;
}

Tensor LSTMLayer::BackwardArrayFire(const Tensor& grad_output) {
    if (cached_inputs_.size() != static_cast<size_t>(num_layers_)) {
        throw std::runtime_error("LSTMLayer::Backward needs a Forward first");
    }
    const auto& top_h = cached_hidden_states_.back().Shape();  // [seq + 1, batch, H]
    const size_t seq = top_h[0] - 1;
    const size_t batch = top_h[1];
    const size_t hidden = static_cast<size_t>(hidden_size_);
    const std::vector<size_t> expected_grad = batch_first_ ? std::vector<size_t>{batch, seq, hidden}
                                                           : std::vector<size_t>{seq, batch, hidden};
    if (grad_output.Shape() != expected_grad) {
        throw std::invalid_argument("LSTMLayer::Backward gradient does not match the Forward output shape");
    }
    try {
        const int eval_interval = LstmAfBackwardEvalInterval();
        const int seq_i = CheckedIntDim(seq, "seq_len");
        const int batch_i = CheckedIntDim(batch, "batch_size");
        const int H = hidden_size_;
        const int G = 4 * H;

        af::array layer_grad = grad_output.GetSemanticArray();
        if (batch_first_) {
            layer_grad = af::reorder(layer_grad, 1, 0, 2);
        }
        // A padded batch: a step past a row's length froze h and c, so there
        // the gates get no gradient (nothing reaches the weights or x_t) and
        // dh / dc pass through unchanged.
        const af::array valid_steps = forward_lengths_ ? recurrent_detail::ValidSteps(*forward_lengths_) : af::array();

        for (int layer = num_layers_ - 1; layer >= 0; --layer) {
            const af::array W_ih = W_ih_[layer].GetSemanticArray();
            const af::array W_hh = W_hh_[layer].GetSemanticArray();
            const auto level_input =
                recurrent_detail::ReadLevelInput(cached_inputs_, cached_hidden_states_, dropout_masks_, layer);
            const af::array cached_gates = cached_gates_[layer].GetSemanticArray();
            const af::array cached_h = cached_hidden_states_[layer].GetSemanticArray();
            const af::array cached_c = cached_cell_states_[layer].GetSemanticArray();
            const size_t in = cached_inputs_[layer].Shape()[2];
            const int in_i = CheckedIntDim(in, "layer_input_size");

            af::array dW_ih = af::constant(0.0f, af::dim4(G, in_i));
            af::array dW_hh = af::constant(0.0f, af::dim4(G, H));
            af::array db = af::constant(0.0f, af::dim4(G));
            af::array dh_next = af::constant(0.0f, af::dim4(batch_i, H));
            af::array dc_next = af::constant(0.0f, af::dim4(batch_i, H));
            af::array d_layer_input = af::constant(0.0f, af::dim4(seq_i, batch_i, in_i));

            for (int t = seq_i - 1; t >= 0; --t) {
                // h_prev / c_prev: state before step t (cache index t);
                // c_t: after it (t + 1); gates: pre-activations of step t.
                const af::array h_prev = af::moddims(cached_h(t, af::span, af::span), af::dim4(batch_i, H));
                const af::array c_prev = af::moddims(cached_c(t, af::span, af::span), af::dim4(batch_i, H));
                const af::array c_t = af::moddims(cached_c(t + 1, af::span, af::span), af::dim4(batch_i, H));
                const af::array gates = af::moddims(cached_gates(t, af::span, af::span), af::dim4(batch_i, G));
                const af::array i_gate = af::sigmoid(gates(af::span, af::seq(0, H - 1)));
                const af::array f_gate = af::sigmoid(gates(af::span, af::seq(H, 2 * H - 1)));
                const af::array g_gate = af::tanh(gates(af::span, af::seq(2 * H, 3 * H - 1)));
                const af::array o_gate = af::sigmoid(gates(af::span, af::seq(3 * H, 4 * H - 1)));

                const af::array dh =
                    af::moddims(layer_grad(t, af::span, af::span), af::dim4(batch_i, H)) + dh_next;
                const af::array tanh_c = af::tanh(c_t);
                const af::array do_pre = dh * tanh_c * o_gate * (1.0f - o_gate);
                const af::array dc = dh * o_gate * (1.0f - tanh_c * tanh_c) + dc_next;
                const af::array df_pre = dc * c_prev * f_gate * (1.0f - f_gate);
                const af::array di_pre = dc * g_gate * i_gate * (1.0f - i_gate);
                const af::array dg_pre = dc * i_gate * (1.0f - g_gate * g_gate);
                const af::array keep = forward_lengths_ ? recurrent_detail::StepRows(valid_steps, t, H) : af::array();
                dc_next = forward_lengths_ ? af::select(keep, dc * f_gate, dc_next) : dc * f_gate;

                const af::array dgates_step = af::join(1, di_pre, df_pre, dg_pre, do_pre);
                const af::array dgates =
                    forward_lengths_ ? af::select(af::tile(keep, 1, 4), dgates_step, 0.0) : dgates_step;
                const af::array x_t = level_input.At(t);
                dW_ih = dW_ih + cyxwiz::DeviceMatMul(af::transpose(dgates), x_t);
                dW_hh = dW_hh + cyxwiz::DeviceMatMul(af::transpose(dgates), h_prev);
                db = db + af::moddims(af::sum(dgates, 0), af::dim4(G));
                d_layer_input(t, af::span, af::span) =
                    af::moddims(cyxwiz::DeviceMatMul(dgates, W_ih), af::dim4(1, batch_i, in_i));
                dh_next = forward_lengths_ ? af::select(keep, cyxwiz::DeviceMatMul(dgates, W_hh), dh)
                                           : cyxwiz::DeviceMatMul(dgates, W_hh);
                const int reverse_step = seq_i - 1 - t;
                if (eval_interval <= 1 || reverse_step % eval_interval == 0 || t == 0) {
                    dW_ih.eval();
                    dW_hh.eval();
                    db.eval();
                    d_layer_input.eval();
                    dh_next.eval();
                    dc_next.eval();
                }
            }

            dW_ih.eval();
            dW_hh.eval();
            db.eval();
            const size_t gates_size = static_cast<size_t>(G);
            grad_W_ih_[layer] = Tensor::FromSemanticArray(dW_ih, {gates_size, in});
            grad_W_hh_[layer] = Tensor::FromSemanticArray(dW_hh, {gates_size, hidden});
            grad_b_ih_[layer] = Tensor::FromSemanticArray(db, {gates_size});
            grad_b_hh_[layer] = Tensor::FromSemanticArray(db.copy(), {gates_size});

            // The layer below fed this one through its dropout mask.
            if (layer > 0 && static_cast<size_t>(layer - 1) < dropout_masks_.size()) {
                d_layer_input = d_layer_input * dropout_masks_[static_cast<size_t>(layer - 1)].GetSemanticArray();
            }
            d_layer_input.eval();
            layer_grad = d_layer_input;
        }

        if (batch_first_) {
            layer_grad = af::reorder(layer_grad, 1, 0, 2);
        }
        layer_grad.eval();
        return Tensor::FromSemanticArray(layer_grad, cached_input_.Shape());
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LSTMLayer::Backward failed on the ArrayFire device: ") +
                                 e.what());
    }
}

} // namespace cyxwiz
