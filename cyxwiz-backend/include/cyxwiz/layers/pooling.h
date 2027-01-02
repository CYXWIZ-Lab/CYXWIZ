// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/api_export.h"
#include "cyxwiz/layers/layer_base.h"
#include "cyxwiz/sequence_lengths.h"
#include "cyxwiz/tensor.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// ============================================================================
// MaxPool2D Layer - 2D Max Pooling using ArrayFire
// ============================================================================

class CYXWIZ_API MaxPool2DLayer : public Layer {
public:
    /**
     * Create a 2D max pooling layer
     * @param pool_size Size of the pooling window (assumes square)
     * @param stride Stride of the pooling (default: same as pool_size)
     * @param padding Padding added to input (default: 0)
     */
    MaxPool2DLayer(int pool_size, int stride = -1, int padding = 0);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "MaxPool2D"; }

private:
    int pool_size_;
    int stride_;
    int padding_;

    Tensor max_indices_;  // Store indices for backward pass
    bool has_forward_ = false;
};

// ============================================================================
// AvgPool2D Layer - 2D Average Pooling using ArrayFire
// ============================================================================

class CYXWIZ_API AvgPool2DLayer : public Layer {
public:
    /**
     * Create a 2D average pooling layer
     * @param pool_size Size of the pooling window (assumes square)
     * @param stride Stride of the pooling (default: same as pool_size)
     * @param padding Padding added to input (default: 0)
     */
    AvgPool2DLayer(int pool_size, int stride = -1, int padding = 0);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "AvgPool2D"; }

private:
    int pool_size_;
    int stride_;
    int padding_;
    bool has_forward_ = false;
};

// ============================================================================
// MaxPool1D / AvgPool1D Layers - pooling along the steps of [L, C, N]
// ============================================================================

// torch.nn.MaxPool1d(pool_size, stride, padding) on [L, C, N] (the batch
// last; ceil_mode False, dilation 1): L_out = floor((L + 2 padding -
// pool_size) / stride) + 1; padding at most half the pool size. Each window
// keeps its largest value; the window's step that takes the gradient is
// chosen by torch's rule, by construction (the same on every backend): the
// first real step whose value is greater than every earlier one's, or NaN
// (so a tie goes to the earliest step, a NaN to the last NaN). With lengths
// (SetSequenceLengths, for the next Forward and its Backward) row b reads its
// steps 0 .. lengths[b] - 1 only: the padded steps are never read, as torch's
// padding is not; its output steps from SequenceLengthAfterWindow(lengths[b])
// on are 0 and no gradient flows from or to a padded step, so the row gives
// at its own steps what it gives alone. Overlapping windows add their
// gradients.
//
// BatchFirst reads and gives [N, L, C] instead: the same kernel, its input and
// output turned on the device in Forward and in Backward, so the same bits.
class CYXWIZ_API MaxPool1DLayer : public Layer {
public:
    // stride -1: the pool size.
    MaxPool1DLayer(int pool_size, int stride = -1, int padding = 0,
                   SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    // Lengths of the input's steps for the next Forward; null: every step is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { lengths_ = std::move(lengths); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "MaxPool1D"; }
    SequenceWindow Window() const;
    SequenceTimeAxis Axis() const { return axis_; }

private:
    Tensor ForwardTimeFirst(const Tensor& input);
    Tensor BackwardTimeFirst(const Tensor& grad_output);

    int pool_size_;
    int stride_;
    int padding_;
    SequenceTimeAxis axis_;
    std::shared_ptr<const SequenceLengths> lengths_;
    // What the last Forward kept for its Backward.
    std::shared_ptr<const SequenceLengths> forward_lengths_;
    std::shared_ptr<const SequenceLengths> output_lengths_;
    std::vector<size_t> input_shape_;
    Tensor taps_;  // [L_out, C, N] int32: the window step holding the maximum (-1: none)
    bool has_forward_ = false;
};

// torch.nn.AvgPool1d(pool_size, stride, padding) on [L, C, N] (ceil_mode
// False, count_include_pad True): the window's sum over its steps inside the
// sequence, divided by pool_size (the zero padding counts). With lengths, as
// MaxPool1DLayer: a padded step is read as 0 (the clip alone has zero padding
// there), the output steps after a row's own are 0, no gradient flows from or
// to a padded step. BatchFirst: [N, L, C], as MaxPool1DLayer.
class CYXWIZ_API AvgPool1DLayer : public Layer {
public:
    AvgPool1DLayer(int pool_size, int stride = -1, int padding = 0,
                   SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { lengths_ = std::move(lengths); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "AvgPool1D"; }
    SequenceWindow Window() const;
    SequenceTimeAxis Axis() const { return axis_; }

private:
    Tensor ForwardTimeFirst(const Tensor& input);
    Tensor BackwardTimeFirst(const Tensor& grad_output);

    int pool_size_;
    int stride_;
    int padding_;
    SequenceTimeAxis axis_;
    std::shared_ptr<const SequenceLengths> lengths_;
    std::shared_ptr<const SequenceLengths> forward_lengths_;
    std::shared_ptr<const SequenceLengths> output_lengths_;
    std::vector<size_t> input_shape_;
    bool has_forward_ = false;
};

// ============================================================================
// GlobalAvgPool2D Layer - Global Average Pooling
// ============================================================================

class CYXWIZ_API GlobalAvgPool2DLayer : public Layer {
public:
    GlobalAvgPool2DLayer() = default;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "GlobalAvgPool2D"; }

private:
    bool has_forward_ = false;
};

// ============================================================================
// GlobalMaxPool2D Layer - each channel's maximum over H and W
// ============================================================================

// [H,W,C,N] -> [C,N] (torch adaptive_max_pool2d(x, 1)); the gradient goes to
// the first position holding the maximum.
class CYXWIZ_API GlobalMaxPool2DLayer : public Layer {
public:
    GlobalMaxPool2DLayer() = default;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "GlobalMaxPool2D"; }

private:
    bool has_forward_ = false;
};

// ============================================================================
// AdaptiveAvgPool2D Layer - average pooling to a fixed output size
// ============================================================================

// [H,W,C,N] -> [out_h,out_w,C,N] (torch AdaptiveAvgPool2d): output bin i
// averages input rows floor(i*H/out_h) .. ceil((i+1)*H/out_h) - 1, likewise
// for columns. Bins may overlap; out may exceed H.
class CYXWIZ_API AdaptiveAvgPool2DLayer : public Layer {
public:
    AdaptiveAvgPool2DLayer(int out_h, int out_w);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override { return "AdaptiveAvgPool2D"; }

private:
    int out_h_;
    int out_w_;
    bool has_forward_ = false;
};

// ============================================================================
// SequencePool Layer - pooling over time that reads each row's length
// ============================================================================

// What a SequencePoolLayer gives per row and feature, over the row's steps.
enum class SequencePoolStatistic {
    Mean,     // [N,F]: the mean
    Max,      // [N,F]: the maximum; the gradient goes to the first step holding it
    MeanStd,  // [N,2F]: the means, then the standard deviations (statistics pooling, x-vector)
};

// Pools each row of a padded batch over its own steps only; without lengths
// every step is real. With lengths (SetSequenceLengths, kept for the next
// Forward and its Backward) row b reads steps 0 .. lengths[b] - 1. Mean: the
// sum of its steps divided by lengths[b]. Max: the largest of its steps (a
// padded step never wins, whatever it holds); the gradient goes to the first
// step holding it, as torch.max(dim), on every backend (the step is found as
// the smallest one equal to the maximum, not taken from the reduction). A NaN
// among a row's real steps makes its maximum NaN with the gradient at the
// first NaN step, as torch.max(dim); its mean and std are NaN, as torch's.
// Std: the population std over its steps with the epsilon inside the root,
// sqrt(sum((x - mean)^2) / lengths[b] + std_epsilon), as BatchNorm and
// LayerNorm; a one-step row gives sqrt(std_epsilon) and a gradient of 0. The
// padded steps are never read (NaN or Inf there change nothing) and get a
// gradient of exactly 0. A row whose length is 0 pools to 0 (its std to
// sqrt(std_epsilon)) with no gradient (the batchers never give one). A batch
// whose lengths are all T gives what it gives without lengths, bit for bit.
// Output [N,F] rows ([N,2F] for MeanStd: the means, then the stds).
class CYXWIZ_API SequencePoolLayer : public Layer {
public:
    explicit SequencePoolLayer(SequencePoolStatistic statistic,
                               SequenceTimeAxis axis = SequenceTimeAxis::BatchFirst,
                               float std_epsilon = 1e-5f);

    // Lengths for the next Forward (and its Backward); null: every step is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { lengths_ = std::move(lengths); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, Tensor>&) override {}
    std::string GetName() const override;

    SequencePoolStatistic Statistic() const { return statistic_; }
    SequenceTimeAxis Axis() const { return axis_; }
    float StdEpsilon() const { return std_epsilon_; }

private:
    SequencePoolStatistic statistic_;
    SequenceTimeAxis axis_;
    float std_epsilon_;
    std::shared_ptr<const SequenceLengths> lengths_;
    // What the last Forward kept for its Backward (the lengths above too).
    std::vector<size_t> input_shape_;
    Tensor centred_;  // [N,T,F]: x - mean at the valid steps, 0 at the pads (MeanStd)
    Tensor std_;      // [N,F] (MeanStd)
    Tensor argmax_;   // [N,F] int32: the step holding the maximum (Max)
    bool has_forward_ = false;
};

// ============================================================================
// AttentivePool Layer - weighted statistics over time, the weights learned
// ============================================================================

// Attentive statistics pooling with one weight per step and channel (ECAPA-TDNN,
// Desplanques et al. 2020, equations 1 to 4). For row n, step t, channel c:
//     score   e = V tanh(W h + b) + k
//     weight  a = softmax of e over the row's own steps, each channel alone
//     mean    m = sum over t of a x
//     std     s = sqrt(sum over t of a (x - m)^2 + std_epsilon)
// h is the step's C values; with `context` it is 3C wide: the step, then the
// plain mean and the plain std of the row's own steps (SequencePoolLayer's
// MeanStd, the same epsilon), the same for every step, so that a step is
// weighed against the whole recording. Input [N,T,C] (or [T,C,N]), output
// [N,2C]: the means, then the stds. The variance is summed from the centred
// steps, so it is never below 0 and needs no floor beyond the epsilon.
//
// With lengths (SetSequenceLengths, kept for the next Forward and its Backward)
// row n reads steps 0 .. lengths[n] - 1 only: the padded steps get a weight and
// a gradient of exactly 0 and are never read (NaN there changes nothing). A row
// of length 0 gives 0 and passes no gradient. Lengths that are all T give what
// no lengths give, bit for bit (OpenCL's compiler may round the two kernels
// apart). A row of one step has weight 1: its mean is the step and its std
// sqrt(std_epsilon).
//
// Parameters, made as LinearLayer makes its own: attention_weight [A, C or 3C]
// (W), attention_bias [A] (b), score_weight [C, A] (V), score_bias [C] (k).
// score_bias is in the paper's equation and does nothing: the same value added
// to every step of a channel leaves the softmax as it was. Its gradient is
// therefore given as exactly 0 rather than the rounding left by summing it,
// which an optimizer that divides by the gradient's size would step along.
class CYXWIZ_API AttentivePoolLayer : public Layer {
public:
    // channels: C. attention_size: A, the width the scores are made from.
    explicit AttentivePoolLayer(size_t channels, size_t attention_size = 128, bool context = true,
                                SequenceTimeAxis axis = SequenceTimeAxis::BatchFirst, float std_epsilon = 1e-5f);

    // Lengths for the next Forward (and its Backward); null: every step is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { lengths_ = std::move(lengths); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    // Takes the names it holds; throws std::invalid_argument for another shape.
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients();
    // Lets go of the last Backward's gradients (GetGradients then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() {
        attention_weight_grad_ = attention_bias_grad_ = score_weight_grad_ = score_bias_grad_ = Tensor();
    }
    std::string GetName() const override;

    size_t Channels() const { return channels_; }
    size_t AttentionSize() const { return attention_size_; }
    bool Context() const { return context_ != nullptr; }
    SequenceTimeAxis Axis() const { return axis_; }
    float StdEpsilon() const { return std_epsilon_; }

private:
    size_t channels_;
    size_t attention_size_;
    SequenceTimeAxis axis_;
    float std_epsilon_;
    std::unique_ptr<SequencePoolLayer> context_;  // the row's plain mean and std (null: no context)
    std::shared_ptr<const SequenceLengths> lengths_;
    Tensor attention_weight_, attention_bias_, score_weight_, score_bias_;
    Tensor attention_weight_grad_, attention_bias_grad_, score_weight_grad_, score_bias_grad_;
    // What the last Forward kept for its Backward (the lengths above too).
    std::vector<size_t> input_shape_;
    Tensor steps_;          // [N,T,C]: the input, 0 at the pads
    Tensor hidden_;         // [N,T,A]: tanh(W h + b)
    Tensor weights_;        // [N,T,C]: a, 0 at the pads
    Tensor context_stats_;  // [N,2C]: the plain means and stds (context)
    Tensor mean_, std_;     // [N,C]: m and s
    bool has_forward_ = false;
};

} // namespace cyxwiz
