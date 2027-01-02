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

namespace cyxwiz {

// ============================================================================
// Conv1D Layer - 1D Convolution using ArrayFire
// ============================================================================

// torch.nn.Conv1d on [L, C, N] (the batch last): L_out =
// floor((L + 2 padding - dilation (kernel_size - 1) - 1) / stride) + 1.
// groups splits the channels into that many groups, each convolved with its
// own out_channels / groups filters (groups = in_channels: depthwise); the
// weights are [out_channels, in_channels / groups, kernel_size], torch's
// layout. With lengths (SetSequenceLengths, for the next Forward and its
// Backward) row b reads its input steps 0 .. lengths[b] - 1 only: the others
// are read as 0 (selected out, never multiplied, so NaN or Inf there change
// nothing), its output steps from SequenceLengthAfterWindow(lengths[b]) on are
// 0, and no gradient flows from or to a padded step. So a row of a padded
// batch gives at its own output steps what it gives alone, with torch's zero
// padding at its own end. Without lengths every step is real.
//
// BatchFirst reads and gives [N, L, C] instead: the same kernel, its input and
// output turned on the device in Forward and in Backward, so the same bits.
class CYXWIZ_API Conv1DLayer : public Layer {
public:
    Conv1DLayer(int in_channels, int out_channels, int kernel_size,
                int stride = 1, int padding = 0, int dilation = 1,
                bool use_bias = true, int groups = 1,
                SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    // Lengths of the input's steps for the next Forward; null: every step is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { lengths_ = std::move(lengths); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "Conv1D"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_weights_ = grad_bias_ = Tensor(); }

    int GetInChannels() const { return in_channels_; }
    int GetOutChannels() const { return out_channels_; }
    int GetKernelSize() const { return kernel_size_; }
    int GetStride() const { return stride_; }
    int GetPadding() const { return padding_; }
    int GetDilation() const { return dilation_; }
    int GetGroups() const { return groups_; }
    SequenceWindow Window() const;
    SequenceTimeAxis Axis() const { return axis_; }

private:
    Tensor ForwardTimeFirst(const Tensor& input);
    Tensor BackwardTimeFirst(const Tensor& grad_output);

    int in_channels_;
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    int dilation_;
    bool use_bias_;
    int groups_;
    SequenceTimeAxis axis_;

    // The sparse window gather for one input length, built on first use.
    struct DeviceGather;
    std::shared_ptr<DeviceGather> gather_;

    std::shared_ptr<const SequenceLengths> lengths_;
    // What the last Forward kept for its Backward: the lengths it read and
    // the lengths of its output (null without lengths).
    std::shared_ptr<const SequenceLengths> forward_lengths_;
    std::shared_ptr<const SequenceLengths> output_lengths_;

    Tensor weights_;
    Tensor bias_;
    Tensor grad_weights_;
    Tensor grad_bias_;
    bool has_forward_ = false;
};

// ============================================================================
// Conv2D Layer - 2D Convolution using ArrayFire
// ============================================================================

class CYXWIZ_API Conv2DLayer : public Layer {
public:
    Conv2DLayer(int in_channels, int out_channels, int kernel_size,
                int stride = 1, int padding = 0, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "Conv2D"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_weights_ = grad_bias_ = Tensor(); }

    int GetInChannels() const { return in_channels_; }
    int GetOutChannels() const { return out_channels_; }
    int GetKernelSize() const { return kernel_size_; }
    int GetStride() const { return stride_; }
    int GetPadding() const { return padding_; }

private:
    int in_channels_;
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    bool use_bias_;

    Tensor weights_;
    Tensor bias_;
    Tensor grad_weights_;
    Tensor grad_bias_;
    bool has_forward_ = false;
    // Device-resident provider path (TOFIX140 A1b): tried before ArrayFire;
    // a failed provider is not retried for this layer.
    // A provider failure keeps this layer on ArrayFire. Scope: this layer
    // object, from the failure until the object is destroyed (a decline does
    // not set it). A run builds its own model, so a new run starts on the
    // provider again; a model object used again (Run Test on the trained
    // model, training continued on it) keeps the latch. A Strict run stops at
    // the failure instead (the dispatch throws before this is set).
    bool provider_disabled_ = false;
    bool provider_logged_ = false;
    bool TryProviderForward(const Tensor& input, const std::vector<size_t>& output_shape, Tensor& output);
    bool TryProviderBackward(const Tensor& grad_output, Tensor& grad_input);
};

// ============================================================================
// DepthwiseConv2D Layer - one set of kernels per input channel
// ============================================================================

// [H,W,C,N] -> [out_h,out_w,C*M,N], torch Conv2d(C, C*M, k, groups=C): output
// channel c*M + m convolves input channel c alone. Weights [k,k,1,C*M] (the
// Conv2D layout with one input channel per group), bias [C*M].
class CYXWIZ_API DepthwiseConv2DLayer : public Layer {
public:
    DepthwiseConv2DLayer(int channels, int depth_multiplier, int kernel_size,
                         int stride = 1, int padding = 0, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "DepthwiseConv2D"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_weights_ = grad_bias_ = Tensor(); }

    int GetChannels() const { return channels_; }
    int GetDepthMultiplier() const { return multiplier_; }

private:
    int channels_;
    int multiplier_;
    int kernel_size_;
    int stride_;
    int padding_;
    bool use_bias_;

    Tensor weights_;
    Tensor bias_;
    Tensor grad_weights_;
    Tensor grad_bias_;
    bool has_forward_ = false;
};

// ============================================================================
// ConvTranspose2D Layer - 2D Transposed Convolution
// ============================================================================

class CYXWIZ_API ConvTranspose2DLayer : public Layer {
public:
    ConvTranspose2DLayer(int in_channels, int out_channels, int kernel_size,
                         int stride = 1, int padding = 0, int output_padding = 0,
                         bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "ConvTranspose2D"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_weights_ = grad_bias_ = Tensor(); }

    int GetInChannels() const { return in_channels_; }
    int GetOutChannels() const { return out_channels_; }
    int GetKernelSize() const { return kernel_size_; }
    int GetStride() const { return stride_; }
    int GetPadding() const { return padding_; }
    int GetOutputPadding() const { return output_padding_; }

private:
    int in_channels_;
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    int output_padding_;
    bool use_bias_;

    // The sparse patch placement for one input size, built on first use.
    struct DeviceScatter;
    std::shared_ptr<DeviceScatter> scatter_;

    Tensor weights_;
    Tensor bias_;
    Tensor grad_weights_;
    Tensor grad_bias_;
    bool has_forward_ = false;
};

} // namespace cyxwiz
