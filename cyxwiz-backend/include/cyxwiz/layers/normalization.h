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

class CYXWIZ_API BatchNorm2DLayer : public Layer {
public:
    BatchNorm2DLayer(int num_features, float eps = 1e-5f, float momentum = 0.1f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "BatchNorm2D"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_gamma_ = grad_beta_ = Tensor(); }

private:
    int num_features_;
    float eps_;
    float momentum_;

    Tensor gamma_;
    Tensor beta_;
    Tensor running_mean_;
    Tensor running_var_;
    Tensor normalized_;
    Tensor std_inv_;
    Tensor grad_gamma_;
    Tensor grad_beta_;
    bool forward_training_ = true;  // the statistics the last Forward used (batch or running)
};

class CYXWIZ_API LayerNormLayer : public Layer {
public:
    LayerNormLayer(const std::vector<int>& normalized_shape,
                   float eps = 1e-5f, bool elementwise_affine = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "LayerNorm"; }
    struct AffineViews {
        const Tensor& gamma;
        const Tensor& beta;
        float epsilon;
    };
    AffineViews Affine() const & { return {gamma_, beta_, eps_}; }
    AffineViews Affine() const && = delete;
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients();

private:
    std::vector<int> normalized_shape_;
    float eps_;
    bool elementwise_affine_;

    Tensor gamma_;
    Tensor beta_;
    Tensor grad_gamma_;
    Tensor grad_beta_;
    Tensor normalized_;
    Tensor std_inv_;
    Tensor ForwardArrayFire(const Tensor& input, size_t norm_size);
    Tensor BackwardArrayFire(const Tensor& gradient, size_t norm_size);
};

// RMSNorm (Zhang and Sennrich, arXiv:1910.07467): y = x / sqrt(mean(x^2) + eps) * gamma
// over the last normalized_size features. No mean centring and no shift; the
// learned scale is optional (elementwise_affine). Matches torch.nn.RMSNorm.
class CYXWIZ_API RMSNormLayer : public Layer {
public:
    explicit RMSNormLayer(int normalized_size, float eps = 1e-5f, bool elementwise_affine = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "RMSNorm"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients();

private:
    size_t normalized_size_;
    float eps_;
    bool elementwise_affine_;

    Tensor gamma_;
    Tensor grad_gamma_;
    Tensor normalized_;   // x * inv_rms, cached for backward
    Tensor inv_rms_;      // [rows]
    Tensor ForwardArrayFire(const Tensor& input, size_t rows);
    Tensor BackwardArrayFire(const Tensor& gradient, size_t rows);
};

class CYXWIZ_API InstanceNorm2DLayer : public Layer {
public:
    InstanceNorm2DLayer(int num_features, float eps = 1e-5f, bool affine = false);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "InstanceNorm2D"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_gamma_ = grad_beta_ = Tensor(); }

private:
    int num_features_;
    float eps_;
    bool affine_;

    Tensor gamma_;
    Tensor beta_;
    Tensor grad_gamma_;
    Tensor grad_beta_;
    Tensor normalized_;
    Tensor std_inv_;
};

class CYXWIZ_API GroupNormLayer : public Layer {
public:
    GroupNormLayer(int num_groups, int num_channels,
                   float eps = 1e-5f, bool affine = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "GroupNorm"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_gamma_ = grad_beta_ = Tensor(); }

private:
    int num_groups_;
    int num_channels_;
    float eps_;
    bool affine_;

    Tensor gamma_;
    Tensor beta_;
    Tensor grad_gamma_;
    Tensor grad_beta_;
    Tensor normalized_;
    Tensor std_inv_;
};

// torch.nn.BatchNorm1d on a time-first [L, C, N] batch (the Conv1D section's
// layout; torch's [N, C, L]): one mean and variance per channel over every
// row's steps. With lengths (SetSequenceLengths, for the next Forward and its
// Backward) only each row's own steps 0 .. lengths[b] - 1 count: the padding
// is left out of the sums and of the count R (the real steps of all rows), it
// is selected out (never multiplied, so NaN or Inf there change nothing), its
// output is 0 and no gradient flows to it. That is torch's BatchNorm1d on the
// [R, C] real steps of the batch put together; without lengths every step is
// real (R = L N) and it is torch's BatchNorm1d on [N, C, L].
//
// Training normalises with the batch's biased variance and updates the
// running statistics with momentum, the variance unbiased by R / (R - 1) as
// torch does; evaluation uses the running statistics. A row with no real step
// adds nothing. A batch with one real step in all (R = 1), where torch raises,
// follows the other Batch Norm layers here: variance 0, so the output is beta,
// the running variance takes 0 with the factor 1, and the input gradient is 0.
// A batch with none (R = 0) gives 0 and leaves the running statistics as they
// are. The statistics are kept in float64 where the device has it.
//
// BatchFirst reads and gives [N, L, C] instead: the same kernel, its input and
// output turned on the device in Forward and in Backward, so the same bits.
class CYXWIZ_API SequenceBatchNormLayer : public Layer {
public:
    SequenceBatchNormLayer(int num_features, float eps = 1e-5f, float momentum = 0.1f,
                           SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    // Lengths of the input's steps for the next Forward; null: every step is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { lengths_ = std::move(lengths); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "SequenceBatchNorm"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { grad_gamma_ = grad_beta_ = Tensor(); }
    SequenceTimeAxis Axis() const { return axis_; }

private:
    Tensor ForwardTimeFirst(const Tensor& input);
    Tensor BackwardTimeFirst(const Tensor& grad_output);

    int num_features_;
    float eps_;
    float momentum_;
    SequenceTimeAxis axis_;

    Tensor gamma_;
    Tensor beta_;
    Tensor running_mean_;
    Tensor running_var_;
    Tensor normalized_;  // the last Forward's (x - mean) / std, 0 at the padding
    Tensor std_inv_;
    Tensor grad_gamma_;
    Tensor grad_beta_;
    std::shared_ptr<const SequenceLengths> lengths_;
    std::shared_ptr<const SequenceLengths> forward_lengths_;  // the lengths the last Forward read
    bool forward_training_ = true;  // the statistics the last Forward used (batch or running)
    bool has_forward_ = false;
};

} // namespace cyxwiz
