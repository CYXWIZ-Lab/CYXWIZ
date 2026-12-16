// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/losses/loss_base.h"
#include "cyxwiz/sequence_lengths.h"

#include <memory>

namespace cyxwiz {

// The base of MSE, L1, Smooth L1 and Huber Loss: a loss that reads the
// targets' lengths. Given a padded target's SequenceLengths (targets
// [batch, steps, ...], each row's first lengths[b] steps real), only the real
// steps count, as PyTorch's masked mean
// (l(p, t, reduction='none') * m).sum() / (m.sum() * F), with m 1 on a real
// step and F the product of the axes after the steps. The lengths are kept
// for every Forward and Backward until the next SetSequenceLengths; null
// clears them, and then the loss reads every element exactly as before.
// - Mean: the sum over real elements over their count, sum(m) * F. That
//   count stays on the device and is GetLastMeanReductionDenominator after
//   a Forward, so a training loop weighs the batch by its real elements.
// - Sum: the sum over real elements. None: each element, 0 on a pad.
// - Backward: 0 on every pad element, so a pad's prediction or target value
//   changes nothing.
// - A batch with no real element gives loss 0, gradient 0 and a count of 0
//   (no NaN, nothing read back from the device).
// - The predictions must have the targets' shape; steps that differ are
//   refused by name (a masked loss compares step by step), as are targets
//   without a step axis or with more than 4 axes, and lengths for another
//   batch or step count.
class CYXWIZ_API RegressionLoss : public Loss, public SequenceLengthReader {
public:
    explicit RegressionLoss(Reduction reduction) : Loss(reduction) {}

    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) override {
        lengths_ = std::move(lengths);
    }
    // The real elements of the last masked Mean Forward (float32 [1], on the
    // device); null after an unmasked Forward or another reduction.
    const Tensor* GetLastMeanReductionDenominator() const override {
        return has_last_denominator_ ? &last_denominator_ : nullptr;
    }

protected:
    std::shared_ptr<const SequenceLengths> lengths_;
    Tensor last_denominator_;
    bool has_last_denominator_ = false;
};

class CYXWIZ_API MSELoss : public RegressionLoss {
public:
    explicit MSELoss(Reduction reduction = Reduction::Mean) : RegressionLoss(reduction) {}

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "MSE"; }
};

class CYXWIZ_API L1Loss : public RegressionLoss {
public:
    explicit L1Loss(Reduction reduction = Reduction::Mean) : RegressionLoss(reduction) {}

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "L1"; }
};

class CYXWIZ_API SmoothL1Loss : public RegressionLoss {
public:
    explicit SmoothL1Loss(
        float delta = 1.0f,
        Reduction reduction = Reduction::Mean);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "SmoothL1"; }

    float GetDelta() const { return delta_; }

private:
    float delta_;
};

class CYXWIZ_API HuberLoss : public RegressionLoss {
public:
    explicit HuberLoss(
        float delta = 1.0f,
        Reduction reduction = Reduction::Mean);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "Huber"; }

    float GetDelta() const { return delta_; }

private:
    float delta_;
};

} // namespace cyxwiz
