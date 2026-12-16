// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/losses/loss_base.h"

#include <memory>
#include <utility>
#include <vector>

namespace cyxwiz {

class CYXWIZ_API CrossEntropyLoss : public Loss {
public:
    explicit CrossEntropyLoss(Reduction reduction = Reduction::Mean,
                              int ignore_index = -100);

    explicit CrossEntropyLoss(Reduction reduction,
                              int ignore_index,
                              std::vector<float> class_weights);

    CrossEntropyLoss(Reduction reduction,
                     int ignore_index,
                     std::vector<float> class_weights,
                     float label_smoothing);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "CrossEntropy"; }
    const Tensor* GetLastMeanReductionDenominator() const override {
        return has_cached_mean_denominator_
            ? &cached_mean_denominator_
            : nullptr;
    }
    const std::vector<float>& GetClassWeights() const { return class_weights_; }
    float GetLabelSmoothing() const { return label_smoothing_; }

private:
    int ignore_index_;
    std::vector<float> class_weights_;
    float label_smoothing_;
    Tensor cached_softmax_;
    Tensor cached_class_weights_;
    Tensor cached_mean_denominator_;
    bool has_cached_mean_denominator_ = false;
    // Forward's class-index log-sum-exp, reused by the next Backward on the
    // same logits and targets instead of a second pass over the logits.
    struct ClassIndexForwardCache;
    std::shared_ptr<ClassIndexForwardCache> class_index_cache_;
};

class CYXWIZ_API NLLLoss : public Loss {
public:
    explicit NLLLoss(Reduction reduction = Reduction::Mean,
                     int ignore_index = -100);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "NLL"; }

private:
    int ignore_index_;
};

class CYXWIZ_API FocalLoss : public Loss {
public:
    explicit FocalLoss(float alpha = 0.25f, float gamma = 2.0f,
                       Reduction reduction = Reduction::Mean);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "Focal"; }

    float GetAlpha() const { return alpha_; }
    float GetGamma() const { return gamma_; }
    void SetAlpha(float alpha);
    void SetGamma(float gamma);

private:
    float alpha_;
    float gamma_;
};


// Per-sequence log-probabilities of class-index targets, for training steps
// that weigh whole sequences (the preference step, DPO). `logits` is
// [batch, seq, classes] float32, `targets` [batch, seq] int64 with
// `ignore_index` on positions that do not count (the prompt). No reduction
// over the batch: `sums[b]` is the sum over the sequence's counted positions
// of log softmax(logits[b, t])[targets[b, t]], and `counts[b]` how many
// positions counted.
struct CYXWIZ_API SequenceTargetLogProb {
    Tensor sums;    // [batch] float32
    Tensor counts;  // [batch] float32
};

CYXWIZ_API SequenceTargetLogProb SequenceTargetLogProbSums(const Tensor& logits,
                                                           const Tensor& targets,
                                                           int ignore_index = -100);

// The gradient of sum_b sequence_scale[b] * sums[b] with respect to the
// logits: on counted positions sequence_scale[b] * (one_hot(target) - softmax),
// zero elsewhere. `sequence_scale` is [batch] float32. The caller picks the
// scale (for DPO: -beta * (1 - sigmoid(beta * margin)) for the chosen half,
// +beta * (1 - sigmoid(beta * margin)) for the rejected half, so that the
// returned tensor is the loss gradient to hand to Backward).
CYXWIZ_API Tensor ScaledTokenLogProbGradient(const Tensor& logits,
                                             const Tensor& targets,
                                             const Tensor& sequence_scale,
                                             int ignore_index = -100);

} // namespace cyxwiz
