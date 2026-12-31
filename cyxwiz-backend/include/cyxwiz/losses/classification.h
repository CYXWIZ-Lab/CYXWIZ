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
    int GetIgnoreIndex() const noexcept { return ignore_index_; }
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
    const Tensor* GetLastMeanReductionDenominator() const override {
        // NLL keeps only the valid target count from the last mean forward.
        return reduction_ == Reduction::Mean && !cached_loss_.Shape().empty() ? &cached_loss_ : nullptr;
    }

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

// Additive angular margin softmax (ArcFace, Deng et al. 2019; AAM-softmax in
// speaker recognition): cross entropy where the true class has to win by an
// angle. `predictions` are scale * cos(theta), CosineDenseLayer's output with
// the same scale: [N, classes] or [N, steps, classes]; `targets` are class ids
// ([N] or [N, steps], Int32 or Int64). In each row the true class's cosine
// becomes
//     cos(theta + margin)               where cos(theta) > cos(pi - margin),
//     cos(theta) - margin sin(margin)   elsewhere: past that angle theta +
//                                       margin would pass pi and its cosine
//                                       rise again, so a straight line goes on
//                                       down instead,
// the others stay, and the loss is the cross entropy of scale times these: the
// mean over the rows that are not ignored (Reduction::Mean).
//
// cos(theta + margin) needs sin(theta) = sqrt(max(1 - cos^2, 1e-7)). The floor
// lies just under the smallest value 1 - cos^2 has in float32 short of 0, so it
// acts only at |cos| = 1, where the root's slope would be infinite: there the
// true class's score moves with slope cos(margin). Elsewhere the slope is at
// most cos(margin) + sin(margin) / sqrt(1e-7), and CosineDenseLayer's own
// gradient falls as fast as it rises.
//
// Margin 0 is plain cross entropy: the predictions go to CrossEntropyLoss's
// class-id arithmetic untouched, the same bits for Mean and Sum (for None
// within rounding: CrossEntropyLoss takes its one-hot path there). SetMargin
// between steps lets the margin grow during training.
class CYXWIZ_API AngularMarginLoss : public Loss {
public:
    // Throws std::invalid_argument for a scale that is not a finite value above
    // 0 and a margin (radians) outside [0, pi/2).
    explicit AngularMarginLoss(float scale = 30.0f, float margin = 0.2f, Reduction reduction = Reduction::Mean,
                               int ignore_index = -100);

    // Throws std::runtime_error for a target outside the classes and for a
    // prediction beyond the scale (a layer with another scale before it).
    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "AngularMargin"; }
    const Tensor* GetLastMeanReductionDenominator() const override {
        return has_mean_denominator_ ? &mean_denominator_ : nullptr;
    }

    float GetScale() const { return scale_; }
    float GetMargin() const { return margin_; }
    void SetMargin(float margin);

private:
    float scale_;
    float margin_ = 0.0f;
    int ignore_index_;
    Tensor mean_denominator_;
    bool has_mean_denominator_ = false;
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
