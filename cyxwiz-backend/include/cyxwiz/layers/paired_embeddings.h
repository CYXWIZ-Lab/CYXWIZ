// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/losses/matching_pairs.h"
#include "cyxwiz/sequential.h"

#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

/**
 * @brief Paired Embeddings: the end of a model of two encoders that learn which
 * of their rows belong together (CLIP, SigLIP), before a MatchingPairsLoss of
 * the same form.
 *
 * Two inputs, in pin order, A and B: float32 [N, D] each, row i of A belonging
 * to row i of B. Rows are divided by their lengths, as in CosineDenseLayer
 * (v / max(|v|, CosineDenseLayer::kNormFloor)), giving u and v. Returns
 * [N, 2, K], for each row its two sides P and Q, made so that P Q' is the
 * finished score of every row of A with every row of B:
 *
 *   Softmax: K = D,     P = scale u,         Q = v,       score = scale cos
 *   Sigmoid: K = D + 1, P = [scale u, bias], Q = [v, 1],  score = scale cos + bias
 *
 * Parameters, each [1]: log_scale, the logarithm of the scale, and for the
 * Sigmoid form bias. SetParameters holds the scale at kMostScale: every
 * optimizer step and every load ends there. Weight decay leaves both alone
 * (GetNoDecayNames): it would pull the scale towards 1.
 *
 * BackwardInputs returns the gradients of A and of B.
 */
class CYXWIZ_API PairedEmbeddings : public Module {
public:
    // The largest scale; a larger one makes the training unstable (CLIP).
    static constexpr float kMostScale = 100.0f;

    // The scale and the bias training starts from. The papers start at a scale
    // of 1 / 0.07 for Softmax, and at a scale of 10 and a bias of -10 for
    // Sigmoid. A Softmax layer has no bias and does not read start_bias. Throws
    // std::invalid_argument for a scale that is not above 0 and at most
    // kMostScale, and for a bias that is not a finite number.
    PairedEmbeddings(MatchingPairsForm form, float start_scale, float start_bias = -10.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    size_t InputCount() const override { return 2; }
    Tensor ForwardInputs(const std::vector<Tensor>& inputs) override;
    std::vector<Tensor> BackwardInputs(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    // Throws std::invalid_argument for a parameter that is not float32 [1].
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    bool HasParameters() const override { return true; }
    std::vector<std::string> GetNoDecayNames() const override;
    std::string GetName() const override;
    // Backward holds the unit rows of A and B and the two halves of its gradient.
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

    MatchingPairsForm Form() const { return form_; }

private:
    bool HasBias() const { return form_ == MatchingPairsForm::Sigmoid; }
    // [N, 2, K] for inputs of [N, D].
    std::vector<size_t> OutputShape(const std::vector<size_t>& input) const;

    MatchingPairsForm form_;
    Tensor log_scale_;       // [1]
    Tensor bias_;            // [1], Sigmoid only
    Tensor log_scale_grad_;  // [1]
    Tensor bias_grad_;       // [1], Sigmoid only
    // The last forward's inputs, for its backward.
    Tensor a_;
    Tensor b_;
};

}  // namespace cyxwiz
