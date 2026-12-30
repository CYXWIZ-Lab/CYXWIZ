// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/losses/loss_base.h"
#include "cyxwiz/sequence_lengths.h"

#include <memory>
#include <string>
#include <utility>

namespace cyxwiz {

// How a matching pair is told from the others. The Paired Embeddings layer
// (cyxwiz/layers/paired_embeddings.h) and the loss after it take the same one.
enum class MatchingPairsForm {
    Softmax,  // CLIP: each row finds its partner among all the rows, both ways
    Sigmoid   // SigLIP: each pair on its own matches or not; the layer has a bias
};

/**
 * @brief Matching Pairs Loss (CLIP, Radford et al. 2021; SigLIP, Zhai et al.
 * 2023): row i of one side belongs to row i of the other, and the other rows of
 * the batch are its wrong answers.
 *
 * `predictions` is the Paired Embeddings layer's output, float32 [N, 2, K]: the
 * two sides P and Q, made so that S = P Q' holds the finished score of every
 * row of P with every row of Q. `targets` says which rows are the same thing:
 * Int32 or Int64, [N] (a number per row) or [N, T] (T numbers per row, such as a
 * text's tokens). Two rows are the same item when all their numbers are equal;
 * rows of more than one number are told apart by a 128-bit hash of them, so long
 * texts cost a large batch little. Another row of the same item is no wrong answer: its score
 * is left out, in both directions, and gets a gradient of 0. With each row's
 * length given (SequenceLengthReader, kept until the next SetSequenceLengths;
 * null clears them) the lengths must be equal too, and what a row holds after
 * its own numbers is not read.
 *
 * The loss of row i, j running over the rows that are not left out:
 *
 * - Softmax: the mean of log(sum_j exp S(i,j)) - S(i,i) and
 *   log(sum_j exp S(j,i)) - S(i,i)
 * - Sigmoid: -log sigmoid(S(i,i)) - sum over j not i of log sigmoid(-S(i,j))
 *
 * Reduction: Mean is the mean over the rows, Sum their sum, None each row's
 * loss, [N]. A model that guesses has a Softmax loss of ln N. A batch of one
 * row has no wrong answer: Softmax gives 0 with gradient 0, Sigmoid only pulls
 * the pair together.
 *
 * It holds the N x N scores, from Forward until the next Backward or Forward, so
 * its memory grows with the square of the batch. Backward uses those of the last
 * Forward when it is given the same predictions, targets and lengths.
 */
class CYXWIZ_API MatchingPairsLoss : public Loss, public SequenceLengthReader {
public:
    explicit MatchingPairsLoss(MatchingPairsForm form = MatchingPairsForm::Softmax,
                               Reduction reduction = Reduction::Mean)
        : Loss(reduction), form_(form) {}

    // Throw std::invalid_argument for predictions, targets or lengths of
    // another type or shape than above.
    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "MatchingPairs"; }

    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) override { lengths_ = std::move(lengths); }

    MatchingPairsForm Form() const { return form_; }

private:
    struct ForwardPass;

    MatchingPairsForm form_;
    std::shared_ptr<const SequenceLengths> lengths_;
    std::shared_ptr<ForwardPass> forward_;
};

}  // namespace cyxwiz
