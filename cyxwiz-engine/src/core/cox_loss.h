#pragma once

// Cox Loss (TOFIX269 269.1): the negative Cox partial log-likelihood of a
// time-to-event target (also called survival analysis), Breslow's handling of
// tied times, over one batch. The model gives one value per row, its log risk
// eta; the targets are [B, 2]: the time, then the event (1 = the event
// happened, 0 = censored: followed up to that time with no event yet).
//
//   loss = -(1 / E) * sum over rows i with an event of
//            ( eta_i - log sum over rows j with t_j >= t_i of exp(eta_j) )
//
// E is the batch's event count: the mean over the batch's events, as the
// PyTorch reference (and DeepSurv) take it. The risk set of an event is the
// rows of its own batch, so large batches (the whole training set for small
// tables) give the likelihood of the data.
//
// - A batch with no event gives loss 0, gradient 0 and a count of 0, so it
//   weighs nothing in its pass (GetLastMeanReductionDenominator).
// - Everything runs on the ArrayFire device: the rows sorted by time once, the
//   log risk-set sums as banded cumulative log-sum-exps (stable in Float32
//   for any spread of the log risks, large or far apart: no exponent
//   overflows or underflows to a zero risk), tied times through each tie
//   group's first and last row; only the short list of bands present is read
//   back (one value for a usual batch). The backward is written out:
//     dL/deta_k = -(1 / E) * ( e_k - exp(eta_k) * sum over events i with
//                              t_i <= t_k of 1 / R_i ),   R_i the risk-set sum.
// - The model's output must be [B] or [B, 1] and the targets [B, 2] Float32.
//
// Engine-side, like StackedTripletLoss: no SDK loss type.

#include <cyxwiz/loss.h>

#include <string>

namespace cyxwiz {

class CoxLoss final : public Loss {
public:
    CoxLoss() : Loss(Reduction::Mean) {}

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "Cox"; }

    // The last Forward's event count (float32 [1], on the device).
    const Tensor* GetLastMeanReductionDenominator() const override {
        return has_events_ ? &events_ : nullptr;
    }

private:
    Tensor events_;
    bool has_events_ = false;
};

}  // namespace cyxwiz
