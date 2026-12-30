// The loss of two encoders that learn matching pairs (CLIP, SigLIP): every row
// of one side scored against every row of the other, the rows of the same item
// left out.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/losses/matching_pairs.h"

#include "../arrayfire_matmul.h"
#include "../counter_hash.h"
#include "../pair_sides.h"
#include "../shape_text.h"
#include "../word2vec_sampling.h"  // Softplus
#include "loss_utils.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

void CheckInputs(const Tensor& predictions, const Tensor& items, const SequenceLengths* lengths) {
    const std::vector<size_t>& pairs = predictions.Shape();
    if (predictions.GetDataType() != DataType::Float32 || pairs.size() != 3 || pairs[1] != 2 ||
        predictions.NumElements() == 0) {
        throw std::invalid_argument("Matching Pairs Loss reads the output of a Paired Embeddings layer, float32 "
                                    "[batch, 2, numbers], got " +
                                    ShapeText(pairs));
    }
    const std::vector<size_t>& shape = items.Shape();
    const DataType type = items.GetDataType();
    if ((type != DataType::Int32 && type != DataType::Int64) || (shape.size() != 1 && shape.size() != 2) ||
        shape[0] != pairs[0] || items.NumElements() == 0) {
        throw std::invalid_argument("Matching Pairs Loss: what says which rows are the same item must be whole numbers "
                                    "(Int32 or Int64), [batch] or [batch, numbers], for " +
                                    std::to_string(pairs[0]) + " rows, got " + ShapeText(shape) +
                                    (type == DataType::Int32 || type == DataType::Int64 ? "" : " of another type"));
    }
    if (lengths && (shape.size() != 2 || lengths->Batch() != shape[0] || lengths->MaxLength() != shape[1])) {
        throw std::invalid_argument("Matching Pairs Loss: the lengths are for " + std::to_string(lengths->Batch()) +
                                    " rows of " + std::to_string(lengths->MaxLength()) +
                                    " numbers, and the rows to compare are " + ShapeText(shape));
    }
}

// [N, C]: two rows are the same item when all C agree. A row of one number is
// that number. A longer one is two 64-bit sums of a hash of each number and its
// place, so that a batch of long texts is read once and not once for every pair
// of rows. Rows that differ in one number always differ here (the hash is one to
// one); two others agree by chance once in 2^128, which in a batch of 4096 rows
// is less than once in 10^31 batches.
af::array RowKeys(const Tensor& items, const SequenceLengths* lengths) {
    const af::array numbers = items.GetSemanticArray();
    if (numbers.dims(1) == 1 && !lengths) return numbers;
    const af::array place = CounterHashArray(af::range(af::dim4(1, numbers.dims(1)), 1, u64));
    af::array hashed = CounterHashArray(numbers.as(u64) ^ af::tile(place, static_cast<unsigned>(numbers.dims(0))));
    // What is behind a row's own numbers adds nothing, so its length counts too.
    if (lengths) hashed = af::select(lengths->Valid().GetSemanticArray() > 0.0, hashed, 0.0);
    af::array again = CounterHashArray(hashed);
    if (lengths) again = af::select(lengths->Valid().GetSemanticArray() > 0.0, again, 0.0);
    return af::join(1, af::sum(hashed, 1), af::sum(again, 1));
}

// [N, N] b8, not evaluated: whether two of the N values are equal.
af::array SameValues(const af::array& values) {
    const auto n = static_cast<unsigned>(values.elements());
    return af::tile(af::moddims(values, n), 1, n) == af::tile(af::moddims(values, 1, n), n);
}

// [N, N] b8, not evaluated: a row and its own partner, the diagonal.
af::array Partner(dim_t rows) { return SameValues(af::range(af::dim4(rows), 0, s32)); }

struct Scores {
    af::array p, q;    // [N, K]
    af::array scores;  // [N, N], every row of P with every row of Q; -inf: another row of the same item, left out
};

Scores Score(const af::array& pairs, const Tensor& items, const SequenceLengths* lengths) {
    Scores out;
    out.p = PairSide(pairs, 0);
    out.q = PairSide(pairs, 1);
    af::array keys = RowKeys(items, lengths);
    keys.eval();
    af::array left_out = !Partner(keys.dims(0));
    for (int c = 0; c < static_cast<int>(keys.dims(1)); ++c) left_out = left_out && SameValues(keys.col(c));
    // Written into the one table: a select would hold a second beside it.
    out.scores = DeviceMatMulNT(out.p, out.q);
    out.scores.eval();
    af::replace(out.scores, !left_out, -std::numeric_limits<double>::infinity());
    return out;
}

// What turns scores into shares of 1 along the rows (axis 1) or the columns
// (axis 0): exp(score - largest) / total. The partner is never left out, so
// there is always a score.
struct ShareRule {
    af::dim4 across{1, 1};
    af::array largest, total;

    ShareRule(const af::array& scores, int axis) {
        across[axis] = scores.dims(axis);
        largest = af::max(scores, axis);
        total = af::sum(af::exp(scores - af::tile(largest, across)), axis);
    }
    af::array LogSumExp() const { return af::flat(largest + af::log(total)); }  // [N]
    af::array Shares(const af::array& scores) const {                            // [N, N], not evaluated
        return af::exp(scores - af::tile(largest, across)) / af::tile(total, across);
    }
};

// [N, N], not evaluated: -1 at a row's own partner, 1 elsewhere. The Sigmoid form
// is the log sigmoid of each score times -Turn: the partner's with its sign
// turned, the others' as they are (a left-out one costs nothing: softplus(-inf)
// is 0). A factor and not a select, which makes whole tables of its parts on the
// CPU.
af::array Turn(dim_t rows) { return 1.0f - 2.0f * Partner(rows).as(f32); }

}  // namespace

// What Forward worked out, and from what: the arrays held here keep their
// buffers from being given to others.
struct MatchingPairsLoss::ForwardPass {
    af::array predictions, items;
    std::shared_ptr<const SequenceLengths> lengths;
    Scores scores;
    std::vector<ShareRule> both_ways;  // the Softmax form: along the rows, along the columns
};

Tensor MatchingPairsLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    forward_.reset();
    CheckInputs(predictions, targets, lengths_.get());
    try {
        const af::array pairs = predictions.GetSemanticArray();
        forward_ = std::make_shared<ForwardPass>(
            ForwardPass{pairs, targets.GetSemanticArray(), lengths_, Score(pairs, targets, lengths_.get()), {}});
        const af::array& scores = forward_->scores.scores;
        af::array per_row;
        if (form_ == MatchingPairsForm::Softmax) {
            forward_->both_ways = {ShareRule(scores, 1), ShareRule(scores, 0)};
            // Not af::diag: it refuses the one score of a batch of one row.
            const double rows = static_cast<double>(scores.dims(0));
            const af::array own = scores(af::seq(0.0, rows * rows - 1.0, rows + 1.0));
            per_row = 0.5f * (forward_->both_ways[0].LogSumExp() + forward_->both_ways[1].LogSumExp()) - own;
        } else {
            per_row = af::sum(Softplus(scores * Turn(scores.dims(0))), 1);
        }
        af::array loss = loss_detail::ApplyReduction(per_row, reduction_);
        loss.eval();
        return Tensor::FromSemanticArray(
            loss, {reduction_ == Reduction::None ? predictions.Shape()[0] : size_t{1}});
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("MatchingPairsLoss::Forward", e);
    }
}

Tensor MatchingPairsLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    CheckInputs(predictions, targets, lengths_.get());
    try {
        const af::array pairs = predictions.GetSemanticArray();
        const auto forward = std::move(forward_);
        const bool reuse = forward && forward->lengths == lengths_ &&
                           loss_detail::SameDeviceBuffer(forward->predictions, pairs) &&
                           loss_detail::SameDeviceBuffer(forward->items, targets.GetSemanticArray());
        const Scores s = reuse ? forward->scores : Score(pairs, targets, lengths_.get());
        const dim_t rows = s.scores.dims(0);
        af::array to_scores;
        if (form_ == MatchingPairsForm::Softmax) {
            const std::vector<ShareRule> both_ways =
                reuse ? forward->both_ways : std::vector<ShareRule>{ShareRule(s.scores, 1), ShareRule(s.scores, 0)};
            to_scores = 0.5f * (both_ways[0].Shares(s.scores) + both_ways[1].Shares(s.scores)) -
                        Partner(rows).as(f32);
        } else {
            const af::array turn = Turn(rows);
            to_scores = af::sigmoid(s.scores * turn) * turn;
        }
        if (reduction_ == Reduction::Mean) to_scores = to_scores / static_cast<float>(rows);
        to_scores.eval();
        return Tensor::FromSemanticArray(
            JoinPairSides(DeviceMatMul(to_scores, s.q), DeviceMatMulTN(to_scores, s.p)), predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("MatchingPairsLoss::Backward", e);
    }
}

}  // namespace cyxwiz
