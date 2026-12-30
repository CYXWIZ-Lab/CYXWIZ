// The loss of two encoders that learn matching pairs (CLIP, SigLIP): every row
// of one side scored against every row of the other, the rows of the same item
// left out.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/losses/matching_pairs.h"

#include "../arrayfire_matmul.h"
#include "../pair_sides.h"
#include "../shape_text.h"
#include "../word2vec_sampling.h"  // Softplus
#include "loss_utils.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

// Numbers compared at once when rows are compared: the batch's rows, and the
// numbers of a row, are taken in parts, so a large batch of long texts does not
// need the device's memory at once.
constexpr dim_t kComparedAtOnce = dim_t{4} << 20;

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

// [N, N] b8: whether two rows are the same item (a row and itself too).
af::array SameItem(const Tensor& items, const SequenceLengths* lengths) {
    af::array numbers = items.GetSemanticArray();
    if (lengths) {
        // What is behind a row's own numbers does not count; the length does.
        numbers = af::select(lengths->Valid().GetSemanticArray() > 0.0, numbers, 0.0);
        numbers = af::join(1, numbers, af::flat(lengths->Lengths().GetSemanticArray()).as(numbers.type()));
    }
    const dim_t n = numbers.dims(0), width = numbers.dims(1);
    const dim_t columns = std::min(width, std::max<dim_t>(1, kComparedAtOnce / n));
    const dim_t rows = std::max<dim_t>(1, kComparedAtOnce / (n * columns));
    af::array same = af::constant(1, n, n, b8);
    for (dim_t row = 0; row < n; row += rows) {
        const dim_t height = std::min(rows, n - row);
        const af::seq own(static_cast<double>(row), static_cast<double>(row + height - 1));
        for (dim_t column = 0; column < width; column += columns) {
            const dim_t count = std::min(columns, width - column);
            const af::seq part(static_cast<double>(column), static_cast<double>(column + count - 1));
            const af::array left = af::moddims(numbers(own, part), height, 1, count);
            const af::array right = af::moddims(numbers(af::span, part), 1, n, count);
            const af::array equal = af::allTrue(
                af::tile(left, 1, static_cast<unsigned>(n)) == af::tile(right, static_cast<unsigned>(height)), 2);
            same(own, af::span) = same(own, af::span) && equal;
        }
    }
    return same;
}

struct Scores {
    af::array p, q;      // [N, K]
    af::array scores;    // [N, N], every row of P with every row of Q
    af::array partner;   // [N, N] b8: the diagonal
    af::array left_out;  // [N, N] b8: another row of the same item
};

Scores Score(const af::array& pairs, const Tensor& items, const SequenceLengths* lengths) {
    Scores out;
    out.p = PairSide(pairs, 0);
    out.q = PairSide(pairs, 1);
    out.scores = DeviceMatMulNT(out.p, out.q);
    out.partner = af::identity(pairs.dims(0), pairs.dims(0), b8);
    out.left_out = SameItem(items, lengths) && !out.partner;
    out.left_out.eval();
    return out;
}

// The scores a row (or a column) chooses among: exp of a left-out one is 0. The
// partner is never left out, so there is always one.
af::array Choices(const Scores& s) {
    return af::select(s.left_out, -std::numeric_limits<double>::infinity(), s.scores);
}

// [N], for the rows (axis 1) or the columns (axis 0).
af::array LogSumExp(const af::array& scores, int axis) {
    af::dim4 across(1, 1);
    across[axis] = scores.dims(axis);
    const af::array largest = af::max(scores, axis);
    return af::flat(largest + af::log(af::sum(af::exp(scores - af::tile(largest, across)), axis)));
}

// What the log sigmoid is of, negated: the partner's score with its sign turned,
// the others' as they are.
af::array Against(const Scores& s) { return af::select(s.partner, -s.scores, s.scores); }

}  // namespace

// What Forward worked out, and from what: the arrays held here keep their
// buffers from being given to others.
struct MatchingPairsLoss::ForwardPass {
    af::array predictions, items;
    std::shared_ptr<const SequenceLengths> lengths;
    Scores scores;
};

Tensor MatchingPairsLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    forward_.reset();
    CheckInputs(predictions, targets, lengths_.get());
    try {
        const af::array pairs = predictions.GetSemanticArray();
        forward_ = std::make_shared<ForwardPass>(
            ForwardPass{pairs, targets.GetSemanticArray(), lengths_, Score(pairs, targets, lengths_.get())});
        const Scores& s = forward_->scores;
        af::array per_row;
        if (form_ == MatchingPairsForm::Softmax) {
            const af::array choices = Choices(s);
            // Not af::diag: it refuses the one score of a batch of one row.
            const af::array own = af::sum(af::select(s.partner, s.scores, 0.0), 1);
            per_row = 0.5f * (LogSumExp(choices, 1) + LogSumExp(choices, 0)) - own;
        } else {
            per_row = af::sum(af::select(s.left_out, 0.0, Softplus(Against(s))), 1);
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
        af::array to_scores;
        if (form_ == MatchingPairsForm::Softmax) {
            const af::array choices = Choices(s);
            to_scores = 0.5f * (loss_detail::StableSoftmax(choices, 1) + loss_detail::StableSoftmax(choices, 0)) -
                        s.partner.as(f32);
        } else {
            const af::array slope = af::sigmoid(Against(s));
            to_scores = af::select(s.left_out, 0.0, af::select(s.partner, -slope, slope));
        }
        if (reduction_ == Reduction::Mean) to_scores = to_scores / static_cast<float>(s.scores.dims(0));
        to_scores.eval();
        return Tensor::FromSemanticArray(
            JoinPairSides(DeviceMatMul(to_scores, s.q), DeviceMatMulTN(to_scores, s.p)), predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("MatchingPairsLoss::Backward", e);
    }
}

}  // namespace cyxwiz
