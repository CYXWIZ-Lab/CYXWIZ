#include "cox_loss.h"

#include <arrayfire.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

namespace {

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text;
    for (size_t dim : shape) text += (text.empty() ? "" : ", ") + std::to_string(dim);
    return "[" + text + "]";
}

// The batch's rows: B from the predictions ([B] or [B, 1]) and targets [B, 2].
size_t CheckedRows(const Tensor& predictions, const Tensor& targets) {
    const auto& shape = predictions.Shape();
    const bool one_value = (shape.size() == 1 && shape[0] > 0) || (shape.size() == 2 && shape[0] > 0 && shape[1] == 1);
    if (!one_value) {
        throw std::runtime_error("Cox Loss needs one value per row from the model ([B] or [B, 1], the log risk); got " +
                                 ShapeText(shape));
    }
    const size_t rows = shape[0];
    const auto& target_shape = targets.Shape();
    if (target_shape.size() != 2 || target_shape[0] != rows || target_shape[1] != 2) {
        throw std::runtime_error("Cox Loss needs a time-to-event target [B, 2] (time, event) for " +
                                 std::to_string(rows) + " rows; got " + ShapeText(target_shape) +
                                 ". Set the Data Input's Event column");
    }
    if (predictions.GetDataType() != DataType::Float32 || targets.GetDataType() != DataType::Float32) {
        throw std::runtime_error("Cox Loss reads Float32 predictions and targets");
    }
    return rows;
}

// The log of an empty sum (no row in the range): exp of it is 0.
constexpr float kEmptyLog = -1.0e30f;
// Width of a band of log values. A band's terms are summed with its top as
// the shift, so a term is at least exp(-2 x 40) (well inside Float32), and a
// term more than 40 below a range's largest is below 4e-18 of it (dropped).
constexpr float kBandWidth = 40.0f;

af::array Cumulative(const af::array& x, af_binary_op op, bool suffix) {
    return suffix ? af::flip(af::scan(af::flip(x, 0), 0, op, true), 0) : af::scan(x, 0, op, true);
}

// log of the sum of exp(v_j) over the included j in each position's range
// (j >= k when `suffix`, else j <= k), kEmptyLog where the range includes
// nothing; stable for any spread of v in Float32. The values fall in bands of
// kBandWidth below the largest included value; a position whose range's
// largest value is in band L sums the range's terms of bands L and L + 1,
// shifted by band L's top (every other term of its range is lower and
// negligible). Usually there is one band, and this is the plain sum of
// exp(v - max v); the bands present are read back once (a short list).
af::array CumulativeLogSumExp(const af::array& v, const af::array& include, bool suffix) {
    const dim_t n = v.dims(0);
    const af::array masked = af::select(include, v, static_cast<double>(kEmptyLog));
    const af::array range_max = Cumulative(masked, AF_BINARY_MAX, suffix);
    const af::array has = range_max > static_cast<double>(kEmptyLog / 2.0f);
    const af::array top = af::tile(af::max(masked), static_cast<unsigned>(n));  // a reduction: one value
    const af::array value_band = af::floor((top - masked) / kBandWidth);
    const af::array position_band = af::select(has, af::floor((top - range_max) / kBandWidth), -1.0);
    const af::array present = af::setUnique(position_band);
    std::vector<float> bands(static_cast<size_t>(present.elements()));
    present.host(bands.data());
    af::array out = af::constant(kEmptyLog, n, f32);
    for (const float band : bands) {
        if (band < 0.0f) continue;  // positions whose range includes nothing
        const af::array shift = top - band * kBandWidth;
        const af::array in_band = include && (value_band == band || value_band == band + 1.0f);
        const af::array terms = af::select(in_band, af::exp(masked - shift), 0.0);
        const af::array sums = Cumulative(terms, AF_BINARY_ADD, suffix);
        out = af::select(position_band == band, af::log(sums) + shift, out);
    }
    return out;
}

// What the forward and the backward share, in time order (ascending).
struct SortedBatch {
    af::array order;     // u32 [B]: the batch row of each sorted position
    af::array eta;       // f32 [B]
    af::array event;     // f32 [B], 0 / 1
    af::array log_risk;  // log of each row's risk-set sum (rows with t_j >= its time)
    af::array last;      // u32 [B]: the last sorted position of each row's tie group
    af::array events;    // f32 [1]
};

SortedBatch Sort(const Tensor& predictions, const Tensor& targets, size_t rows) {
    SortedBatch s;
    const dim_t n = static_cast<dim_t>(rows);
    const af::array eta = af::flat(predictions.GetRowMajorFlatArray()).as(f32);
    // Row-major [B, 2]: element (0, b) of the [2, B] view is row b's time.
    const af::array pairs = af::moddims(af::flat(targets.GetRowMajorFlatArray()).as(f32), 2, n);
    const af::array time = af::flat(pairs.row(0));
    const af::array event = af::flat(pairs.row(1));

    af::array sorted_time;
    af::sort(sorted_time, s.order, time, 0, true);
    s.eta = af::lookup(eta, s.order);
    s.event = af::lookup(event, s.order);
    // Rows with t_j >= t_i are i's position and every later one, plus the
    // earlier rows of its tie group: the suffix sum at the group's first row.
    const af::array suffix = CumulativeLogSumExp(s.eta, af::constant(1, n, b8), true);

    // Tie groups: a group starts where the time changes, ends before the next
    // change.
    af::array starts = af::constant(1, n, b8);
    af::array ends = af::constant(1, n, b8);
    if (n > 1) {
        const af::array differs = sorted_time(af::seq(1, static_cast<double>(n - 1))) !=
                                  sorted_time(af::seq(0, static_cast<double>(n - 2)));
        starts = af::join(0, af::constant(1, 1, b8), differs);
        ends = af::join(0, differs, af::constant(1, 1, b8));
    }
    const af::array group = (af::accum(starts.as(s32), 0) - 1).as(u32);
    const af::array first = af::lookup(af::where(starts), group);
    s.last = af::lookup(af::where(ends), group);
    s.log_risk = af::lookup(suffix, first);
    s.events = af::sum(s.event);
    return s;
}

// E where the batch has events, else 1 (the sums are then 0).
af::array SafeEvents(const af::array& events) {
    return af::select(events > 0.0f, events, af::constant(1.0f, 1, f32));
}

[[noreturn]] void ThrowDeviceError(const char* operation, const af::exception& e) {
    throw std::runtime_error(std::string(operation) + " failed on the compute device: " + e.what());
}

}  // namespace

Tensor CoxLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    has_events_ = false;
    const size_t rows = CheckedRows(predictions, targets);
    try {
        const SortedBatch s = Sort(predictions, targets, rows);
        const af::array partial = af::sum(s.event * (s.eta - s.log_risk));
        af::array loss = -partial / SafeEvents(s.events);
        loss.eval();
        events_ = Tensor::FromRowMajorFlatArray(s.events, {1});
        has_events_ = true;
        return Tensor::FromRowMajorFlatArray(loss, {1});
    } catch (const af::exception& e) {
        ThrowDeviceError("CoxLoss::Forward", e);
    }
}

Tensor CoxLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    const size_t rows = CheckedRows(predictions, targets);
    try {
        const SortedBatch s = Sort(predictions, targets, rows);
        // exp(eta_k) times the sum over events i with t_i <= t_k of 1 / R_i:
        // the log of that sum is the prefix log-sum of -log R_i over events,
        // at the last row of k's tie group; eta_k + it is at most log E (k is
        // in each such i's risk set), so its exp neither overflows nor is lost.
        const af::array log_reach =
            af::lookup(CumulativeLogSumExp(-s.log_risk, s.event > 0.5f, false), s.last);
        const af::array sorted_gradient = -(s.event - af::exp(s.eta + log_reach)) /
                                          af::tile(SafeEvents(s.events), static_cast<unsigned>(rows));
        // Back to the batch's row order: the inverse of the sort's order.
        af::array unused;
        af::array inverse;
        af::sort(unused, inverse, s.order, 0, true);
        af::array gradient = af::lookup(sorted_gradient, inverse);
        gradient.eval();
        return Tensor::FromRowMajorFlatArray(gradient, predictions.Shape());
    } catch (const af::exception& e) {
        ThrowDeviceError("CoxLoss::Backward", e);
    }
}

}  // namespace cyxwiz
