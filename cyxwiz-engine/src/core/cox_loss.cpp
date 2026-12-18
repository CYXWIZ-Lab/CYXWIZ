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

// What the forward and the backward share, in time order (ascending).
struct SortedBatch {
    af::array order;     // u32 [B]: the batch row of each sorted position
    af::array eta;       // f32 [B]
    af::array event;     // f32 [B], 0 / 1
    af::array weight;    // exp(eta - max eta)
    af::array risk;      // the risk-set sum of each row (scaled by exp(-max eta))
    af::array last;      // u32 [B]: the last sorted position of each row's tie group
    af::array max_eta;   // f32 [1]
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
    s.max_eta = af::max(eta);  // a reduction: one value
    s.weight = af::exp(s.eta - af::tile(s.max_eta, static_cast<unsigned>(n)));
    // Rows with t_j >= t_i are i's position and every later one, plus the
    // earlier rows of its tie group: the suffix sum at the group's first row.
    const af::array suffix = af::flip(af::accum(af::flip(s.weight, 0), 0), 0);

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
    s.risk = af::lookup(suffix, first);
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
        const af::array log_risk = af::log(s.risk) + af::tile(s.max_eta, static_cast<unsigned>(rows));
        const af::array partial = af::sum(s.event * (s.eta - log_risk));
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
        // Sum over events i with t_i <= t_k of 1 / R_i: the prefix sum at the
        // last row of k's tie group.
        const af::array prefix = af::accum(s.event / s.risk, 0);
        const af::array reach = af::lookup(prefix, s.last);
        const af::array sorted_gradient =
            -(s.event - s.weight * reach) / af::tile(SafeEvents(s.events), static_cast<unsigned>(rows));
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
