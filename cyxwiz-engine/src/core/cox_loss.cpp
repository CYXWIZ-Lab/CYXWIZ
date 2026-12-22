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

// log(exp(a) + exp(b)), element-wise, without overflow or underflow.
af::array LogAddExp(const af::array& a, const af::array& b) {
    const af::array high = af::max(a, b);  // two arrays: element-wise
    return high + af::log1p(af::exp(af::min(a, b) - high));
}

// log of the sum of exp(v_j) over the included j in each position's range
// (j >= k when `suffix`, else j <= k), kEmptyLog where the range includes
// nothing: a Hillis-Steele scan in the log domain, ceil(log2 B) steps of
// x_k = logaddexp(x_k, x_{k + d}) (suffix; x_{k - d} for a prefix) with d
// doubling. Stable for any spread of v in Float32, on the device, with no
// read back to the host.
af::array CumulativeLogSumExp(const af::array& v, const af::array& include, bool suffix) {
    const dim_t n = v.dims(0);
    af::array x = af::select(include, v, static_cast<double>(kEmptyLog));
    for (dim_t d = 1; d < n; d *= 2) {
        const af::array empty = af::constant(kEmptyLog, d, f32);
        const af::array neighbour =
            suffix ? af::join(0, x(af::seq(static_cast<double>(d), static_cast<double>(n - 1))), empty)
                   : af::join(0, empty, x(af::seq(0.0, static_cast<double>(n - 1 - d))));
        x = LogAddExp(x, neighbour);
        x.eval();
    }
    return x;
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
    // Sort-by-key with a 0..n-1 payload, not af::sort with indices (it did
    // not return on oneAPI; the backend's SortWithIndex does the same).
    af::sort(sorted_time, s.order, time, af::range(af::dim4(n), 0, u32), 0, true);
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
    // Each position's group's first row: the latest start at or before it (a
    // running max); its last row: the earliest end at or after it (a running
    // min from the end). Scans on the device: af::where would read its count
    // back to the host.
    const af::array position = af::iota(af::dim4(n), af::dim4(1), s32);
    const af::array first =
        af::scan(af::select(starts, position, 0.0), 0, AF_BINARY_MAX).as(u32);
    s.last = af::flip(af::scan(af::flip(af::select(ends, position, static_cast<double>(n - 1)), 0), 0,
                               AF_BINARY_MIN),
                      0)
                 .as(u32);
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
        // Sort-by-key (as in Sort): the positions keyed by the order.
        af::sort(unused, inverse, s.order, af::range(af::dim4(static_cast<dim_t>(rows)), 0, u32), 0, true);
        af::array gradient = af::lookup(sorted_gradient, inverse);
        gradient.eval();
        return Tensor::FromRowMajorFlatArray(gradient, predictions.Shape());
    } catch (const af::exception& e) {
        ThrowDeviceError("CoxLoss::Backward", e);
    }
}

}  // namespace cyxwiz
