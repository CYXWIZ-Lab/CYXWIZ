#include "cyxwiz/sequence_lengths.h"

#include <arrayfire.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

[[noreturn]] void DeviceFailure(const char* what, const af::exception& e) {
    throw std::runtime_error(std::string("Sequence lengths: ") + what + " failed on the ArrayFire device: " +
                             e.what());
}

}  // namespace

SequenceLengths::SequenceLengths(Tensor lengths, size_t max_length)
    : lengths_(std::move(lengths)), max_length_(max_length) {
    if (lengths_.GetDataType() != DataType::Int32 || lengths_.Shape().size() != 1 || lengths_.Shape()[0] == 0 ||
        max_length_ == 0) {
        throw std::invalid_argument("SequenceLengths expects int32 [batch] lengths and a max_length above 0");
    }
    batch_ = lengths_.Shape()[0];
}

const Tensor& SequenceLengths::Valid() const {
    if (valid_made_) return valid_;
    try {
        const af::dim4 dims(static_cast<dim_t>(batch_), static_cast<dim_t>(max_length_));
        const af::array steps = af::range(dims, 1, s32);
        const af::array length = af::tile(lengths_.GetSemanticArray(), 1, static_cast<unsigned>(max_length_));
        af::array valid = (steps < length).as(f32);
        valid.eval();
        valid_ = Tensor::FromSemanticArray(valid, {batch_, max_length_});
    } catch (const af::exception& e) {
        DeviceFailure("the valid steps", e);
    }
    valid_made_ = true;
    return valid_;
}

const Tensor& SequenceLengths::LastIndex() const {
    if (last_index_made_) return last_index_;
    try {
        af::array last = (lengths_.GetSemanticArray() - 1).as(s32);
        last.eval();
        last_index_ = Tensor::FromSemanticArray(last, {batch_});
    } catch (const af::exception& e) {
        DeviceFailure("the last steps", e);
    }
    last_index_made_ = true;
    return last_index_;
}

const Tensor& SequenceLengths::ReverseIndex() const {
    if (reverse_index_made_) return reverse_index_;
    try {
        const af::dim4 dims(static_cast<dim_t>(batch_), static_cast<dim_t>(max_length_));
        const af::array rows = af::range(dims, 0, s32);
        const af::array steps = af::range(dims, 1, s32);
        const af::array length = af::tile(lengths_.GetSemanticArray(), 1, static_cast<unsigned>(max_length_));
        const af::array reversed = af::select(steps < length, length - 1 - steps, steps);
        af::array index = af::flat(rows + static_cast<int>(batch_) * reversed).as(s32);
        index.eval();
        reverse_index_ = Tensor::FromSemanticArray(index, {batch_ * max_length_});
    } catch (const af::exception& e) {
        DeviceFailure("the reversal index", e);
    }
    reverse_index_made_ = true;
    return reverse_index_;
}

// A row with no step has none after any window: torch's formula alone would
// give an empty row steps back when 2p >= span (a pool with padding k / 2 and
// an even k, a Conv1D padded above "same"), steps it never had (a max pool's
// -inf, a Conv1D's bias). For a row of length >= 1 the formula is torch's own:
// a max / avg pool window below the new length always has a real tap (its
// padding is at most k / 2 < k), and a Conv1D window of padding only gives
// what torch gives the row alone (the bias).
size_t SequenceLengthAfterWindow(size_t length, const SequenceWindow& window) {
    if (window.kernel == 0 || window.stride == 0 || window.dilation == 0)
        throw std::invalid_argument("a sequence window needs a kernel, stride and dilation above 0");
    if (length == 0) return 0;
    const size_t span = window.dilation * (window.kernel - 1) + 1;
    const size_t padded = length + 2 * window.padding;
    return padded < span ? 0 : (padded - span) / window.stride + 1;
}

std::shared_ptr<const SequenceLengths> SequenceLengthsAfterWindows(std::shared_ptr<const SequenceLengths> lengths,
                                                                   const std::vector<SequenceWindow>& windows) {
    if (!lengths || windows.empty()) return lengths;
    size_t max_length = lengths->MaxLength();
    for (const SequenceWindow& window : windows) max_length = SequenceLengthAfterWindow(max_length, window);
    if (max_length == 0)
        throw std::invalid_argument("the batch's " + std::to_string(lengths->MaxLength()) +
                                    " steps give no step after the convolutions and pools");
    try {
        af::array length = lengths->Lengths().GetSemanticArray().as(s32);
        for (const SequenceWindow& window : windows) {
            const int span = static_cast<int>(window.dilation * (window.kernel - 1) + 1);
            // Non-negative before the division, so it truncates as floor does.
            const af::array spare = length + static_cast<int>(2 * window.padding) - span;
            const af::array fits = (spare / static_cast<int>(window.stride) + 1).as(s32);
            // A row with no step keeps none (SequenceLengthAfterWindow).
            length = af::select(length > 0 && spare >= 0, fits, af::constant(0, fits.dims(), s32));
        }
        length.eval();
        return std::make_shared<const SequenceLengths>(Tensor::FromSemanticArray(length, {lengths->Batch()}),
                                                       max_length);
    } catch (const af::exception& e) {
        DeviceFailure("the lengths after the windows", e);
    }
}

std::shared_ptr<const SequenceLengths> WindowedSequenceLengthReader::TakeSequenceLengths() {
    return SequenceLengthsAfterWindows(std::exchange(lengths_, nullptr), windows_);
}

}  // namespace cyxwiz
