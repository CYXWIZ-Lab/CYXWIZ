#include "cyxwiz/sequence_lengths.h"
#include "cyxwiz/sequence_replay.h"
#include "cyxwiz/window_geometry.h"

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
    if (max_length_ > window_geometry::index_limit)
        throw std::invalid_argument("SequenceLengths max_length exceeds int32");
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
    window_geometry::IndexProduct(batch_, max_length_, "SequenceLengths reverse index");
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
    return window_geometry::Steps(length, window.kernel, window.stride, window.padding, window.dilation);
}

std::shared_ptr<const SequenceLengths> SequenceLengthsAfterWindows(std::shared_ptr<const SequenceLengths> lengths,
                                                                   const std::vector<SequenceWindow>& windows) {
    if (!lengths || windows.empty()) return lengths;
    size_t max_length = lengths->MaxLength();
    bool wide = false;
    for (const auto& window : windows) {
        const auto next = SequenceLengthAfterWindow(max_length, window);
        const auto offset = window_geometry::Offset(window.kernel, window.stride, window.padding, window.dilation);
        wide |= static_cast<int64_t>(max_length) + offset > (std::numeric_limits<int32_t>::max)();
        max_length = next;
    }
    if (max_length == 0)
        throw std::invalid_argument("the batch's " + std::to_string(lengths->MaxLength()) +
                                    " steps give no step after the convolutions and pools");
    try {
        // Keep ordinary batches in int32. A padded length can exceed it
        // even when division by the stride puts the result back in range.
        const auto type = wide ? s64 : s32;
        af::array length = lengths->Lengths().GetSemanticArray().as(type);
        for (const auto& window : windows) {
            const auto offset = window_geometry::Offset(window.kernel, window.stride, window.padding, window.dilation);
            const auto spare = wide ? length + static_cast<long long>(offset) : length + static_cast<int>(offset);
            const af::array fits = spare / static_cast<int>(window.stride) + 1;
            // A row with no step keeps none (SequenceLengthAfterWindow).
            length = af::select(length > 0 && spare >= 0, fits, af::constant(0, fits.dims(), type));
        }
        length = length.as(s32);
        length.eval();
        return std::make_shared<const SequenceLengths>(Tensor::FromSemanticArray(length, {lengths->Batch()}),
                                                       max_length);
    } catch (const af::exception& e) {
        DeviceFailure("the lengths after the windows", e);
    }
}

namespace {
thread_local LengthObservation* observer = nullptr;
thread_local unsigned restore_depth = 0;
}
ParameterRestoreScope::ParameterRestoreScope() { ++restore_depth; }
ParameterRestoreScope::~ParameterRestoreScope() { --restore_depth; }
bool ParameterRestoreScope::Active() { return restore_depth != 0; }

LengthObservation::LengthObservation() : prior_(std::exchange(observer, this)) {}
LengthObservation::~LengthObservation() { observer = prior_; }
const Tensor* LengthObservation::For(const WindowedSequenceLengthReader* reader) {
    return observer && reader && observer->reader_ == reader && observer->lengths_
               ? &observer->lengths_->Lengths() : nullptr;
}

std::shared_ptr<const SequenceLengths> WindowedSequenceLengthReader::TakeSequenceLengths() {
    auto effective = SequenceLengthsAfterWindows(std::exchange(lengths_, nullptr), windows_);
    if (observer) {
        observer->reader_ = this;
        observer->lengths_ = effective;
    }
    return effective;
}

}  // namespace cyxwiz
