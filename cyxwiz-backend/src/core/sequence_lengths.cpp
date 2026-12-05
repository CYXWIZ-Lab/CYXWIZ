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

}  // namespace cyxwiz
