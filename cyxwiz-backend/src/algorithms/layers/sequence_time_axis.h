#pragma once
// The turn between a batch-first [N, L, C] sequence and the [L, C, N] the 1-D
// layers' kernels run on (Conv1D, the 1-D pools, SequenceBatchNorm).
#include "cyxwiz/tensor.h"

#include <stdexcept>
#include <string>

namespace cyxwiz {

inline Tensor BatchFirstToTimeFirst(const Tensor& sequence, const char* who) {
    const auto& shape = sequence.Shape();
    if (sequence.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[0] == 0 || shape[1] == 0 ||
        shape[2] == 0) {
        throw std::invalid_argument(std::string(who) + " (batch first) expects a Float32 [N, L, C] tensor with no "
                                                       "empty axis");
    }
    return sequence.Permute({1, 2, 0});
}

inline Tensor TimeFirstToBatchFirst(const Tensor& sequence) { return sequence.Permute({2, 0, 1}); }

}  // namespace cyxwiz
