#pragma once

#include <cstddef>

namespace cyxwiz::detail {

// Query the selected device without switching backends. Zero means the
// ArrayFire CPU backend. An unavailable accelerator limit uses a conservative
// budget. Call only at the start of an operation, outside the frame loop.
std::size_t SelectedKernelParameterBytes();

// These bounds describe the input buffers and scalars in each recurrence.
// They limit work per launch, never the sequence length or number of layers.
constexpr std::size_t AlignmentFramesPerEvaluation(std::size_t requested, std::size_t bytes) {
    if (bytes == 0) return requested;
    const std::size_t cap = bytes < 2048 ? 2 : 4;
    return requested < cap ? requested : cap;
}

constexpr std::size_t PitchFramesPerEvaluation(std::size_t bytes) {
    return bytes == 0 || bytes >= 4096 ? 2 : 1;
}

}  // namespace cyxwiz::detail
