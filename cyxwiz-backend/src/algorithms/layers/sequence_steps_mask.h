#pragma once
// Which steps of a padded batch are real, for the layers that read its
// lengths: time-first [L, C, N] (Conv1D, MaxPool1D, AvgPool1D) and batch-first
// [N, T, C] (the attentive pool, squeeze-excitation over time).
#include "cyxwiz/sequence_lengths.h"

#include <arrayfire.h>

#include <stdexcept>
#include <string>

namespace cyxwiz {

// Throws std::invalid_argument when the lengths are for another batch.
inline void RequireLengthsFor(const SequenceLengths& lengths, dim_t steps, dim_t batch, const char* who) {
    if (lengths.Batch() != static_cast<size_t>(batch) || lengths.MaxLength() != static_cast<size_t>(steps)) {
        throw std::invalid_argument(std::string(who) + ": the lengths are for " + std::to_string(lengths.Batch()) +
                                    " rows of " + std::to_string(lengths.MaxLength()) + " steps, the input has " +
                                    std::to_string(batch) + " rows of " + std::to_string(steps) + " steps");
    }
}

// b8 [steps, channels, batch]: true where step t of row n is below its length.
inline af::array TimeFirstRealSteps(const SequenceLengths& lengths, dim_t steps, dim_t channels, dim_t batch,
                                    const char* who) {
    RequireLengthsFor(lengths, steps, batch, who);
    const af::array step = af::range(af::dim4(steps, 1, batch), 0, s32);
    const af::array own = af::moddims(lengths.Lengths().GetSemanticArray().as(s32), 1, 1, batch);
    return af::tile(step < af::tile(own, static_cast<unsigned>(steps)), 1, static_cast<unsigned>(channels));
}

// b8 [batch, steps, channels]: the same for a batch-first sequence.
inline af::array BatchFirstRealSteps(const SequenceLengths& lengths, dim_t batch, dim_t steps, dim_t channels,
                                     const char* who) {
    RequireLengthsFor(lengths, steps, batch, who);
    const af::array step = af::range(af::dim4(batch, steps), 1, s32);
    const af::array own = af::moddims(lengths.Lengths().GetSemanticArray().as(s32), batch, 1);
    return af::tile(step < af::tile(own, 1, static_cast<unsigned>(steps)), 1, 1, static_cast<unsigned>(channels));
}

}  // namespace cyxwiz
