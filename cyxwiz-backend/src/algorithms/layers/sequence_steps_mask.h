#pragma once
// Which steps of a time-first [L, C, N] batch are real, for the 1-D layers
// that read a padded batch's lengths (Conv1D, MaxPool1D, AvgPool1D).
#include "cyxwiz/sequence_lengths.h"

#include <arrayfire.h>

#include <stdexcept>
#include <string>

namespace cyxwiz {

// b8 [steps, channels, batch]: true where step t of row n is below its length.
// Throws std::invalid_argument when the lengths are for another batch.
inline af::array TimeFirstRealSteps(const SequenceLengths& lengths, dim_t steps, dim_t channels, dim_t batch,
                                    const char* who) {
    if (lengths.Batch() != static_cast<size_t>(batch) || lengths.MaxLength() != static_cast<size_t>(steps)) {
        throw std::invalid_argument(std::string(who) + ": the lengths are for " + std::to_string(lengths.Batch()) +
                                    " rows of " + std::to_string(lengths.MaxLength()) + " steps, the input has " +
                                    std::to_string(batch) + " rows of " + std::to_string(steps) + " steps");
    }
    const af::array step = af::range(af::dim4(steps, 1, batch), 0, s32);
    const af::array own = af::moddims(lengths.Lengths().GetSemanticArray().as(s32), 1, 1, batch);
    return af::tile(step < af::tile(own, static_cast<unsigned>(steps)), 1, static_cast<unsigned>(channels));
}

}  // namespace cyxwiz
