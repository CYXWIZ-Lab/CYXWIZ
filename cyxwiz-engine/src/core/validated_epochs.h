#pragma once

// The epochs of a run's validation values. A run keeps the number of every epoch
// it validated (TrainingRunSeries::validated_epochs); a series of validation
// values has one entry for each of them, or for the latest ones only.

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cyxwiz {

// The epoch of value `i` of a series of `count`; 0: not known.
inline int ValidatedEpochOf(const std::vector<int>& validated, size_t count, size_t i) {
    return i < count && count <= validated.size() ? validated[validated.size() - count + i] : 0;
}

// For a checkpoint that did not keep them: every validation_freq-th epoch, and
// the last one when the run had ended there, which the count of values tells.
inline std::vector<int> GuessValidatedEpochs(size_t count, int validation_freq, int completed_epoch) {
    int every = std::max(1, validation_freq);
    if (count >= static_cast<size_t>(std::max(0, completed_epoch))) every = 1;  // it validated each one
    const int regular = completed_epoch / every;
    int epoch = count > static_cast<size_t>(regular) ? completed_epoch : regular * every;
    std::vector<int> epochs(count);
    for (size_t i = count; i-- > 0;) {
        epochs[i] = std::max(1, epoch);
        epoch = (epochs[i] - 1) / every * every;
    }
    return epochs;
}

}  // namespace cyxwiz
