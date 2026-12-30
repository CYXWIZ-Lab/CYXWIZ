#pragma once

// Which epochs a run validated: every validation_freq-th one and the last. A
// history of validation values has one entry for each of them, without its number.

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cyxwiz {

// The epochs of `count` such values, counted back from the last one.
// `resumed_after`: the epoch the run was resumed after, or the last one a
// checkpoint holds; 0: none. A run that ended there validated it too, which
// the count tells. `last_validated`: the last one that validated; 0: not known,
// or none since it was resumed.
inline std::vector<int> ValidatedEpochs(size_t count, int validation_freq, int resumed_after, int last_validated) {
    const int every = std::max(1, validation_freq);
    // The last one before `epoch`, with `left` values up to there.
    const auto before = [every, resumed_after](int epoch, size_t left) {
        const int regular = (epoch - 1) / every;
        const bool ended_between =
            resumed_after > regular * every && resumed_after < epoch && left > static_cast<size_t>(regular);
        return ended_between ? resumed_after : regular * every;
    };
    int epoch = last_validated;
    if (epoch <= 0) epoch = resumed_after > 0 ? before(resumed_after + 1, count) : static_cast<int>(count) * every;
    std::vector<int> epochs(count);
    for (size_t i = count; i-- > 0;) {
        epochs[i] = std::max(1, epoch);
        epoch = before(epochs[i], i);
    }
    return epochs;
}

}  // namespace cyxwiz
