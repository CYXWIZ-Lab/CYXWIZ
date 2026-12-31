#pragma once

#include <cstdint>

namespace cyxwiz {

// The seed of draw `index` of a model fitted with `seed`: a Random Forest's trees, a boosting round's rows
// and each boosting tree's columns (TOFIX274 274.2b1). Plain integer arithmetic, so one seed gives the same
// draws on every platform, and each index its own seed.
inline uint32_t MixSeed(int seed, int index) {
    uint32_t value = static_cast<uint32_t>(seed);
    value ^= 0x9e3779b9u + static_cast<uint32_t>(index) + (value << 6) + (value >> 2);
    return value;
}

} // namespace cyxwiz
