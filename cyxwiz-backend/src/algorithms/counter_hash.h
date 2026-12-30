#pragma once

// CounterHash (cyxwiz/audio_dsp.h) on the device, for the augmentation's draws
// and for telling rows of whole numbers apart.

#include <arrayfire.h>

#include <cstdint>

namespace cyxwiz {

inline constexpr uint64_t kCounterHashAdd = 0x9E3779B97F4A7C15ull;
inline constexpr uint64_t kCounterHashMulA = 0xBF58476D1CE4E5B9ull;
inline constexpr uint64_t kCounterHashMulB = 0x94D049BB133111EBull;

// CounterHash of every value of a u64 array, not evaluated. Every constant is an
// explicit u64 array, so no operand becomes a narrower type; u64 multiplication
// wraps on every backend.
inline af::array CounterHashArray(af::array z) {
    const af::dim4 dims = z.dims();
    const auto c = [&dims](uint64_t v) { return af::constant(static_cast<unsigned long long>(v), dims, u64); };
    z = z + c(kCounterHashAdd);
    z = (z ^ (z >> c(30))) * c(kCounterHashMulA);
    z = (z ^ (z >> c(27))) * c(kCounterHashMulB);
    return z ^ (z >> c(31));
}

}  // namespace cyxwiz
