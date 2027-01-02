#pragma once

// float32 values as 16-bit ones (IEEE binary16, little-endian) with one
// exponent for all of them: what crosses a pipeline's cuts under
// STAGE_ENCODING_FLOAT16 (training_group.proto).
//
// The exponent is a power of two that brings the largest value to 2^14..2^15,
// so scaling rounds nothing and nothing overflows (only a value within 1/4096 of
// the largest float32 becomes infinite). Each value keeps 11 bits down to about
// 1e-9 of the largest: gradients are often too small for binary16 alone. What is
// not a finite number stays what it is.

#include <string>
#include <string_view>

namespace cyxwiz {

// A value is its 16-bit number times 2^exponent.
struct HalfValues {
    std::string bytes;
    int exponent = 0;
};

// What PackHalf gives for float32 values, from the smallest to the largest.
inline constexpr int kLeastHalfExponent = -163;
inline constexpr int kMostHalfExponent = 113;

// `floats`: whole little-endian float32 values. Rounds to the nearest, a tie to the even one.
HalfValues PackHalf(std::string_view floats);

std::string UnpackHalf(std::string_view halves, int exponent);

}  // namespace cyxwiz
