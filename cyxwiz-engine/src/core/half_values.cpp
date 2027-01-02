#include "half_values.h"

#include <arrow/util/float16.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace cyxwiz {

static_assert(std::endian::native == std::endian::little, "values travel as they are in memory");

namespace {

// The largest value is brought under 2^15: rounding cannot make it more than binary16 holds.
constexpr int kLargestAt = 15;

float FloatAt(std::string_view bytes, size_t index) {
    float value;
    std::memcpy(&value, bytes.data() + index * sizeof value, sizeof value);
    return value;
}

}  // namespace

HalfValues PackHalf(std::string_view floats) {
    const size_t count = floats.size() / sizeof(float);
    float largest = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        const float size = std::abs(FloatAt(floats, i));
        if (size > largest && std::isfinite(size)) largest = size;
    }
    HalfValues packed;
    if (largest > 0.0f) {
        std::frexp(largest, &packed.exponent);  // largest < 2^exponent
        packed.exponent -= kLargestAt;
    }
    // As a double: the scale of a very small value is more than a float holds.
    const double scale = std::ldexp(1.0, -packed.exponent);
    packed.bytes.resize(count * sizeof(uint16_t));
    for (size_t i = 0; i < count; ++i) {
        const auto half = arrow::util::Float16::FromFloat(static_cast<float>(FloatAt(floats, i) * scale));
        half.ToLittleEndian(reinterpret_cast<uint8_t*>(packed.bytes.data()) + i * sizeof(uint16_t));
    }
    return packed;
}

std::string UnpackHalf(std::string_view halves, int exponent) {
    const size_t count = halves.size() / sizeof(uint16_t);
    const double scale = std::ldexp(1.0, exponent);
    std::string floats(count * sizeof(float), '\0');
    for (size_t i = 0; i < count; ++i) {
        const auto half = arrow::util::Float16::FromLittleEndian(reinterpret_cast<const uint8_t*>(halves.data()) + i * sizeof(uint16_t));
        const float value = static_cast<float>(half.ToFloat() * scale);
        std::memcpy(floats.data() + i * sizeof value, &value, sizeof value);
    }
    return floats;
}

}  // namespace cyxwiz
