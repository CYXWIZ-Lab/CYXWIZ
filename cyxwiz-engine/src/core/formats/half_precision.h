#pragma once

// Float32 values kept in 16 bits without loss. Published models come in
// BFloat16 (the top half of a Float32) or Float16 (IEEE half precision). Once
// read into Float32 their values still fit it, so a package stores them in 16
// bits again; a value that does not fit exactly is never rounded.

#include "../model_format.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace cyxwiz::formats::half_precision {

inline std::optional<uint16_t> BFloat16Of(uint32_t bits) {
    if (bits & 0xffffu) return std::nullopt;
    return static_cast<uint16_t>(bits >> 16);
}

inline std::optional<uint16_t> Float16Of(uint32_t bits) {
    const auto sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127;
    const uint32_t fraction = bits & 0x7fffffu;
    if ((bits & 0x7fffffffu) == 0) return sign;
    if (exponent >= -14) {  // a normal value, or infinity and not-a-number (128)
        if ((fraction & 0x1fffu) || (exponent > 15 && exponent != 128)) return std::nullopt;
        const uint32_t half = exponent == 128 ? 31u : static_cast<uint32_t>(exponent + 15);
        return static_cast<uint16_t>(sign | (half << 10) | (fraction >> 13));
    }
    if (exponent < -24) return std::nullopt;
    const uint32_t whole = fraction | 0x800000u;  // a subnormal half: a multiple of 2^-24
    const int shift = -exponent - 1;
    if (whole & ((1u << shift) - 1u)) return std::nullopt;
    return static_cast<uint16_t>(sign | (whole >> shift));
}

inline uint32_t Float32Of(uint16_t half, TensorDType from) {
    if (from == TensorDType::BFloat16) return static_cast<uint32_t>(half) << 16;
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    const uint32_t exponent = (half >> 10) & 31u;
    uint32_t fraction = half & 0x3ffu;
    if (exponent == 31) return sign | 0x7f800000u | (fraction << 13);
    if (exponent > 0) return sign | ((exponent + 112) << 23) | (fraction << 13);
    if (fraction == 0) return sign;
    int power = -14;
    while (!(fraction & 0x400u)) { fraction <<= 1; --power; }
    return sign | (static_cast<uint32_t>(power + 127) << 23) | ((fraction & 0x3ffu) << 13);
}

// The bytes of Float32 values in `to` (BFloat16 or Float16); nothing when one of them does not fit it exactly
inline std::optional<std::vector<uint8_t>> Narrow(const std::vector<uint8_t>& float32, TensorDType to) {
    if (float32.size() % 4 != 0) return std::nullopt;
    std::vector<uint8_t> halves(float32.size() / 2);
    for (size_t at = 0; at < halves.size(); at += 2) {
        uint32_t bits;
        std::memcpy(&bits, float32.data() + 2 * at, 4);
        const auto half = to == TensorDType::BFloat16 ? BFloat16Of(bits) : Float16Of(bits);
        if (!half) return std::nullopt;
        std::memcpy(halves.data() + at, &*half, 2);
    }
    return halves;
}

inline bool Fits(const std::vector<uint8_t>& float32, TensorDType to) {
    if (float32.size() % 4 != 0) return false;
    for (size_t at = 0; at < float32.size(); at += 4) {
        uint32_t bits;
        std::memcpy(&bits, float32.data() + at, 4);
        if (!(to == TensorDType::BFloat16 ? BFloat16Of(bits) : Float16Of(bits))) return false;
    }
    return true;
}

inline std::vector<uint8_t> Widen(const std::vector<uint8_t>& halves, TensorDType from) {
    std::vector<uint8_t> float32(halves.size() * 2);
    for (size_t at = 0; at + 1 < halves.size(); at += 2) {
        uint16_t half;
        std::memcpy(&half, halves.data() + at, 2);
        const uint32_t bits = Float32Of(half, from);
        std::memcpy(float32.data() + 2 * at, &bits, 4);
    }
    return float32;
}

}  // namespace cyxwiz::formats::half_precision
