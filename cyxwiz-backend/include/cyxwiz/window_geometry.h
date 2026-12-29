#pragma once

// Geometry shared by graph shape inference and the ArrayFire implementations.
// No device objects or allocations are needed to validate a saved graph.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz::window_geometry {

inline constexpr size_t index_limit = (std::numeric_limits<int32_t>::max)();

inline size_t IndexProduct(size_t a, size_t b, const char* what) {
    if (!a || !b || a > index_limit / b)
        throw std::invalid_argument(std::string(what) + " must fit a positive 32-bit index");
    return a * b;
}

// With int32 geometry, even the largest dilated span fits in int64.
// Subtract the span before applying the offset to a row's length.
inline int64_t Offset(size_t kernel, size_t stride, size_t padding, size_t dilation) {
    if (!kernel || !stride || !dilation || kernel > index_limit || stride > index_limit ||
        padding > index_limit || dilation > index_limit)
        throw std::invalid_argument("window needs positive kernel, stride and dilation and nonnegative padding in int32");
    return 2 * static_cast<int64_t>(padding) - static_cast<int64_t>(dilation) * static_cast<int64_t>(kernel - 1) - 1;
}

inline size_t Steps(size_t length, size_t kernel, size_t stride, size_t padding, size_t dilation) {
    const auto offset = Offset(kernel, stride, padding, dilation);
    if (length > index_limit) throw std::invalid_argument("window input length exceeds int32");
    const auto spare = static_cast<int64_t>(length) + offset;
    if (!length || spare < 0) return 0;
    const auto steps = spare / static_cast<int64_t>(stride) + 1;
    if (steps > static_cast<int64_t>(index_limit)) throw std::invalid_argument("window output length exceeds int32");
    return static_cast<size_t>(steps);
}

struct Volume {
    size_t depth, height, width, samples, columns, patches, rows;
};

inline Volume Conv3D(size_t depth, size_t height, size_t width, size_t channels, size_t filters,
                     int kernel, int stride, int padding) {
    if (kernel <= 0 || stride <= 0 || padding < 0 || !filters || filters > index_limit)
        throw std::invalid_argument("Conv3D needs positive int32 filters, kernel and stride and nonnegative padding");
    const auto input = [](size_t a, size_t b) { return IndexProduct(a, b, "Conv3D input"); };
    const size_t samples = input(input(depth, height), input(width, channels));
    const auto extent = [&](size_t x) {
        const auto out = Steps(x, kernel, stride, padding, 1);
        if (!out) throw std::invalid_argument("Conv3D kernel " + std::to_string(kernel) +
                                             " does not fit a volume axis of " + std::to_string(x));
        return out;
    };
    const size_t d = extent(depth), h = extent(height), w = extent(width);
    // Both the gather and its transpose use signed 32-bit CSR indices and offsets.
    const auto gather = [](size_t a, size_t b) { return IndexProduct(a, b, "Conv3D gather"); };
    const size_t columns = gather(gather(channels, kernel), gather(kernel, kernel));
    const size_t patches = gather(gather(d, h), w);
    return {d, h, w, samples, columns, patches, gather(columns, patches)};
}

}  // namespace cyxwiz::window_geometry
