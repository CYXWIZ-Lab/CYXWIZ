#pragma once
#include "debug_host_read.h"
#include "layer_capture.h"
#include <climits>
#include <optional>
#include <stdexcept>

namespace cyxwiz::tensor_watch {
inline int Pin(const CapturedLayer& layer, const CapturedTensor& output) {
    for (const auto& port : layer.ports)
        if (port.output && port.tensor_name == output.name)
            return port.pin_id;
    return -1;
}

inline std::string Key(const CapturedLayer& layer, const CapturedTensor& output) {
    return std::to_string(layer.node_id) + "/" + std::to_string(layer.module_index) + "/" +
           std::to_string(layer.invocation) + "/" + std::to_string(Pin(layer, output)) + "/" + output.name;
}

inline const Tensor* Comparison(const LayerCapture& before, const CapturedLayer& layer,
                                const CapturedTensor& output) {
    const Tensor* found = nullptr;
    for (const auto& call : before.Layers()) {
        if (!layer.SameCall(call))
            continue;
        for (const auto& value : call.tensors) {
            if (value.role != CapturedTensorRole::Output || value.name != output.name ||
                Pin(call, value) != Pin(layer, output))
                continue;
            if (found || value.tensor.Shape() != output.tensor.Shape() ||
                value.tensor.GetDataType() != output.tensor.GetDataType())
                return nullptr;
            found = &value.tensor;
        }
    }
    return found;
}

// Explicit scan only. Reduce on device, transferring one index even when a
// large layer has thousands of matches. Ties go to the first row-major item.
inline std::optional<int> Match(const Tensor& tensor, int condition, float threshold) {
    const auto count = tensor.NumElements();
    if (!count)
        return {};
    if (count > INT_MAX)
        throw std::length_error("Tensor exceeds the watch coordinate range");
    if (!condition)
        return 0;
    const auto flat = tensor.GetRowMajorFlatArray();
    af::array hit;
    if (condition == 1) {
        const auto peak = af::max(flat, 0);
        hit = (flat > threshold) && (flat == af::tile(peak, static_cast<unsigned>(count)));
    } else
        hit = af::isNaN(flat) || af::isInf(flat);
    const auto indices = af::range(flat.dims(), 0, u32);
    const auto first = af::min(af::select(hit, indices, af::constant(double(count), flat.dims(), u32)), 0);
    unsigned index = 0;
    MaterializeArrayFireToHost(first, &index, ArrayFireHostSyncCategory::DebugSampleDump, "TensorWatch",
                               "row_major", "bounded_debug_readback", "first matching coordinate");
    return index < count ? std::optional<int>(int(index)) : std::nullopt;
}
} // namespace cyxwiz::tensor_watch
