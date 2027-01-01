#pragma once

// The one shape rule for the spatial (CNN) layers (TOFIX140 A1): what a
// layer makes of a [H,W,C] sample (Conv1D: of an [L,C] sample). The graph compiler (the As compiled
// card, the parameter count), the spatial sequential head (ModelBuilder) and
// the training ingress all read this header, so they never disagree.
// Formulas are PyTorch's (torch.nn.Conv2d / MaxPool2d / AvgPool2d /
// ConvTranspose2d): the fixtures in tests/computation_truth prove them.
// Header-only, no Tensor, no backend dependency.

#include "graph_model.h"
#include "upsampling_configuration_policy.h"
#include <cyxwiz/window_geometry.h>

#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::spatial {

using Params = std::map<std::string, std::string>;

// The resolved geometry of a convolution or pooling layer.
// A Squeeze-Excitation node's settings as they resolve for C channels.
struct SqueezeExcitationSettings {
    size_t squeeze = 1;                     // the gate's hidden width
    bool exact_width = false;               // typed (squeeze_channels), not C / reduction
    int reduction = 16;                     // read in reduction mode only
    std::string inner_activation = "relu";  // relu | hardswish | swish
    std::string gate = "sigmoid";           // sigmoid | hardsigmoid
    bool use_bias = true;
};

// Throws std::invalid_argument with the reason when a setting is refused.
// (Defined after ParseIntParam.)
inline SqueezeExcitationSettings ResolveSqueezeExcitation(size_t channels, const Params& params);

struct Geometry {
    int channels_out = 0;    // Conv2D filters / ConvTranspose2D out_channels / Depthwise C x M; 0 = keeps C
    int depth_multiplier = 1;  // DepthwiseConv2D only
    int kernel = 1;
    int stride = 1;
    int padding = 0;
    int output_padding = 0;  // ConvTranspose2D only
    bool use_bias = true;    // the convolutions; off when a BatchNorm follows (torch bias=False)
    int groups = 1;          // GroupNorm; Conv1D's channel groups (torch Conv1d groups)
    int dilation = 1;        // Conv1D only: the spacing of the kernel's taps
};

inline int ParseIntParam(const Params& params, const char* key, int fallback) {
    const auto it = params.find(key);
    if (it == params.end() || it->second.empty()) return fallback;
    try {
        size_t consumed = 0;
        const int value = std::stoi(it->second, &consumed);
        if (consumed != it->second.size()) throw std::invalid_argument(key);
        return value;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(key) + " must be a whole number, not '" + it->second + "'");
    }
}

inline SqueezeExcitationSettings ResolveSqueezeExcitation(size_t channels, const Params& params) {
    const auto text = [&params](const char* key, const char* fallback) {
        const auto it = params.find(key);
        return it == params.end() || it->second.empty() ? std::string(fallback) : it->second;
    };
    SqueezeExcitationSettings settings;
    const std::string mode = text("width_mode", "reduction");
    if (mode != "reduction" && mode != "exact") throw std::invalid_argument("width_mode must be reduction or exact");
    settings.exact_width = mode == "exact";
    if (settings.exact_width) {
        const int width = ParseIntParam(params, "squeeze_channels", 8);
        if (width < 1) throw std::invalid_argument("squeeze_channels must be 1 or more");
        settings.squeeze = static_cast<size_t>(width);
    } else {
        settings.reduction = ParseIntParam(params, "reduction", 16);
        if (settings.reduction < 1) throw std::invalid_argument("reduction must be 1 or more");
        settings.squeeze = std::max<size_t>(1, channels / static_cast<size_t>(settings.reduction));
    }
    settings.inner_activation = text("inner_activation", "relu");
    if (settings.inner_activation != "relu" && settings.inner_activation != "hardswish" &&
        settings.inner_activation != "swish")
        throw std::invalid_argument("inner_activation must be relu, hardswish or swish");
    settings.gate = text("gate", "sigmoid");
    if (settings.gate != "sigmoid" && settings.gate != "hardsigmoid")
        throw std::invalid_argument("gate must be sigmoid or hardsigmoid");
    const std::string bias = text("use_bias", "true");
    if (bias != "true" && bias != "false") throw std::invalid_argument("use_bias must be true or false");
    settings.use_bias = bias == "true";
    return settings;
}

// "same" keeps the sample size at stride 1 (dilation (k-1)/2 each side, odd
// kernels); "valid" is no padding; a number is the padding itself.
inline int ResolvePadding(const Params& params, int kernel, int dilation = 1) {
    const auto it = params.find("padding");
    if (it == params.end() || it->second.empty() || it->second == "valid") return 0;
    if (it->second == "same") {
        if (kernel % 2 == 0)
            throw std::invalid_argument("padding 'same' needs an odd kernel size (kernel " + std::to_string(kernel) + ")");
        if (kernel <= 0) throw std::invalid_argument("kernel size must be positive");
        const auto padding = static_cast<int64_t>(dilation) * (kernel / 2);
        if (padding > (std::numeric_limits<int>::max)()) throw std::invalid_argument("same padding exceeds int32");
        return static_cast<int>(padding);
    }
    return ParseIntParam(params, "padding", 0);
}

// A convolution's "use_bias": on unless the node says false.
inline bool ResolveUseBias(const Params& params) {
    const auto it = params.find("use_bias");
    if (it == params.end() || it->second.empty() || it->second == "true") return true;
    if (it->second == "false") return false;
    throw std::invalid_argument("use_bias must be true or false");
}

// Layers that change or need the [H,W,C] layout.
inline bool IsSpatialLayer(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::Conv2D:
        case gui::NodeType::DepthwiseConv2D:
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D:
        case gui::NodeType::ConvTranspose2D:
        case gui::NodeType::GroupNorm:
        case gui::NodeType::InstanceNorm:
        case gui::NodeType::SqueezeExcitation:
        case gui::NodeType::Upsample:
        case gui::NodeType::PixelShuffle:
        case gui::NodeType::AdaptiveAvgPool:
            return true;
        default:
            return false;
    }
}

// A Squeeze-Excitation on a sequence's steps, [steps, channels] per sample
// (TOFIX251 251.21e): each channel's mean is over the row's own steps
// (SequenceSqueezeExcitationModule), not over a feature map's height and width.
inline bool SqueezesSequenceSteps(gui::NodeType type, const std::vector<size_t>& sample) {
    return type == gui::NodeType::SqueezeExcitation && sample.size() == 2;
}

// IsSpatialLayer of a layer whose input sample is known: a Squeeze-Excitation
// on steps is none.
inline bool IsSpatialLayer(gui::NodeType type, const std::vector<size_t>& sample) {
    return IsSpatialLayer(type) && !SqueezesSequenceSteps(type, sample);
}

// Adaptive Avg Pool's square output size (torch AdaptiveAvgPool2d(output_size)).
inline int AdaptiveOutputSize(const Params& params) {
    const int size = ParseIntParam(params, "output_size", 1);
    if (size <= 0) throw std::invalid_argument("output_size must be positive");
    return size;
}

// Global Avg / Max Pool: end a spatial ([H,W,C]) or sequence ([L,C]) section
// with one value per channel.
inline bool IsGlobalPoolLayer(gui::NodeType type) {
    return type == gui::NodeType::GlobalAvgPool || type == gui::NodeType::GlobalMaxPool;
}

// Element-wise layers that pass a [H,W,C,N] tensor through unchanged.
inline bool IsShapePreservingLayer(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::ReLU:
        case gui::NodeType::LeakyReLU:
        case gui::NodeType::ELU:
        case gui::NodeType::SELU:
        case gui::NodeType::GELU:
        case gui::NodeType::Swish:
        case gui::NodeType::Mish:
        case gui::NodeType::Hardswish:
        case gui::NodeType::Hardsigmoid:
        case gui::NodeType::ReLU6:
        case gui::NodeType::Sigmoid:
        case gui::NodeType::Tanh:
        case gui::NodeType::Dropout:
            return true;
        default:
            return false;
    }
}

// Reads the layer's geometry from its persisted parameters. Throws
// std::invalid_argument with the reason when a value cannot be used.
inline Geometry ResolveGeometry(gui::NodeType type, const Params& params, size_t channels_in) {
    Geometry g;
    switch (type) {
        case gui::NodeType::Conv2D:
        case gui::NodeType::Conv3D:
            g.channels_out = ParseIntParam(params, "filters", 32);
            g.kernel = ParseIntParam(params, "kernel_size", 3);
            g.stride = ParseIntParam(params, "stride", 1);
            g.padding = ResolvePadding(params, g.kernel);
            g.use_bias = ResolveUseBias(params);
            break;
        // torch Conv1d(C, filters, k, stride, padding, dilation, groups); a
        // graph saved without dilation or groups has 1 of each.
        case gui::NodeType::Conv1D:
            g.channels_out = ParseIntParam(params, "filters", 32);
            g.kernel = ParseIntParam(params, "kernel_size", 3);
            g.stride = ParseIntParam(params, "stride", 1);
            g.dilation = ParseIntParam(params, "dilation", 1);
            if (g.dilation <= 0) throw std::invalid_argument("dilation must be positive");
            g.padding = ResolvePadding(params, g.kernel, g.dilation);
            g.use_bias = ResolveUseBias(params);
            g.groups = ParseIntParam(params, "groups", 1);
            if (g.groups <= 0) throw std::invalid_argument("groups must be positive");
            if (g.channels_out > 0 && g.channels_out % g.groups != 0)
                throw std::invalid_argument("groups " + std::to_string(g.groups) + " must divide the " +
                                            std::to_string(g.channels_out) + " filters");
            if (channels_in > 0 && channels_in % static_cast<size_t>(g.groups) != 0)
                throw std::invalid_argument("groups " + std::to_string(g.groups) + " must divide the " +
                                            std::to_string(channels_in) + " input channels");
            break;
        case gui::NodeType::DepthwiseConv2D:
            // torch Conv2d(C, C x M, k, groups=C): C x M output channels
            g.depth_multiplier = ParseIntParam(params, "depth_multiplier", 1);
            if (g.depth_multiplier <= 0) throw std::invalid_argument("depth_multiplier must be positive");
            if (channels_in > static_cast<size_t>((std::numeric_limits<int>::max)() / g.depth_multiplier))
                throw std::invalid_argument("depthwise output channels exceed int32");
            g.channels_out = static_cast<int>(channels_in) * g.depth_multiplier;
            g.kernel = ParseIntParam(params, "kernel_size", 3);
            g.stride = ParseIntParam(params, "stride", 1);
            g.padding = ResolvePadding(params, g.kernel);
            g.use_bias = ResolveUseBias(params);
            break;
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D:
        case gui::NodeType::MaxPool1D:
        case gui::NodeType::AvgPool1D:
            g.kernel = ParseIntParam(params, "pool_size", 2);
            g.stride = ParseIntParam(params, "stride", g.kernel);
            if (g.stride <= 0) g.stride = g.kernel;
            g.padding = ResolvePadding(params, g.kernel);
            // torch.nn.MaxPool2d / AvgPool2d / MaxPool1d / AvgPool1d: pad at
            // most half the window.
            if (g.kernel > 0 && g.padding > g.kernel / 2)
                throw std::invalid_argument("padding " + std::to_string(g.padding) + " is more than half the pool size " +
                                            std::to_string(g.kernel));
            break;
        case gui::NodeType::ConvTranspose2D:
            g.channels_out = ParseIntParam(params, "out_channels", 32);
            g.kernel = ParseIntParam(params, "kernel_size", 3);
            g.stride = ParseIntParam(params, "stride", 2);
            g.padding = ParseIntParam(params, "padding", 1);
            g.output_padding = ParseIntParam(params, "output_padding", 1);
            g.use_bias = ResolveUseBias(params);
            break;
        case gui::NodeType::AdaptiveAvgPool:
            AdaptiveOutputSize(params);
            break;
        case gui::NodeType::GroupNorm:
            g.groups = ParseIntParam(params, "num_groups", 32);
            if (g.groups <= 0 || channels_in % static_cast<size_t>(g.groups) != 0)
                throw std::invalid_argument("num_groups " + std::to_string(g.groups) + " must divide the " +
                                            std::to_string(channels_in) + " input channels");
            break;
        default:
            break;
    }
    if (g.kernel <= 0) throw std::invalid_argument("kernel size must be positive");
    if (g.stride <= 0) throw std::invalid_argument("stride must be positive");
    if (g.padding < 0) throw std::invalid_argument("padding cannot be negative");
    if (type == gui::NodeType::ConvTranspose2D && (g.output_padding < 0 || g.output_padding >= g.stride))
        throw std::invalid_argument("output_padding must be smaller than the stride");
    if (g.channels_out < 0) throw std::invalid_argument("the channel count cannot be negative");
    if ((type == gui::NodeType::Conv1D || type == gui::NodeType::Conv3D) && g.channels_out == 0)
        throw std::invalid_argument("filters must be positive");
    return g;
}

// The layers of the 1-D (Conv1D) section that slide a window along the
// steps: Conv1D and the 1-D pools.
inline bool IsSequenceWindowLayer(gui::NodeType type) {
    return type == gui::NodeType::Conv1D || type == gui::NodeType::MaxPool1D || type == gui::NodeType::AvgPool1D;
}

// Conv1D, MaxPool1D or AvgPool1D on an [L, C] sample (TOFIX140; the pools
// TOFIX251 251.10b): torch Conv1d / MaxPool1d / AvgPool1d on [N, C, L] give
// L_out = floor((L + 2p - d(k - 1) - 1) / s) + 1 (d = 1 for the pools), with
// `filters` channels for Conv1D and C for a pool. L = 0 is a length that is not
// known, and so is what the window leaves of it. The 1-D section
// (sequence_conv_section.h) and the compiler read this one rule.
inline std::vector<size_t> SequenceSampleShapeAfter(gui::NodeType type, const Params& params,
                                                    const std::vector<size_t>& in) {
    if (in.size() != 2) throw std::invalid_argument("a 1-D layer needs an [L, C] input sample");
    const Geometry g = ResolveGeometry(type, params, in[1]);
    if (!in[1] || in[1] > window_geometry::index_limit)
        throw std::invalid_argument("a 1-D layer needs positive int32 input dimensions");
    const size_t channels = type == gui::NodeType::Conv1D ? static_cast<size_t>(g.channels_out) : in[1];
    if (type == gui::NodeType::Conv1D)
        window_geometry::IndexProduct(in[1] / g.groups, g.kernel, "Conv1D kernel element count");
    if (!in[0]) return {0, channels};
    const auto out = window_geometry::Steps(in[0], g.kernel, g.stride, g.padding, g.dilation);
    if (!out)
        throw std::invalid_argument((type == gui::NodeType::Conv1D ? "kernel " : "pool size ") +
                                    std::to_string(g.kernel) +
                                    (g.dilation > 1 ? " at dilation " + std::to_string(g.dilation) : std::string()) +
                                    " does not fit a length-" + std::to_string(in[0]) + " sequence");
    return {out, channels};
}


// Conv3D on a [D, H, W, C] volume sample (TOFIX140 Group C): torch Conv3d on
// [N, C, D, H, W] gives each axis X' = floor((X + 2p - k) / s) + 1 with
// `filters` channels. The compiler's shape walk and ModelBuilder read this rule.
inline std::vector<size_t> Conv3DSampleShapeAfter(const Params& params, const std::vector<size_t>& in) {
    if (in.size() != 4) throw std::invalid_argument("Conv3D needs a [D, H, W, C] volume sample");
    const Geometry g = ResolveGeometry(gui::NodeType::Conv3D, params, in[3]);
    const auto filters = static_cast<size_t>(g.channels_out);
    const auto volume = window_geometry::Conv3D(in[0], in[1], in[2], in[3], filters, g.kernel, g.stride, g.padding);
    return {volume.depth, volume.height, volume.width, filters};
}

// The [H,W,C] sample a spatial or shape-preserving layer produces from
// `in` ([H,W,C]). Throws std::invalid_argument when the layer cannot take
// the input (a kernel larger than the sample, a bad parameter).
inline std::vector<size_t> SampleShapeAfter(gui::NodeType type, const Params& params,
                                            const std::vector<size_t>& in) {
    if (in.size() != 3) throw std::invalid_argument("a spatial layer needs a [H,W,C] input sample");
    if (IsShapePreservingLayer(type)) return in;
    const long h = static_cast<long>(in[0]);
    const long w = static_cast<long>(in[1]);
    switch (type) {
        case gui::NodeType::Conv2D:
        case gui::NodeType::DepthwiseConv2D:
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D: {
            const Geometry g = ResolveGeometry(type, params, in[2]);
            const long oh = (h + 2 * g.padding - g.kernel) / g.stride + 1;
            const long ow = (w + 2 * g.padding - g.kernel) / g.stride + 1;
            if (h + 2 * g.padding < g.kernel || w + 2 * g.padding < g.kernel || oh <= 0 || ow <= 0)
                throw std::invalid_argument("kernel " + std::to_string(g.kernel) + " does not fit a " +
                                            std::to_string(h) + "x" + std::to_string(w) + " sample");
            const size_t c = g.channels_out > 0 ? static_cast<size_t>(g.channels_out) : in[2];
            return {static_cast<size_t>(oh), static_cast<size_t>(ow), c};
        }
        case gui::NodeType::ConvTranspose2D: {
            const Geometry g = ResolveGeometry(type, params, in[2]);
            const long oh = (h - 1) * g.stride - 2 * g.padding + g.kernel + g.output_padding;
            const long ow = (w - 1) * g.stride - 2 * g.padding + g.kernel + g.output_padding;
            if (oh <= 0 || ow <= 0) throw std::invalid_argument("the transposed convolution produces an empty sample");
            return {static_cast<size_t>(oh), static_cast<size_t>(ow), static_cast<size_t>(g.channels_out)};
        }
        case gui::NodeType::GroupNorm:
            ResolveGeometry(type, params, in[2]);  // validates the groups
            return in;
        case gui::NodeType::InstanceNorm:
            return in;
        case gui::NodeType::SqueezeExcitation:
            ResolveSqueezeExcitation(in[2], params);  // validates the settings
            return in;
        case gui::NodeType::AdaptiveAvgPool: {
            const size_t size = static_cast<size_t>(AdaptiveOutputSize(params));
            return {size, size, in[2]};
        }
        case gui::NodeType::Upsample:
        case gui::NodeType::PixelShuffle: {
            UpsamplingConfiguration resolved;
            if (const auto reason = ResolveUpsamplingConfiguration(type, params, resolved))
                throw std::invalid_argument(*reason);
            return InferUpsamplingSampleShape(type, resolved, in);
        }
        default:
            throw std::invalid_argument("not a spatial layer");
    }
}

}  // namespace cyxwiz::spatial
