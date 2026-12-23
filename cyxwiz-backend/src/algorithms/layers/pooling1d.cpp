// MaxPool1D / AvgPool1D on [L, C, N], on the ArrayFire device only (batch
// first: the input and output turned around that kernel). Each window tap is one
// gather of the input (af::lookup along the steps), so the host loops over the
// pool's taps only, never over steps or rows; the backward gathers each input
// step's gradient from the windows that read it (no scatter), in torch's order
// of the windows.
#include "cyxwiz/layers/pooling.h"

#include "layer_arrayfire_utils.h"
#include "layer_utils.h"
#include "sequence_steps_mask.h"
#include "sequence_time_axis.h"
#include "../arrayfire_eval.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

struct Pool1DGeometry {
    dim_t steps = 0;
    dim_t channels = 0;
    dim_t batch = 0;
    dim_t out_steps = 0;
};

void ValidatePool1DSettings(int pool_size, int& stride, int padding, const char* who) {
    if (stride == -1) stride = pool_size;
    if (pool_size <= 0 || stride <= 0 || padding < 0) {
        throw std::invalid_argument(std::string(who) + " needs a positive pool size and stride and no negative padding");
    }
    if (padding > pool_size / 2) {
        throw std::invalid_argument(std::string(who) + " padding " + std::to_string(padding) +
                                    " is more than half the pool size " + std::to_string(pool_size));
    }
}

Pool1DGeometry ValidatePool1DInput(const Tensor& input, const SequenceWindow& window, const char* who) {
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[0] == 0 || shape[1] == 0 ||
        shape[2] == 0) {
        throw std::invalid_argument(std::string(who) + " expects a Float32 [L, C, N] input with no empty axis");
    }
    const size_t out_steps = SequenceLengthAfterWindow(shape[0], window);
    if (out_steps == 0) {
        throw std::invalid_argument(std::string(who) + ": the pool size " + std::to_string(window.kernel) +
                                    " does not fit a length-" + std::to_string(shape[0]) + " sequence");
    }
    Pool1DGeometry g;
    g.steps = static_cast<dim_t>(CheckedIntDim(shape[0], "pool input length"));
    g.channels = static_cast<dim_t>(CheckedIntDim(shape[1], "pool input channels"));
    g.batch = static_cast<dim_t>(CheckedIntDim(shape[2], "pool batch size"));
    g.out_steps = static_cast<dim_t>(CheckedIntDim(out_steps, "pool output length"));
    return g;
}

// The input step tap `tap` of every window reads, [L_out] s32 kept inside the
// sequence, and whether it is inside: [L_out, C, N] b8.
void TapSteps(const Pool1DGeometry& g, int stride, int padding, int tap, af::array& step, af::array& inside) {
    const af::array at = af::range(af::dim4(g.out_steps), 0, s32) * stride + (tap - padding);
    inside = af::tile(af::moddims(at >= 0 && at < static_cast<int>(g.steps), g.out_steps, 1, 1), 1,
                      static_cast<unsigned>(g.channels), static_cast<unsigned>(g.batch));
    // af::clamp, element by element: af::max / af::min with an int second
    // argument are the reductions along that dimension.
    step = af::clamp(at, 0.0, static_cast<double>(g.steps - 1)).as(s32);
}

// For every input step: the window whose tap `tap` reads it, [L] s32 kept
// inside the output, and whether there is one: [L, C, N] b8.
void WindowsReading(const Pool1DGeometry& g, int stride, int padding, int tap, af::array& window, af::array& found) {
    const af::array offset = af::range(af::dim4(g.steps), 0, s32) + (padding - tap);
    const af::array whole = af::clamp(offset, 0.0, static_cast<double>(g.steps + padding)).as(s32);  // offset >= 0
    const af::array quotient = (whole / stride).as(s32);
    const af::array hit = offset >= 0 && quotient * stride == whole && quotient < static_cast<int>(g.out_steps);
    found = af::tile(af::moddims(hit, g.steps, 1, 1), 1, static_cast<unsigned>(g.channels),
                     static_cast<unsigned>(g.batch));
    window = af::clamp(quotient, 0.0, static_cast<double>(g.out_steps - 1)).as(s32);
}

// b8 [L_out, C, N]: the tap's input step is a real step of its row.
af::array TapStepIsReal(const SequenceLengths& lengths, const af::array& step, const Pool1DGeometry& g) {
    const af::array own = af::moddims(lengths.Lengths().GetSemanticArray().as(s32), 1, 1, g.batch);
    const af::array at = af::tile(af::moddims(step, g.out_steps, 1, 1), 1, 1, static_cast<unsigned>(g.batch));
    return af::tile(at < af::tile(own, static_cast<unsigned>(g.out_steps)), 1, static_cast<unsigned>(g.channels));
}

[[noreturn]] void ThrowPool1DDeviceError(const char* operation, const af::exception& error) {
    throw std::runtime_error(std::string(operation) + " failed on the ArrayFire device: " + error.what());
}

}  // namespace

MaxPool1DLayer::MaxPool1DLayer(int pool_size, int stride, int padding, SequenceTimeAxis axis)
    : pool_size_(pool_size), stride_(stride), padding_(padding), axis_(axis) {
    ValidatePool1DSettings(pool_size_, stride_, padding_, "MaxPool1D");
}

SequenceWindow MaxPool1DLayer::Window() const {
    return {static_cast<size_t>(pool_size_), static_cast<size_t>(stride_), static_cast<size_t>(padding_), 1};
}

Tensor MaxPool1DLayer::Forward(const Tensor& input) {
    has_forward_ = false;
    if (axis_ == SequenceTimeAxis::TimeFirst) return ForwardTimeFirst(input);
    return TimeFirstToBatchFirst(ForwardTimeFirst(BatchFirstToTimeFirst(input, "MaxPool1D")));
}

Tensor MaxPool1DLayer::ForwardTimeFirst(const Tensor& input) {
    forward_lengths_.reset();
    output_lengths_.reset();
    const Pool1DGeometry g = ValidatePool1DInput(input, Window(), "MaxPool1D");
    try {
        const af::array x = TensorToAf(input);
        if (lengths_) (void)TimeFirstRealSteps(*lengths_, g.steps, g.channels, g.batch, "MaxPool1D");
        const af::dim4 out_dims(g.out_steps, g.channels, g.batch);
        af::array best = af::constant(-std::numeric_limits<float>::infinity(), out_dims, f32);
        af::array taps = af::constant(-1, out_dims, s32);
        for (int tap = 0; tap < pool_size_; ++tap) {
            af::array step, use;
            TapSteps(g, stride_, padding_, tap, step, use);
            if (lengths_) use = use && TapStepIsReal(*lengths_, step, g);
            const af::array value = af::lookup(x, step, 0);
            // torch's rule: the first step, then any greater value or a NaN.
            const af::array take = use && (taps < 0 || value > best || af::isNaN(value));
            best = af::select(take, value, best);
            taps = af::select(take, static_cast<double>(tap), taps);
        }
        std::shared_ptr<const SequenceLengths> output_lengths;
        if (lengths_) {
            output_lengths = SequenceLengthsAfterWindows(lengths_, {Window()});
            best = af::select(TimeFirstRealSteps(*output_lengths, g.out_steps, g.channels, g.batch, "MaxPool1D"),
                              best, 0.0f);
        }
        taps = taps.as(s32);
        // One at a time: arrays evaluated together must have one type.
        best.eval();
        taps.eval();
        taps_ = Tensor::FromSemanticArray(taps, {static_cast<size_t>(g.out_steps), static_cast<size_t>(g.channels),
                                                 static_cast<size_t>(g.batch)});
        Tensor result = Tensor::FromSemanticArray(
            best, {static_cast<size_t>(g.out_steps), static_cast<size_t>(g.channels), static_cast<size_t>(g.batch)});
        input_shape_ = input.Shape();
        forward_lengths_ = lengths_;
        output_lengths_ = std::move(output_lengths);
        has_forward_ = true;
        return result;
    } catch (const af::exception& e) {
        ThrowPool1DDeviceError("MaxPool1DLayer::Forward", e);
    }
}

Tensor MaxPool1DLayer::Backward(const Tensor& grad_output) {
    if (!has_forward_) throw std::logic_error("MaxPool1DLayer::Backward requires a successful Forward call");
    if (axis_ == SequenceTimeAxis::TimeFirst) return BackwardTimeFirst(grad_output);
    return TimeFirstToBatchFirst(BackwardTimeFirst(BatchFirstToTimeFirst(grad_output, "MaxPool1D")));
}

Tensor MaxPool1DLayer::BackwardTimeFirst(const Tensor& grad_output) {
    Pool1DGeometry g;
    g.steps = static_cast<dim_t>(input_shape_[0]);
    g.channels = static_cast<dim_t>(input_shape_[1]);
    g.batch = static_cast<dim_t>(input_shape_[2]);
    g.out_steps = static_cast<dim_t>(taps_.Shape()[0]);
    if (grad_output.GetDataType() != DataType::Float32 || grad_output.Shape() != taps_.Shape()) {
        throw std::invalid_argument("MaxPool1D backward needs a Float32 gradient shaped as its output");
    }
    try {
        af::array grad = TensorToAf(grad_output);
        if (output_lengths_)
            grad = af::select(TimeFirstRealSteps(*output_lengths_, g.out_steps, g.channels, g.batch, "MaxPool1D"),
                              grad, 0.0f);
        const af::array taps = TensorToAf(taps_);
        af::array grad_input = af::constant(0.0f, af::dim4(g.steps, g.channels, g.batch), f32);
        // The last tap first: an input step's windows in increasing order, as
        // torch adds them.
        for (int tap = pool_size_ - 1; tap >= 0; --tap) {
            af::array window, found;
            WindowsReading(g, stride_, padding_, tap, window, found);
            const af::array hit = found && af::lookup(taps, window, 0) == tap;
            grad_input = grad_input + af::select(hit, af::lookup(grad, window, 0), 0.0f);
        }
        if (forward_lengths_)
            grad_input = af::select(TimeFirstRealSteps(*forward_lengths_, g.steps, g.channels, g.batch, "MaxPool1D"),
                                    grad_input, 0.0f);
        grad_input.eval();
        return Tensor::FromSemanticArray(grad_input, input_shape_);
    } catch (const af::exception& e) {
        ThrowPool1DDeviceError("MaxPool1DLayer::Backward", e);
    }
}

AvgPool1DLayer::AvgPool1DLayer(int pool_size, int stride, int padding, SequenceTimeAxis axis)
    : pool_size_(pool_size), stride_(stride), padding_(padding), axis_(axis) {
    ValidatePool1DSettings(pool_size_, stride_, padding_, "AvgPool1D");
}

SequenceWindow AvgPool1DLayer::Window() const {
    return {static_cast<size_t>(pool_size_), static_cast<size_t>(stride_), static_cast<size_t>(padding_), 1};
}

Tensor AvgPool1DLayer::Forward(const Tensor& input) {
    has_forward_ = false;
    if (axis_ == SequenceTimeAxis::TimeFirst) return ForwardTimeFirst(input);
    return TimeFirstToBatchFirst(ForwardTimeFirst(BatchFirstToTimeFirst(input, "AvgPool1D")));
}

Tensor AvgPool1DLayer::ForwardTimeFirst(const Tensor& input) {
    forward_lengths_.reset();
    output_lengths_.reset();
    const Pool1DGeometry g = ValidatePool1DInput(input, Window(), "AvgPool1D");
    try {
        const af::array x = TensorToAf(input);
        if (lengths_) (void)TimeFirstRealSteps(*lengths_, g.steps, g.channels, g.batch, "AvgPool1D");
        // The window's steps in order from 0, as torch sums them; the padding
        // and a row's padded steps add 0.
        af::array sum = af::constant(0.0f, af::dim4(g.out_steps, g.channels, g.batch), f32);
        for (int tap = 0; tap < pool_size_; ++tap) {
            af::array step, use;
            TapSteps(g, stride_, padding_, tap, step, use);
            if (lengths_) use = use && TapStepIsReal(*lengths_, step, g);
            sum = sum + af::select(use, af::lookup(x, step, 0), 0.0f);
        }
        af::array output = sum / static_cast<float>(pool_size_);
        std::shared_ptr<const SequenceLengths> output_lengths;
        if (lengths_) {
            output_lengths = SequenceLengthsAfterWindows(lengths_, {Window()});
            output = af::select(TimeFirstRealSteps(*output_lengths, g.out_steps, g.channels, g.batch, "AvgPool1D"),
                                output, 0.0f);
        }
        output.eval();
        Tensor result = Tensor::FromSemanticArray(
            output, {static_cast<size_t>(g.out_steps), static_cast<size_t>(g.channels), static_cast<size_t>(g.batch)});
        input_shape_ = input.Shape();
        forward_lengths_ = lengths_;
        output_lengths_ = std::move(output_lengths);
        has_forward_ = true;
        return result;
    } catch (const af::exception& e) {
        ThrowPool1DDeviceError("AvgPool1DLayer::Forward", e);
    }
}

Tensor AvgPool1DLayer::Backward(const Tensor& grad_output) {
    if (!has_forward_) throw std::logic_error("AvgPool1DLayer::Backward requires a successful Forward call");
    if (axis_ == SequenceTimeAxis::TimeFirst) return BackwardTimeFirst(grad_output);
    return TimeFirstToBatchFirst(BackwardTimeFirst(BatchFirstToTimeFirst(grad_output, "AvgPool1D")));
}

Tensor AvgPool1DLayer::BackwardTimeFirst(const Tensor& grad_output) {
    Pool1DGeometry g;
    g.steps = static_cast<dim_t>(input_shape_[0]);
    g.channels = static_cast<dim_t>(input_shape_[1]);
    g.batch = static_cast<dim_t>(input_shape_[2]);
    g.out_steps = static_cast<dim_t>(SequenceLengthAfterWindow(input_shape_[0], Window()));
    if (grad_output.GetDataType() != DataType::Float32 ||
        grad_output.Shape() != std::vector<size_t>{static_cast<size_t>(g.out_steps), input_shape_[1], input_shape_[2]}) {
        throw std::invalid_argument("AvgPool1D backward needs a Float32 gradient shaped as its output");
    }
    try {
        af::array grad = TensorToAf(grad_output);
        if (output_lengths_)
            grad = af::select(TimeFirstRealSteps(*output_lengths_, g.out_steps, g.channels, g.batch, "AvgPool1D"),
                              grad, 0.0f);
        const af::array share = grad / static_cast<float>(pool_size_);
        af::array grad_input = af::constant(0.0f, af::dim4(g.steps, g.channels, g.batch), f32);
        for (int tap = pool_size_ - 1; tap >= 0; --tap) {
            af::array window, found;
            WindowsReading(g, stride_, padding_, tap, window, found);
            grad_input = grad_input + af::select(found, af::lookup(share, window, 0), 0.0f);
        }
        if (forward_lengths_)
            grad_input = af::select(TimeFirstRealSteps(*forward_lengths_, g.steps, g.channels, g.batch, "AvgPool1D"),
                                    grad_input, 0.0f);
        grad_input.eval();
        return Tensor::FromSemanticArray(grad_input, input_shape_);
    } catch (const af::exception& e) {
        ThrowPool1DDeviceError("AvgPool1DLayer::Backward", e);
    }
}

}  // namespace cyxwiz
