// Conv1D on [L, C, N], on the ArrayFire device only (batch first: the input and
// output turned around that kernel). A sparse gather built once per input length
// takes each output position's dilated window (zero padding reads nothing), and
// each sample's convolution (each group's, with groups) is one batched matmul
// straight into the [L_out, F, N] layout; backward scatters the window gradients
// back with the transposed gather. The kernel has no unwrap and no reorder:
// ArrayFire 3.10's CUDA backend fails to compile its unwrap and strided-copy
// kernels for these shapes. The CPU is ArrayFire's CPU backend.
#include "cyxwiz/layers/convolution.h"

#include "layer_arrayfire_utils.h"
#include "layer_utils.h"
#include "sequence_steps_mask.h"
#include "sequence_time_axis.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "../arrayfire_matmul.h"


namespace cyxwiz {

namespace {

struct Conv1DGeometry {
    size_t input_length;
    size_t in_channels;
    size_t batch_size;
    size_t output_length;
    size_t kernel_elements;  // one group's window: (C / groups) * kernel_size
    size_t matrix_columns;
    size_t groups;
};

// torch's [F, C / groups, k].
std::vector<size_t> Conv1DWeightShape(int out_channels,
                                      int in_channels,
                                      int kernel_size,
                                      int groups) {
    return {
        static_cast<size_t>(out_channels),
        static_cast<size_t>(in_channels / groups),
        static_cast<size_t>(kernel_size),
    };
}

std::vector<size_t> Conv1DOutputShape(const Conv1DGeometry& geometry,
                                      int out_channels) {
    return {
        geometry.output_length,
        static_cast<size_t>(out_channels),
        geometry.batch_size,
    };
}

Conv1DGeometry ValidateConv1DForwardInput(const Tensor& input,
                                          int in_channels,
                                          int out_channels,
                                          int kernel_size,
                                          int stride,
                                          int padding,
                                          int dilation,
                                          int groups,
                                          const Tensor& weights,
                                          const Tensor& bias,
                                          bool use_bias) {
    if (input.GetDataType() != DataType::Float32) {
        throw std::runtime_error("Conv1D requires Float32 input");
    }
    if (input.Shape().size() != 3) {
        throw std::runtime_error("Conv1D expects [L, C, N] input");
    }
    if (input.Shape()[0] == 0 || input.Shape()[1] == 0 ||
        input.Shape()[2] == 0) {
        throw std::runtime_error(
            "Conv1D does not support empty dimensions");
    }
    if (weights.GetDataType() != DataType::Float32 ||
        (use_bias && bias.GetDataType() != DataType::Float32)) {
        throw std::runtime_error("Conv1D requires Float32 parameters");
    }
    if (weights.Shape() !=
        Conv1DWeightShape(out_channels, in_channels, kernel_size, groups)) {
        throw std::runtime_error("Conv1D forward weight shape mismatch");
    }
    if (use_bias &&
        bias.Shape() !=
            std::vector<size_t>{static_cast<size_t>(out_channels)}) {
        throw std::runtime_error("Conv1D forward bias shape mismatch");
    }

    const std::vector<size_t>& shape = input.Shape();
    if (shape[1] != static_cast<size_t>(in_channels)) {
        throw std::runtime_error("Conv1D forward input channel mismatch");
    }

    const size_t dilated_span = CheckedLayerProduct(
        static_cast<size_t>(dilation),
        static_cast<size_t>(kernel_size - 1),
        "Conv1D",
        "effective kernel span");
    if (dilated_span == (std::numeric_limits<size_t>::max)()) {
        throw std::overflow_error("Conv1D effective kernel overflow");
    }
    const size_t effective_kernel = dilated_span + 1;
    const size_t padded_length = CheckedSpatialPaddedExtent(
        shape[0], padding, "Conv1D");
    if (padded_length < effective_kernel) {
        throw std::runtime_error(
            "Conv1D kernel is larger than padded input");
    }

    const size_t output_length =
        (padded_length - effective_kernel) /
            static_cast<size_t>(stride) +
        1;
    const size_t kernel_elements = CheckedLayerProduct(
        static_cast<size_t>(kernel_size),
        shape[1] / static_cast<size_t>(groups),
        "Conv1D",
        "kernel element count");
    const size_t matrix_columns = CheckedLayerProduct(
        output_length,
        shape[2],
        "Conv1D",
        "matrix column count");

    (void)CheckedIntDim(shape[0], "Conv1D input length");
    (void)CheckedIntDim(shape[1], "Conv1D input channels");
    (void)CheckedIntDim(shape[2], "Conv1D batch size");
    (void)CheckedIntDim(output_length, "Conv1D output length");
    (void)CheckedIntDim(kernel_elements, "Conv1D kernel element count");
    (void)CheckedIntDim(matrix_columns, "Conv1D matrix column count");

    return {
        shape[0],
        shape[1],
        shape[2],
        output_length,
        kernel_elements,
        matrix_columns,
        static_cast<size_t>(groups),
    };
}

Conv1DGeometry ValidateConv1DBackwardInput(const Tensor& cached_input,
                                           const Tensor& grad_output,
                                           int in_channels,
                                           int out_channels,
                                           int kernel_size,
                                           int stride,
                                           int padding,
                                           int dilation,
                                           int groups,
                                           const Tensor& weights,
                                           const Tensor& bias,
                                           bool use_bias) {
    const Conv1DGeometry geometry = ValidateConv1DForwardInput(
        cached_input,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        weights,
        bias,
        use_bias);
    if (grad_output.GetDataType() != DataType::Float32) {
        throw std::runtime_error(
            "Conv1D backward requires Float32 grad_output");
    }
    if (grad_output.Shape() != Conv1DOutputShape(geometry, out_channels)) {
        throw std::runtime_error(
            "Conv1D backward gradient shape does not match Forward output");
    }
    return geometry;
}


[[noreturn]] void ThrowConv1DDeviceError(const char* operation, const af::exception& error) {
    throw std::runtime_error(std::string(operation) + " failed on the ArrayFire device: " + error.what());
}


} // namespace

// For one input length: G [C*k*L_out, L*C] gathers, for group g of G groups
// of Cg = C / G channels, window o, tap j, the group's channel c (row
// (c + Cg*j) + Cg*k*o + Cg*k*L_out*g) from input element
// (o*stride + j*dilation - padding, g*Cg + c) (column l + L*(g*Cg + c));
// padding reads nothing. One group's rows are one block, so the product is
// batched over the groups. With one group this is row (c + C*j) + C*k*o.
// scatter is G^T.
struct Conv1DLayer::DeviceGather {
    size_t length = 0;
    af::array gather;
    af::array scatter;
};

Conv1DLayer::Conv1DLayer(int in_channels,
                         int out_channels,
                         int kernel_size,
                         int stride,
                         int padding,
                         int dilation,
                         bool use_bias,
                         int groups,
                         SequenceTimeAxis axis)
    : in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      use_bias_(use_bias),
      groups_(groups),
      axis_(axis),
      gather_(std::make_shared<DeviceGather>()) {
    if (in_channels_ <= 0 || out_channels_ <= 0 || kernel_size_ <= 0 ||
        stride_ <= 0 || padding_ < 0 || dilation_ <= 0) {
        throw std::invalid_argument(
            "Conv1D requires positive channels/kernel/stride/dilation and "
            "non-negative padding");
    }
    if (groups_ <= 0 || in_channels_ % groups_ != 0 || out_channels_ % groups_ != 0) {
        throw std::invalid_argument("Conv1D groups " + std::to_string(groups_) + " must divide the " +
                                    std::to_string(in_channels_) + " input and " + std::to_string(out_channels_) +
                                    " output channels");
    }

    const size_t fan_in_size = CheckedLayerProduct(
        static_cast<size_t>(in_channels_ / groups_),
        static_cast<size_t>(kernel_size_),
        "Conv1D",
        "fan-in");
    if (fan_in_size > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        throw std::overflow_error("Conv1D fan-in exceeds ArrayFire limit");
    }
    // An explicit shape: guessing it from the array would drop a trailing 1
    // (kernel 1: [F, C, 1] became [F, C]; TOFIX223 0.14).
    weights_ = Tensor::FromSemanticArray(
        XavierUniform(static_cast<int>(fan_in_size), out_channels_,
                      af::dim4(out_channels_, in_channels_ / groups_, kernel_size_)),
        Conv1DWeightShape(out_channels_, in_channels_, kernel_size_, groups_));
    if (use_bias_) {
        bias_ = AfToTensor(
            af::constant(0.0f, af::dim4(out_channels_)));
    }

    grad_weights_ = Tensor::Zeros(
        Conv1DWeightShape(out_channels_, in_channels_, kernel_size_, groups_));
    if (use_bias_) {
        grad_bias_ = Tensor::Zeros({static_cast<size_t>(out_channels_)});
    }
}

namespace {

// The gather for this geometry, rebuilt only when the input length changes.
void EnsureConv1DGather(size_t& cached_length, af::array& gather, af::array& scatter,
                        const Conv1DGeometry& geometry, int kernel_size, int stride, int padding, int dilation) {
    if (cached_length == geometry.input_length && !gather.isempty()) return;
    const size_t length = geometry.input_length;
    const size_t channels = geometry.in_channels;
    const size_t group_channels = channels / geometry.groups;
    const size_t taps = static_cast<size_t>(kernel_size);
    const size_t rows = channels * taps * geometry.output_length;
    const size_t columns = length * channels;
    std::vector<int> gather_offsets(rows + 1, 0), gather_columns;
    std::vector<int> scatter_offsets(columns + 1, 0);
    gather_columns.reserve(rows);
    size_t row = 0;
    for (size_t g = 0; g < geometry.groups; ++g) {
        for (size_t o = 0; o < geometry.output_length; ++o) {
            for (size_t j = 0; j < taps; ++j) {
                const long long position = static_cast<long long>(o) * stride +
                                           static_cast<long long>(j) * dilation - padding;
                for (size_t c = 0; c < group_channels; ++c, ++row) {
                    gather_offsets[row + 1] = gather_offsets[row];
                    if (position < 0 || position >= static_cast<long long>(length)) continue;
                    const int column =
                        static_cast<int>(static_cast<size_t>(position) + length * (g * group_channels + c));
                    gather_columns.push_back(column);
                    ++gather_offsets[row + 1];
                    ++scatter_offsets[static_cast<size_t>(column) + 1];
                }
            }
        }
    }
    for (size_t i = 0; i < columns; ++i) scatter_offsets[i + 1] += scatter_offsets[i];
    // The transpose: for each input element, the rows that read it.
    std::vector<int> scatter_rows(gather_columns.size());
    std::vector<int> fill(scatter_offsets.begin(), scatter_offsets.end() - 1);
    for (size_t r = 0; r < rows; ++r) {
        for (int e = gather_offsets[r]; e < gather_offsets[r + 1]; ++e) {
            scatter_rows[static_cast<size_t>(fill[static_cast<size_t>(gather_columns[static_cast<size_t>(e)])]++)] =
                static_cast<int>(r);
        }
    }
    const std::vector<float> ones(gather_columns.size(), 1.0f);
    const dim_t nnz = static_cast<dim_t>(ones.size());
    gather = af::sparse(static_cast<dim_t>(rows), static_cast<dim_t>(columns), nnz, ones.data(),
                              gather_offsets.data(), gather_columns.data(), f32, AF_STORAGE_CSR, afHost);
    scatter = af::sparse(static_cast<dim_t>(columns), static_cast<dim_t>(rows), nnz, ones.data(),
                               scatter_offsets.data(), scatter_rows.data(), f32, AF_STORAGE_CSR, afHost);
    cached_length = length;
}

// [Cg*k, L_out, G*N]: column o of batch entry g + G*n is group g's window o
// of sample n, row c + Cg*j. One group: [C*k, L_out, N].
af::array Conv1DColumns(const af::array& gather, const af::array& input, const Conv1DGeometry& geometry) {
    const af::array x = af::moddims(input, static_cast<dim_t>(geometry.input_length * geometry.in_channels),
                                    static_cast<dim_t>(geometry.batch_size));
    return af::moddims(cyxwiz::DeviceMatMul(gather, x), static_cast<dim_t>(geometry.kernel_elements),
                       static_cast<dim_t>(geometry.output_length),
                       static_cast<dim_t>(geometry.groups * geometry.batch_size));
}

// Weights [F, Cg, k] -> [Cg*k, F/G, G] (row c + Cg*j; output channel
// f + (F/G)*g is filter f of group g, as torch), batched over N for the
// matmuls: [Cg*k, F/G, G*N]. One group: [C*k, F, N].
af::array Conv1DFilters(const Tensor& weights, const Conv1DGeometry& geometry, int out_channels) {
    const af::array filters = af::transpose(af::moddims(TensorToAf(weights), static_cast<dim_t>(out_channels),
                                                        static_cast<dim_t>(geometry.kernel_elements)));
    const dim_t groups = static_cast<dim_t>(geometry.groups);
    return af::tile(af::moddims(filters, static_cast<dim_t>(geometry.kernel_elements), out_channels / groups, groups),
                    1, 1, static_cast<unsigned>(geometry.batch_size));
}

}  // namespace

SequenceWindow Conv1DLayer::Window() const {
    return {static_cast<size_t>(kernel_size_), static_cast<size_t>(stride_), static_cast<size_t>(padding_),
            static_cast<size_t>(dilation_)};
}

Tensor Conv1DLayer::Forward(const Tensor& input) {
    has_forward_ = false;
    if (axis_ == SequenceTimeAxis::TimeFirst) return ForwardTimeFirst(input);
    return TimeFirstToBatchFirst(ForwardTimeFirst(BatchFirstToTimeFirst(input, "Conv1D")));
}

Tensor Conv1DLayer::ForwardTimeFirst(const Tensor& input) {
    forward_lengths_.reset();
    output_lengths_.reset();
    const Conv1DGeometry geometry = ValidateConv1DForwardInput(
        input,
        in_channels_,
        out_channels_,
        kernel_size_,
        stride_,
        padding_,
        dilation_,
        groups_,
        weights_,
        bias_,
        use_bias_);
    const std::vector<size_t> output_shape =
        Conv1DOutputShape(geometry, out_channels_);
    const dim_t steps = static_cast<dim_t>(geometry.input_length);
    const dim_t channels = static_cast<dim_t>(geometry.in_channels);
    const dim_t batch = static_cast<dim_t>(geometry.batch_size);
    const dim_t out_steps = static_cast<dim_t>(geometry.output_length);

    try {
        // A padded row reads its own steps only: the pads are selected out.
        af::array x = TensorToAf(input);
        std::shared_ptr<const SequenceLengths> output_lengths;
        if (lengths_) {
            x = af::select(TimeFirstRealSteps(*lengths_, steps, channels, batch, "Conv1D"), x, 0.0f);
            output_lengths = SequenceLengthsAfterWindows(lengths_, {Window()});
        }
        EnsureConv1DGather(gather_->length, gather_->gather, gather_->scatter, geometry, kernel_size_, stride_,
                           padding_, dilation_);
        // Per sample (and group): [L_out, Cg*k] x [Cg*k, F/G] -> [L_out, F, N], the output layout.
        af::array output = af::moddims(cyxwiz::DeviceMatMulTN(Conv1DColumns(gather_->gather, x, geometry),
                                                              Conv1DFilters(weights_, geometry, out_channels_)),
                                       out_steps, static_cast<dim_t>(out_channels_), batch);
        if (use_bias_) {
            output += af::tile(af::moddims(TensorToAf(bias_), 1, out_channels_, 1),
                               af::dim4(out_steps, 1, batch));
        }
        // A padded row's output steps after its own are 0.
        if (output_lengths) {
            output = af::select(
                TimeFirstRealSteps(*output_lengths, out_steps, static_cast<dim_t>(out_channels_), batch, "Conv1D"),
                output, 0.0f);
        }
        output.eval();
        Tensor result = Tensor::FromSemanticArray(output, output_shape);
        if (lengths_) {
            x.eval();
            cached_input_ = Tensor::FromSemanticArray(x, input.Shape());
        } else {
            cached_input_ = input;
        }
        forward_lengths_ = lengths_;
        output_lengths_ = std::move(output_lengths);
        has_forward_ = true;
        return result;
    } catch (const af::exception& e) {
        ThrowConv1DDeviceError("Conv1DLayer::Forward", e);
    }
}

Tensor Conv1DLayer::Backward(const Tensor& grad_output) {
    if (!has_forward_) throw std::logic_error("Conv1DLayer::Backward requires a successful Forward call");
    if (axis_ == SequenceTimeAxis::TimeFirst) return BackwardTimeFirst(grad_output);
    return TimeFirstToBatchFirst(BackwardTimeFirst(BatchFirstToTimeFirst(grad_output, "Conv1D")));
}

Tensor Conv1DLayer::BackwardTimeFirst(const Tensor& grad_output) {
    const Conv1DGeometry geometry = ValidateConv1DBackwardInput(
        cached_input_,
        grad_output,
        in_channels_,
        out_channels_,
        kernel_size_,
        stride_,
        padding_,
        dilation_,
        groups_,
        weights_,
        bias_,
        use_bias_);
    const dim_t steps = static_cast<dim_t>(geometry.input_length);
    const dim_t channels = static_cast<dim_t>(geometry.in_channels);
    const dim_t batch = static_cast<dim_t>(geometry.batch_size);
    const dim_t out_steps = static_cast<dim_t>(geometry.output_length);
    const dim_t groups = static_cast<dim_t>(geometry.groups);
    const dim_t group_filters = static_cast<dim_t>(out_channels_) / groups;

    try {
        EnsureConv1DGather(gather_->length, gather_->gather, gather_->scatter, geometry, kernel_size_, stride_,
                           padding_, dilation_);
        // The cached input holds the pads as 0 already (Forward).
        const af::array columns = Conv1DColumns(gather_->gather, TensorToAf(cached_input_), geometry);
        const af::array filters = Conv1DFilters(weights_, geometry, out_channels_);  // [Cg*k, F/G, G*N]
        af::array grad = TensorToAf(grad_output);                                     // [L_out, F, N]
        // No gradient comes from a padded output step.
        if (output_lengths_) {
            grad = af::select(
                TimeFirstRealSteps(*output_lengths_, out_steps, static_cast<dim_t>(out_channels_), batch, "Conv1D"),
                grad, 0.0f);
        }
        const af::array grad_groups = af::moddims(grad, out_steps, group_filters, groups * batch);

        // dW: sum over samples of columns . grad -> [Cg*k, F/G, G] -> [Cg*k, F] -> [F, Cg, k]
        const af::array products = cyxwiz::DeviceMatMul(columns, grad_groups);  // [Cg*k, F/G, G*N]
        const af::array grad_filters =
            groups == 1 ? af::sum(products, 2)
                        : af::sum(af::moddims(products, static_cast<dim_t>(geometry.kernel_elements), group_filters,
                                              groups, batch),
                                  3);
        af::array grad_weight = af::moddims(
            af::transpose(af::moddims(grad_filters, static_cast<dim_t>(geometry.kernel_elements),
                                      static_cast<dim_t>(out_channels_))),
            static_cast<dim_t>(out_channels_), static_cast<dim_t>(in_channels_ / groups_),
            static_cast<dim_t>(kernel_size_));
        grad_weight.eval();

        if (use_bias_) {
            af::array grad_bias = af::moddims(af::sum(af::sum(grad, 0), 2), out_channels_);
            grad_bias.eval();
            grad_bias_ = Tensor::FromSemanticArray(grad_bias, {static_cast<size_t>(out_channels_)});
        }

        // dX: each window's gradient [Cg*k, L_out, G*N], scattered back by G^T.
        const af::array grad_columns = af::moddims(
            cyxwiz::DeviceMatMulNT(filters, grad_groups),
            static_cast<dim_t>(geometry.kernel_elements * geometry.output_length * geometry.groups), batch);
        af::array grad_input = af::moddims(cyxwiz::DeviceMatMul(gather_->scatter, grad_columns), steps, channels,
                                           batch);
        // No gradient reaches a padded input step.
        if (forward_lengths_) {
            grad_input = af::select(TimeFirstRealSteps(*forward_lengths_, steps, channels, batch, "Conv1D"),
                                    grad_input, 0.0f);
        }
        grad_input.eval();

        grad_weights_ = Tensor::FromSemanticArray(
            grad_weight, Conv1DWeightShape(out_channels_, in_channels_, kernel_size_, groups_));
        return Tensor::FromSemanticArray(grad_input, cached_input_.Shape());
    } catch (const af::exception& e) {
        ThrowConv1DDeviceError("Conv1DLayer::Backward", e);
    }
}

std::map<std::string, Tensor> Conv1DLayer::GetParameters() {
    std::map<std::string, Tensor> params;
    params["weights"] = weights_;
    params["grad_weights"] = grad_weights_;
    if (use_bias_) {
        params["bias"] = bias_;
        params["grad_bias"] = grad_bias_;
    }
    return params;
}

void Conv1DLayer::SetParameters(
    const std::map<std::string, Tensor>& params) {
    bool changed = false;
    if (params.count("weights")) {
        weights_ = params.at("weights");
        changed = true;
    }
    if (params.count("bias") && use_bias_) {
        bias_ = params.at("bias");
        changed = true;
    }
    if (changed) {
        has_forward_ = false;
    }
}

} // namespace cyxwiz
