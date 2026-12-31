#include "cyxwiz/layers/linear.h"
#include "cyxwiz/linear_execution.h"
#include "../arrayfire_backend_utils.h"
#include "../device_random.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <spdlog/spdlog.h>
#include <cyxwiz/error_codes.h>

#include <arrayfire.h>
#include "../arrayfire_matmul.h"
#include "../arrayfire_indexed.h"
#include <algorithm>

namespace cyxwiz {
namespace {

thread_local bool prefer_low_latency = false;

// The first BLAS call in a fresh OpenCL process can dominate an entire
// small Dense training run. For a tiny Float32 layer, broadcast without
// tiling either operand, then reduce over the shared axis. At most 16^3
// products (16 KiB) are live. Keep sequence and sparse paths separate.
bool UseSmallProduct(size_t rows, size_t inputs, size_t outputs) {
    constexpr size_t limit = 16;
    return prefer_low_latency && rows && rows <= limit && inputs && inputs <= limit && outputs && outputs <= limit &&
           af::getActiveBackend() == AF_BACKEND_OPENCL;
}

af::array BroadcastProduct(const af::array& a, const af::array& b) {
    af_array result = nullptr;
    const af_err status = af_mul(&result, a.get(), b.get(), true);
    if (status != AF_SUCCESS) throw af::exception("Linear broadcast product", __FILE__, __LINE__, status);
    return af::array(result);
}

void ValidateLinearSparseCsrBatchView(
    const LinearSparseCsrBatchView& input,
    size_t expected_columns) {
    if (input.rows == 0 || input.columns == 0) {
        throw std::invalid_argument(
            "LinearLayer sparse CSR input must have positive dimensions");
    }
    if (input.columns != expected_columns) {
        throw std::invalid_argument(
            "LinearLayer sparse CSR input features mismatch. Expected " +
            std::to_string(expected_columns) + ", got " +
            std::to_string(input.columns));
    }
    if (input.rows > static_cast<size_t>(
            (std::numeric_limits<int32_t>::max)()) ||
        input.columns > static_cast<size_t>(
            (std::numeric_limits<int32_t>::max)()) ||
        input.nnz > static_cast<size_t>(
            (std::numeric_limits<int32_t>::max)())) {
        throw std::length_error(
            "LinearLayer sparse CSR dimensions exceed the int32 boundary");
    }
    if (input.row_offsets == nullptr) {
        throw std::invalid_argument(
            "LinearLayer sparse CSR row offsets are null");
    }
    if (input.nnz > 0 &&
        (input.column_indices == nullptr || input.values == nullptr)) {
        throw std::invalid_argument(
            "LinearLayer sparse CSR values or column indices are null");
    }
    if (input.row_offsets[0] != 0 ||
        input.row_offsets[input.rows] != static_cast<int32_t>(input.nnz)) {
        throw std::invalid_argument(
            "LinearLayer sparse CSR row offsets do not bound nnz");
    }
    int32_t previous = 0;
    for (size_t row = 0; row <= input.rows; ++row) {
        const int32_t offset = input.row_offsets[row];
        if (offset < previous || offset < 0 ||
            static_cast<size_t>(offset) > input.nnz) {
            throw std::invalid_argument(
                "LinearLayer sparse CSR row offsets are not canonical");
        }
        previous = offset;
    }
    for (size_t index = 0; index < input.nnz; ++index) {
        const int32_t column = input.column_indices[index];
        if (column < 0 || static_cast<size_t>(column) >= input.columns) {
            throw std::invalid_argument(
                "LinearLayer sparse CSR column index is out of range");
        }
    }
}


} // namespace

ScopedLinearExecution::ScopedLinearExecution(bool enabled) noexcept : previous_(prefer_low_latency) {
    prefer_low_latency = enabled;
}

ScopedLinearExecution::~ScopedLinearExecution() {
    prefer_low_latency = previous_;
}

LinearLayer::LinearLayer(size_t in_features, size_t out_features, bool use_bias)
    : in_features_(in_features)
    , out_features_(out_features)
    , use_bias_(use_bias)
{
    // InitializeWeights creates the parameters directly on the selected
    // device. Check the shape and byte count before narrowing to dim_t,
    // without allocating host copies of parameters or unused gradients.
    if (in_features == 0 || out_features == 0) {
        throw std::invalid_argument("LinearLayer: input and output feature counts must be positive");
    }
    constexpr size_t max_elements = (std::min)(
        static_cast<size_t>((std::numeric_limits<dim_t>::max)()),
        (std::numeric_limits<size_t>::max)() / sizeof(float));
    if (in_features > max_elements / out_features) {
        throw std::overflow_error("LinearLayer: Float32 weight shape exceeds the supported size");
    }
    InitializeWeights();
}

void LinearLayer::InitializeWeights() {
    // Xavier/Glorot initialization: weights ~ U(-sqrt(6/(in+out)), sqrt(6/(in+out)))
    double limit = std::sqrt(6.0 / (in_features_ + out_features_));

    try {
        af::array w_gpu = af::randu(static_cast<dim_t>(out_features_),
                                     static_cast<dim_t>(in_features_), f32);
        // Scale to [-limit, limit]
        w_gpu = (w_gpu * 2.0f - 1.0f) * static_cast<float>(limit);
        w_gpu.eval();

        weight_ = Tensor::FromArrayRowMajor2D(w_gpu);

        if (use_bias_) {
            bias_ = Tensor::Zeros({out_features_}, DataType::Float32);
        }

        spdlog::debug("LinearLayer({}, {}) initialized with Xavier (ArrayFire)", in_features_, out_features_);
        return;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LinearLayer::InitializeWeights failed on the ArrayFire device: ") + e.what());
    }
}

Tensor LinearLayer::Forward(const Tensor& input) {
    // Only a successful forward can supply the next backward.
    input_cache_ = Tensor();
    const auto& input_shape = input.Shape();
    bool is_batched = input_shape.size() == 2;

    if (!is_batched && input_shape.size() != 1) {
        throw std::runtime_error("LinearLayer: Input must be 1D or 2D tensor");
    }

    size_t batch_size = is_batched ? input_shape[0] : 1;
    size_t in_features = is_batched ? input_shape[1] : input_shape[0];

    if (in_features != in_features_) {
        throw std::runtime_error("LinearLayer: Input features mismatch. Expected " +
                               std::to_string(in_features_) + ", got " +
                               std::to_string(in_features));
    }

    try {
        Tensor next_input;
        af::array input_gpu;
        if (is_batched) {
            // The backward reads the input on the device: keep the device
            // array only (shared with the input), so a host batch is neither
            // copied on the host nor uploaded a second time.
            const af::array input_rows = input.GetArrayRowMajor2D();
            next_input = Tensor::FromArrayRowMajor2D(input_rows);
            input_gpu = input_rows.as(af::dtype::f32);
        } else {
            next_input = input;
            input_gpu = af::moddims(
                input.GetArray(),
                1,
                static_cast<dim_t>(in_features)).as(af::dtype::f32);
        }

        af::array weight_gpu =
            weight_.GetArrayRowMajor2D().as(af::dtype::f32);
        af::array output_gpu;
        if (UseSmallProduct(batch_size, in_features_, out_features_)) {
            // [batch, outputs, inputs] has two contiguous leading axes.
            // Fold them into rows so the input sum can reuse backward's
            // axis-1 reduction kernel without transposing any products.
            const af::array products = BroadcastProduct(
                af::moddims(input_gpu, batch_size, 1, in_features_),
                af::moddims(weight_gpu, 1, out_features_, in_features_));
            // Materialize before changing shape. Reshaping a lazy broadcast
            // can otherwise generate a separate OpenCL indexing kernel.
            products.eval();
            const af::array rows = af::moddims(products, batch_size * out_features_, in_features_);
            output_gpu = af::moddims(af::sum(rows, 1), batch_size, out_features_);
        } else {
            output_gpu = cyxwiz::DeviceMatMul(input_gpu, weight_gpu, AF_MAT_NONE, AF_MAT_TRANS);
        }
        output_gpu.eval();

        if (use_bias_) {
            af::array bias_gpu = af::moddims(
                bias_.GetArray(),
                1,
                static_cast<dim_t>(out_features_)).as(af::dtype::f32);
            output_gpu = output_gpu + af::tile(
                bias_gpu,
                static_cast<unsigned int>(batch_size),
                1);
            output_gpu.eval();
        }

        Tensor output = is_batched ? Tensor::FromArrayRowMajor2D(output_gpu) : Tensor(af::flat(output_gpu));
        input_cache_ = std::move(next_input);
        return output;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LinearLayer::Forward failed on the ArrayFire device: ") + e.what());
    }
}

// The batch's CSR on the device and the host view it came from: the backward
// of the same batch (the same host buffers and sizes) reuses it.
struct LinearLayer::SparseCsrDevice {
    LinearSparseCsrBatchView view;
    af::array matrix;
};

namespace {

// Transposed sparse multiplication can scatter into the same gradient
// from several CUDA blocks. Reduce by feature in a fixed row order instead,
// using the CSR already uploaded for the forward pass.
af::array CudaSparseWeightGradient(const af::array& matrix, const af::array& grad) {
    const auto coo = af::sparseConvertTo(matrix, AF_STORAGE_COO);
    af::array rows = af::sparseGetRowIdx(coo);
    af::array features = af::sparseGetColIdx(coo);
    af::array values = af::sparseGetValues(coo);
    const dim_t count = values.elements();
    const dim_t outputs = grad.dims(1);
    if (count > 1) {
        af::array sorted, order;
        const auto key = features.as(u64) * static_cast<unsigned long long>(matrix.dims(0)) + rows.as(u64);
        SortWithIndex(sorted, order, key);
        features = af::lookup(features, order, 0);
        rows = af::lookup(rows, order, 0);
        values = af::lookup(values, order, 0);
    }
    // Bound the gathered contribution matrix even with a wide output.
    const dim_t width = (std::max)(dim_t{1}, dim_t{1 << 20} / count);
    af::array result = af::constant(0.0f, matrix.dims(1), outputs, f32);
    for (dim_t first = 0; first < outputs; first += width) {
        const dim_t n = (std::min)(width, outputs - first);
        const af::seq part(static_cast<double>(first), static_cast<double>(first + n - 1));
        const af::array dy = af::lookup(grad(af::span, part), rows, 0);
        const af::array products = dy * af::tile(values, 1, static_cast<unsigned>(n));
        if (count == 1) {
            result(features, part) = products;
        } else {
            af::array unique, sums;
            af::sumByKey(unique, sums, features, products, 0);
            result(unique, part) = sums;
        }
    }
    return af::transpose(result);
}

bool SameCsrView(const LinearSparseCsrBatchView& a, const LinearSparseCsrBatchView& b) {
    return a.rows == b.rows && a.columns == b.columns && a.nnz == b.nnz && a.row_offsets == b.row_offsets &&
           a.column_indices == b.column_indices && a.values == b.values;
}

}  // namespace

LinearLayer::SparseCsrDevice& LinearLayer::SparseCsrFor(const LinearSparseCsrBatchView& input, bool reuse) {
    if (!reuse || !sparse_device_ || !SameCsrView(sparse_device_->view, input)) {
        auto made = std::make_shared<SparseCsrDevice>();
        made->view = input;
        made->matrix = af::sparse(
            static_cast<dim_t>(input.rows),
            static_cast<dim_t>(input.columns),
            static_cast<dim_t>(input.nnz),
            input.values,
            input.row_offsets,
            input.column_indices,
            f32,
            AF_STORAGE_CSR,
            afHost);
        sparse_device_ = std::move(made);
    }
    return *sparse_device_;
}

Tensor LinearLayer::ForwardSparseCsr(
    const LinearSparseCsrBatchView& input) {
    input_cache_ = Tensor();
    ValidateLinearSparseCsrBatchView(input, in_features_);

    try {
        af::array output_gpu;
        if (input.nnz == 0) {
            output_gpu = af::constant(
                0.0f,
                static_cast<dim_t>(input.rows),
                static_cast<dim_t>(out_features_),
                f32);
        } else {
            const af::array& sparse_input = SparseCsrFor(input, false).matrix;
            af::array weight_transposed = af::transpose(
                weight_.GetArrayRowMajor2D().as(af::dtype::f32));
            output_gpu = cyxwiz::DeviceMatMul(
                sparse_input,
                weight_transposed,
                AF_MAT_NONE,
                AF_MAT_NONE);
        }
        if (use_bias_) {
            af::array bias_gpu = af::moddims(
                bias_.GetArray(),
                1,
                static_cast<dim_t>(out_features_)).as(af::dtype::f32);
            output_gpu = output_gpu + af::tile(
                bias_gpu,
                static_cast<unsigned int>(input.rows),
                1);
        }
        output_gpu.eval();
        return Tensor::FromArrayRowMajor2D(output_gpu);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LinearLayer::ForwardSparseCsr failed on the ArrayFire device: ") + e.what());
    }
}

Tensor LinearLayer::ForwardSequence(const Tensor& input) {
    input_cache_ = Tensor();
    const auto& shape = input.Shape();
    if (shape.size() != 3 || shape[2] != in_features_) {
        throw std::runtime_error("LinearLayer::ForwardSequence: input must be [batch, seq, in_features]");
    }
    const size_t positions = shape[0] * shape[1];
    try {
        const af::array x = af::moddims(input.GetSemanticArray().as(af::dtype::f32),
                                        static_cast<dim_t>(positions), static_cast<dim_t>(in_features_));
        const af::array w = weight_.GetArrayRowMajor2D().as(af::dtype::f32);
        af::array y = cyxwiz::DeviceMatMul(x, w, AF_MAT_NONE, AF_MAT_TRANS);
        if (use_bias_) {
            const af::array b = af::moddims(bias_.GetArray(), 1, static_cast<dim_t>(out_features_)).as(af::dtype::f32);
            y = y + af::tile(b, static_cast<unsigned int>(positions), 1);
        }
        y = af::moddims(y, static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1]),
                        static_cast<dim_t>(out_features_));
        y.eval();
        input_cache_ = input;
        return Tensor::FromSemanticArray(y, {shape[0], shape[1], out_features_});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LinearLayer::ForwardSequence failed on the ArrayFire device: ") + e.what());
    }
}

Tensor LinearLayer::BackwardSequence(const Tensor& grad_output) {
    const auto& shape = grad_output.Shape();
    if (shape.size() != 3 || shape[2] != out_features_) {
        throw std::runtime_error("LinearLayer::BackwardSequence: grad must be [batch, seq, out_features]");
    }
    const size_t positions = shape[0] * shape[1];
    if (input_cache_.Shape().size() == 3) {
        try {
            const af::array dy = af::moddims(grad_output.GetSemanticArray().as(af::dtype::f32),
                                             static_cast<dim_t>(positions), static_cast<dim_t>(out_features_));
            const af::array x = af::moddims(input_cache_.GetSemanticArray().as(af::dtype::f32),
                                            static_cast<dim_t>(positions), static_cast<dim_t>(in_features_));
            const af::array w = weight_.GetArrayRowMajor2D().as(af::dtype::f32);
            {
                ScopedProfileSpan span("Linear.sequence_backward.dw");
                af::array dw = cyxwiz::DeviceMatMul(dy, x, AF_MAT_TRANS, AF_MAT_NONE);
                dw.eval();
                weight_grad_ = Tensor::FromArrayRowMajor2D(dw);
            }
            if (use_bias_) {
                ScopedProfileSpan span("Linear.sequence_backward.db");
                af::array db = af::flat(af::sum(dy, 0));
                db.eval();
                bias_grad_ = Tensor(db);
            }
            ScopedProfileSpan span("Linear.sequence_backward.dx");
            af::array dx = af::moddims(cyxwiz::DeviceMatMul(dy, w), static_cast<dim_t>(shape[0]),
                                       static_cast<dim_t>(shape[1]), static_cast<dim_t>(in_features_));
            dx.eval();
            return Tensor::FromSemanticArray(dx, {shape[0], shape[1], in_features_});
        } catch (const af::exception& e) {
            throw std::runtime_error(std::string("LinearLayer::BackwardSequence failed on the ArrayFire device: ") + e.what());
        }
    }
    Tensor flat = Backward(grad_output.Reshape({positions, out_features_}));
    return flat.Reshape({shape[0], shape[1], in_features_});
}

Tensor LinearLayer::Backward(const Tensor& grad_output) {
    const auto& grad_shape = grad_output.Shape();
    const auto& input_shape = input_cache_.Shape();
    const bool is_batched = input_shape.size() == 2;
    if ((!is_batched && input_shape.size() != 1) || grad_shape.size() != input_shape.size() ||
        grad_shape.back() != out_features_ || (is_batched && grad_shape[0] != input_shape[0])) {
        throw std::invalid_argument("LinearLayer::Backward: expected a gradient matching the last forward output");
    }

    try {
        af::array grad_gpu;
        af::array input_gpu;

        if (is_batched) {
            grad_gpu =
                grad_output.GetArrayRowMajor2D().as(af::dtype::f32);
            input_gpu =
                input_cache_.GetArrayRowMajor2D().as(af::dtype::f32);
        } else {
            grad_gpu = af::moddims(
                grad_output.GetArray(),
                1,
                static_cast<dim_t>(out_features_)).as(af::dtype::f32);
            input_gpu = af::moddims(
                input_cache_.GetArray(),
                1,
                static_cast<dim_t>(in_features_)).as(af::dtype::f32);
        }

        af::array weight_gpu =
            weight_.GetArrayRowMajor2D().as(af::dtype::f32);

        const size_t rows = is_batched ? grad_shape[0] : 1;
        const bool use_reduction = UseSmallProduct(rows, in_features_, out_features_);
        // [batch, outputs, 1] * [batch, 1, inputs] -> sum batch.
        af::array weight_grad_gpu = use_reduction
            ? af::moddims(af::sum(BroadcastProduct(grad_gpu, af::moddims(input_gpu, rows, 1, in_features_)), 0),
                          out_features_, in_features_)
            : cyxwiz::DeviceMatMul(grad_gpu, input_gpu, AF_MAT_TRANS, AF_MAT_NONE);
        weight_grad_gpu.eval();
        weight_grad_ = Tensor::FromArrayRowMajor2D(weight_grad_gpu);

        if (use_bias_) {
            af::array bias_grad_gpu = af::flat(af::sum(grad_gpu, 0));
            bias_grad_gpu.eval();
            bias_grad_ = Tensor(bias_grad_gpu);
        }

        // [batch, outputs, 1] * [1, outputs, inputs] -> sum outputs.
        af::array grad_input_gpu = use_reduction
            ? af::moddims(af::sum(BroadcastProduct(grad_gpu, af::moddims(weight_gpu, 1, out_features_, in_features_)), 1),
                          rows, in_features_)
            : cyxwiz::DeviceMatMul(grad_gpu, weight_gpu);
        grad_input_gpu.eval();

        if (is_batched) {
            return Tensor::FromArrayRowMajor2D(grad_input_gpu);
        }

        return Tensor(af::flat(grad_input_gpu));
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LinearLayer::Backward failed on the ArrayFire device: ") + e.what());
    }
}

void LinearLayer::BackwardSparseCsr(
    const LinearSparseCsrBatchView& input,
    const Tensor& grad_output) {
    ValidateLinearSparseCsrBatchView(input, in_features_);
    const auto& grad_shape = grad_output.Shape();
    if (grad_shape != std::vector<size_t>{input.rows, out_features_}) {
        throw std::invalid_argument(
            "LinearLayer sparse CSR grad_output must have shape [" +
            std::to_string(input.rows) + ", " +
            std::to_string(out_features_) + "]");
    }

    try {
        af::array grad_gpu =
            grad_output.GetArrayRowMajor2D().as(af::dtype::f32);
        af::array weight_grad_gpu;
        if (input.nnz == 0) {
            weight_grad_gpu = af::constant(
                0.0f,
                static_cast<dim_t>(out_features_),
                static_cast<dim_t>(in_features_),
                f32);
        } else if (af::getActiveBackend() == AF_BACKEND_CUDA) {
            weight_grad_gpu = CudaSparseWeightGradient(SparseCsrFor(input, true).matrix, grad_gpu);
        } else {
            const af::array& sparse_input = SparseCsrFor(input, true).matrix;
            af::array feature_by_output = cyxwiz::DeviceMatMul(
                sparse_input,
                grad_gpu,
                AF_MAT_TRANS,
                AF_MAT_NONE);
            weight_grad_gpu = af::transpose(feature_by_output);
        }
        weight_grad_gpu.eval();
        weight_grad_ = Tensor::FromArrayRowMajor2D(weight_grad_gpu);

        if (use_bias_) {
            af::array bias_grad_gpu = af::flat(af::sum(grad_gpu, 0));
            bias_grad_gpu.eval();
            bias_grad_ = Tensor(bias_grad_gpu);
        }
        sparse_device_.reset();  // the batch is done with
        return;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LinearLayer::BackwardSparseCsr failed on the ArrayFire device: ") + e.what());
    }
}

std::map<std::string, Tensor> LinearLayer::GetParameters() {
    std::map<std::string, Tensor> params;
    params["weight"] = weight_;
    if (use_bias_) {
        params["bias"] = bias_;
    }
    return params;
}

void LinearLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    auto weight_it = params.find("weight");
    if (weight_it != params.end()) {
        // Reshaping by element count alone would silently accept a transposed checkpoint.
        const auto& shape = weight_it->second.Shape();
        if (shape.size() != 2 || shape[0] != out_features_ || shape[1] != in_features_)
            throw std::invalid_argument("LinearLayer::SetParameters: weight must be [out_features, in_features]");
        weight_ = weight_it->second.Clone();
    }

    if (use_bias_) {
        auto bias_it = params.find("bias");
        if (bias_it != params.end()) {
            bias_ = bias_it->second.Clone();
        }
    }
}

std::map<std::string, Tensor> LinearLayer::GetGradients() {
    // Before the first backward the public gradients are zeros. Create
    // those only on request. All backward routes replace the full tensors.
    std::map<std::string, Tensor> grads;
    grads["weight"] = weight_grad_.Shape().empty()
        ? Tensor({out_features_, in_features_}, DataType::Float32) : weight_grad_;
    if (use_bias_) {
        grads["bias"] = bias_grad_.Shape().empty()
            ? Tensor({out_features_}, DataType::Float32) : bias_grad_;
    }
    return grads;
}

void LinearLayer::SetGradients(Tensor weight_grad, Tensor bias_grad) {
    if (weight_grad.Shape() != std::vector<size_t>{out_features_, in_features_} ||
        (use_bias_ && bias_grad.Shape() != std::vector<size_t>{out_features_})) {
        throw std::invalid_argument("LinearLayer::SetGradients: the gradients do not have the layer's shapes");
    }
    weight_grad_ = std::move(weight_grad);
    if (use_bias_) bias_grad_ = std::move(bias_grad);
}

Tensor OrthogonalWeights(size_t rows, size_t cols, float gain) {
    if (rows == 0 || cols == 0) throw std::invalid_argument("OrthogonalWeights: rows and cols must be at least 1");
    try {
        const bool wide = rows < cols;
        const dim_t m = static_cast<dim_t>(wide ? cols : rows);
        const dim_t k = static_cast<dim_t>(wide ? rows : cols);
        const af::array a = cyxwiz::DeviceNormal(af::dim4(m, k), f32);  // the same on every device
        af::array q, r, tau;
        af::qr(q, r, tau, a);
        const af::seq first_k(static_cast<double>(k));
        const af::array top = r(first_k, first_k);
        const af::array diagonal = k == 1 ? top : af::diag(top);  // af::diag refuses a 1 x 1 matrix
        const af::array signs = af::sign(diagonal) * -2.0f + 1.0f;  // af::sign is 1 for negatives
        af::array w = q(af::span, first_k) * af::tile(af::transpose(signs), static_cast<unsigned>(m)) * gain;
        if (wide) w = af::transpose(w);
        w.eval();
        return Tensor::FromArrayRowMajor2D(w);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("OrthogonalWeights failed on the ArrayFire device: ") + e.what());
    }
}

} // namespace cyxwiz
