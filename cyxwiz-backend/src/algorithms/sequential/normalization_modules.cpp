#include <cyxwiz/sequential.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <arrayfire.h>

#include "../arrayfire_eval.h"

namespace cyxwiz {
// ============================================================================
// BatchNormModule Implementation (BatchNorm1D for MLPs)
// ============================================================================

BatchNormModule::BatchNormModule(size_t num_features, float eps, float momentum)
    : num_features_(num_features)
    , eps_(eps)
    , momentum_(momentum)
{
    if (num_features_ == 0) {
        throw std::invalid_argument(
            "BatchNormModule: num_features must be positive");
    }
    if (!std::isfinite(eps_) || eps_ <= 0.0f) {
        throw std::invalid_argument(
            "BatchNormModule: eps must be a finite number > 0");
    }
    if (!std::isfinite(momentum_) || momentum_ < 0.0f || momentum_ > 1.0f) {
        throw std::invalid_argument(
            "BatchNormModule: momentum must be a finite number in [0, 1]");
    }

    gamma_ = Tensor::Ones({num_features});
    beta_ = Tensor::Zeros({num_features});
    running_mean_ = Tensor::Zeros({num_features});
    running_var_ = Tensor::Ones({num_features});
    grad_gamma_ = Tensor::Zeros({num_features});
    grad_beta_ = Tensor::Zeros({num_features});

    spdlog::debug("BatchNormModule({}) initialized", num_features);
}

namespace {

// A [features] vector as a [1, features] row of the semantic [batch, features] view.
af::array FeatureRow(const Tensor& vector) {
    const af::array values = vector.GetSemanticArray();
    return af::moddims(values, 1, values.elements());
}

// The statistics and their gradients are accumulated in float64 where the
// device has it (ORA-16): float32 sums of a batch whose variance is near eps
// lose the digits the input gradient is made of. Results return as float32.
af::dtype StatisticsType() {
    return af::isDoubleAvailable(af::getDevice()) ? f64 : f32;
}

}  // namespace

// Per-feature statistics over the batch, on the semantic (row-major)
// [batch, features] view, matching PyTorch BatchNorm1d.
Tensor BatchNormModule::Forward(const Tensor& input) {
    // A failed forward must not let backward reuse another batch's statistics.
    normalized_ = Tensor();
    std_inv_ = Tensor();
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 2 ||
        shape[0] == 0 || shape[1] != num_features_ ||
        shape[0] > (std::numeric_limits<unsigned>::max)() ||
        shape[1] > (std::numeric_limits<unsigned>::max)()) {
        throw std::invalid_argument(
            "BatchNormModule: input must be non-empty Float32 [batch, num_features]");
    }
    try {
        const size_t batch_size = shape[0];
        const af::dtype wide = StatisticsType();
        const af::array x = input.GetSemanticArray().as(wide);
        const af::dim4 down(static_cast<dim_t>(batch_size));
        af::array mean, var;
        if (is_training_) {
            // Reuse backward's column-sum kernel on devices that can widen
            // Float32. Keep the native mean where a Float32 sum could overflow.
            const auto column_mean = [wide, batch_size](const af::array& values) {
                return wide == f64 ? af::sum(values, 0) / static_cast<double>(batch_size)
                                   : af::mean(values, 0);
            };
            mean = column_mean(x);
            const af::array centered = x - af::tile(mean, down);
            var = column_mean(centered * centered);
        } else {
            mean = FeatureRow(running_mean_).as(wide);
            var = FeatureRow(running_var_).as(wide);
        }
        const af::array inverse_wide = 1.0 / af::sqrt(var + static_cast<double>(eps_));
        const af::array normalized_wide = (x - af::tile(mean, down)) * af::tile(inverse_wide, down);
        const af::array y = (normalized_wide * af::tile(FeatureRow(gamma_).as(wide), down) +
                             af::tile(FeatureRow(beta_).as(wide), down)).as(f32);
        const af::array normalized = normalized_wide.as(f32);
        const af::array inverse = inverse_wide.as(f32);
        EvalArrays(y, normalized);
        // Publish state only once every device result exists.
        if (is_training_) {
            // PyTorch keeps the unbiased batch variance in the running estimate
            // (normalisation itself uses the biased one).
            const float unbiased = batch_size > 1
                ? static_cast<float>(batch_size) / static_cast<float>(batch_size - 1) : 1.0f;
            const std::vector<size_t> feature_shape{num_features_};
            const af::array next_mean = af::flat((1.0f - momentum_) * FeatureRow(running_mean_) + momentum_ * mean.as(f32));
            const af::array next_var =
                af::flat((1.0f - momentum_) * FeatureRow(running_var_) + momentum_ * unbiased * var.as(f32));
            // Evaluated here: left lazy, each estimate is an expression over
            // the previous one, a kernel that grows every batch (slower, then
            // over a GPU's kernel parameter limit).
            EvalArrays(next_mean, next_var);
            running_mean_ = Tensor::FromSemanticArray(next_mean, feature_shape);
            running_var_ = Tensor::FromSemanticArray(next_var, feature_shape);
        }
        // Kept in eval too: a gradient through the evaluated model (saliency)
        // goes back through the running statistics.
        Tensor output = Tensor::FromSemanticArray(y, shape);
        std_inv_ = Tensor::FromSemanticArray(af::flat(inverse), std::vector<size_t>{num_features_});
        normalized_ = Tensor::FromSemanticArray(normalized, shape);
        forward_training_ = is_training_;
        return output;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("BatchNormModule::Forward failed on the ArrayFire device: ") + e.what());
    }
}

Tensor BatchNormModule::Backward(const Tensor& grad_output) {
    const auto& shape = grad_output.Shape();
    if (shape.size() != 2 || shape != normalized_.Shape() || grad_output.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("BatchNormModule: backward requires a matching forward pass");
    }
    try {
        const af::dtype wide = StatisticsType();
        const af::array dy = grad_output.GetSemanticArray().as(wide);
        const af::array normalized = normalized_.GetSemanticArray().as(wide);
        const af::dim4 down(static_cast<dim_t>(shape[0]));
        const double count = static_cast<double>(shape[0]);
        // Gamma and the inverse deviation are constant down each column.
        // Reuse both parameter reductions for dX before narrowing to Float32.
        const af::array sum_dy = af::sum(dy, 0);
        const af::array sum_dy_norm = af::sum(dy * normalized, 0);
        const af::array scale = FeatureRow(gamma_).as(wide) * FeatureRow(std_inv_).as(wide);
        // Evaluation uses fixed statistics, even if the mode has since changed.
        const af::array dx = (forward_training_
            ? af::tile(scale / count, down) *
                  (count * dy - af::tile(sum_dy, down) - normalized * af::tile(sum_dy_norm, down))
            : dy * af::tile(scale, down)).as(f32);
        const af::array grad_gamma = af::flat(sum_dy_norm).as(f32);
        const af::array grad_beta = af::flat(sum_dy).as(f32);
        dx.eval();
        EvalArrays(grad_gamma, grad_beta);
        const std::vector<size_t> feature_shape{num_features_};
        grad_gamma_ = Tensor::FromSemanticArray(grad_gamma, feature_shape);
        grad_beta_ = Tensor::FromSemanticArray(grad_beta, feature_shape);
        return Tensor::FromSemanticArray(dx, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("BatchNormModule::Backward failed on the ArrayFire device: ") + e.what());
    }
}

std::map<std::string, Tensor> BatchNormModule::GetParameters() {
    return {
        {"gamma", gamma_},
        {"beta", beta_},
        {"running_mean", running_mean_},
        {"running_var", running_var_}
    };
}

void BatchNormModule::SetParameters(const std::map<std::string, Tensor>& params) {
    bool replacing = false;
    for (const auto& [name, value] : params) {
        if (name != "gamma" && name != "beta" && name != "running_mean" && name != "running_var") continue;
        if (value.GetDataType() != DataType::Float32 || value.Shape().size() != 1 ||
            value.Shape()[0] != num_features_) {
            throw std::invalid_argument("BatchNormModule: " + name + " must be Float32 [num_features]");
        }
        replacing = true;
    }
    if (!replacing) return;
    normalized_ = Tensor();
    std_inv_ = Tensor();
    if (params.count("gamma")) gamma_ = params.at("gamma");
    if (params.count("beta")) beta_ = params.at("beta");
    if (params.count("running_mean")) running_mean_ = params.at("running_mean");
    if (params.count("running_var")) running_var_ = params.at("running_var");
}

std::map<std::string, Tensor> BatchNormModule::GetGradients() {
    return {
        {"gamma", grad_gamma_},
        {"beta", grad_beta_}
    };
}

void BatchNormModule::ReleaseGradients() { grad_gamma_ = grad_beta_ = Tensor(); }

std::string BatchNormModule::GetName() const {
    return "BatchNorm(" + std::to_string(num_features_) + ")";
}

// ============================================================================
// LayerNormModule Implementation
// ============================================================================

LayerNormModule::LayerNormModule(const std::vector<int>& normalized_shape,
                                 float eps,
                                 bool elementwise_affine)
    : layer_(std::make_unique<LayerNormLayer>(normalized_shape,
                                              eps,
                                              elementwise_affine))
    , normalized_shape_(normalized_shape)
    , eps_(eps)
    , elementwise_affine_(elementwise_affine) {
    spdlog::debug("LayerNormModule initialized");
}

Tensor LayerNormModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor LayerNormModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::map<std::string, Tensor> LayerNormModule::GetParameters() {
    if (!elementwise_affine_) {
        return {};
    }
    auto params = layer_->GetParameters();
    params.erase("grad_gamma");
    params.erase("grad_beta");
    return params;
}

void LayerNormModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> LayerNormModule::GetGradients() {
    if (!elementwise_affine_) {
        return {};
    }
    auto params = layer_->GetParameters();
    std::map<std::string, Tensor> grads;
    if (params.count("grad_gamma")) {
        grads["gamma"] = params.at("grad_gamma");
    }
    if (params.count("grad_beta")) {
        grads["beta"] = params.at("grad_beta");
    }
    return grads;
}

void LayerNormModule::ReleaseGradients() { layer_->ReleaseGradients(); }

std::string LayerNormModule::GetName() const {
    std::string shape = "[";
    for (size_t i = 0; i < normalized_shape_.size(); ++i) {
        if (i > 0) {
            shape += ",";
        }
        shape += std::to_string(normalized_shape_[i]);
    }
    shape += "]";
    return "LayerNorm(" + shape + ")";
}

// ============================================================================
// RMSNormModule Implementation
// ============================================================================

RMSNormModule::RMSNormModule(const std::vector<int>& normalized_shape,
                             float eps,
                             bool elementwise_affine)
    : normalized_shape_(normalized_shape)
    , elementwise_affine_(elementwise_affine) {
    if (normalized_shape_.empty()) {
        throw std::invalid_argument("RMSNorm requires a non-empty normalized shape");
    }
    size_t size = 1;
    for (const int dimension : normalized_shape_) {
        if (dimension <= 0) {
            throw std::invalid_argument("RMSNorm normalized dimensions must be positive");
        }
        size *= static_cast<size_t>(dimension);
        if (size > static_cast<size_t>((std::numeric_limits<int>::max)())) {
            throw std::overflow_error("RMSNorm normalized shape overflow");
        }
    }
    normalized_size_ = size;
    layer_ = std::make_unique<RMSNormLayer>(static_cast<int>(size), eps, elementwise_affine);
}

std::vector<size_t> RMSNormModule::RowsShape(const Tensor& tensor, const char* pass) const {
    const auto& shape = tensor.Shape();
    const size_t rank = normalized_shape_.size();
    bool matches = shape.size() >= rank && tensor.NumElements() > 0;
    for (size_t i = 0; matches && i < rank; ++i) {
        matches = shape[shape.size() - rank + i] == static_cast<size_t>(normalized_shape_[i]);
    }
    if (!matches) {
        throw std::runtime_error(std::string("RMSNorm ") + pass +
                                 " expects the last dimensions to equal the normalized shape");
    }
    return {tensor.NumElements() / normalized_size_, normalized_size_};
}

Tensor RMSNormModule::Forward(const Tensor& input) {
    const auto rows = RowsShape(input, "forward");
    return layer_->Forward(input.Reshape(rows)).Reshape(input.Shape());
}

Tensor RMSNormModule::Backward(const Tensor& grad_output) {
    const auto rows = RowsShape(grad_output, "backward");
    return layer_->Backward(grad_output.Reshape(rows)).Reshape(grad_output.Shape());
}

std::map<std::string, Tensor> RMSNormModule::GetParameters() {
    auto params = layer_->GetParameters();
    params.erase("grad_gamma");
    return params;
}

void RMSNormModule::SetParameters(const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> RMSNormModule::GetGradients() {
    const auto params = layer_->GetParameters();
    const auto found = params.find("grad_gamma");
    if (found == params.end()) return {};
    return {{"gamma", found->second}};
}

void RMSNormModule::ReleaseGradients() { layer_->ReleaseGradients(); }

std::string RMSNormModule::GetName() const {
    std::string shape;
    for (const int dimension : normalized_shape_) {
        shape += (shape.empty() ? "" : ",") + std::to_string(dimension);
    }
    return "RMSNorm([" + shape + "])";
}

} // namespace cyxwiz
