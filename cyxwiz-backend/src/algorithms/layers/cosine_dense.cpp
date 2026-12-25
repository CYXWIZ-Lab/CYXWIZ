#include "cyxwiz/layers/linear.h"

#include "../arrayfire_matmul.h"
#include "layer_arrayfire_utils.h"

#include <arrayfire.h>

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {
namespace {

[[noreturn]] void ThrowCosineDenseDeviceError(const char* operation, const af::exception& error) {
    throw std::runtime_error(std::string(operation) + " failed on the ArrayFire device: " + error.what());
}

// The rows of a matrix divided by their lengths (or by the floor).
struct UnitRows {
    af::array rows;    // [M,D]
    af::array length;  // [M,1], not floored

    explicit UnitRows(const af::array& matrix) {
        length = af::sqrt(af::sum(matrix * matrix, 1));
        rows = matrix / Wide((af::max)(length, static_cast<double>(CosineDenseLayer::kNormFloor)), matrix.dims(1));
        rows.eval();
    }

    // The gradient of the matrix from the gradient of `rows`: across the row
    // only (a longer row gives the same unit row), divided by the length; below
    // the floor the division is by a constant.
    af::array Through(const af::array& to_rows) const {
        const dim_t width = rows.dims(1);
        const af::array along = Wide(af::sum(rows * to_rows, 1), width);
        const double floor = static_cast<double>(CosineDenseLayer::kNormFloor);
        return af::select(Wide(length >= floor, width), to_rows - rows * along, to_rows) /
               Wide((af::max)(length, floor), width);
    }

private:
    static af::array Wide(const af::array& column, dim_t width) {
        return af::tile(column, 1, static_cast<unsigned>(width));
    }
};

// [batch, width] or [batch, steps, width] as rows [batch * steps, width].
af::array AsRows(const Tensor& tensor, size_t width) {
    const af::array array = TensorToAf(tensor);
    return af::moddims(array, array.elements() / static_cast<dim_t>(width), static_cast<dim_t>(width));
}

bool EndsIn(const Tensor& tensor, size_t width) {
    const auto& shape = tensor.Shape();
    return tensor.GetDataType() == DataType::Float32 && (shape.size() == 2 || shape.size() == 3) &&
           tensor.NumElements() > 0 && shape.back() == width;
}

}  // namespace

CosineDenseLayer::CosineDenseLayer(size_t in_features, size_t classes, float scale)
    : in_features_(in_features), classes_(classes), scale_(scale) {
    if (in_features == 0) throw std::invalid_argument("CosineDense in_features must be at least 1");
    if (classes == 0) throw std::invalid_argument("CosineDense classes must be at least 1");
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        throw std::invalid_argument("CosineDense scale must be a finite value above 0");
    }
    weight_ = LinearLayer(in_features, classes, false).GetParameters().at("weight");
    weight_grad_ = Tensor({classes, in_features}, DataType::Float32);
}

std::string CosineDenseLayer::GetName() const {
    std::ostringstream name;
    name << "CosineDense(" << in_features_ << " -> " << classes_ << ", scale=" << scale_ << ")";
    return name.str();
}

Tensor CosineDenseLayer::Forward(const Tensor& input) {
    if (!EndsIn(input, in_features_)) {
        throw std::invalid_argument("CosineDense expects a Float32 [batch, " + std::to_string(in_features_) +
                                    "] or [batch, steps, " + std::to_string(in_features_) + "] input");
    }
    std::vector<size_t> shape = input.Shape();
    shape.back() = classes_;
    try {
        const UnitRows x(AsRows(input, in_features_));
        const UnitRows w(TensorToAf(weight_));
        af::array output = scale_ * DeviceMatMulNT(x.rows, w.rows);
        if (shape.size() == 3) {
            output = af::moddims(output, static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1]),
                                 static_cast<dim_t>(shape[2]));
        }
        output.eval();
        cached_input_ = input;
        return Tensor::FromSemanticArray(output, shape);
    } catch (const af::exception& e) {
        ThrowCosineDenseDeviceError("CosineDenseLayer::Forward", e);
    }
}

Tensor CosineDenseLayer::Backward(const Tensor& grad_output) {
    const std::vector<size_t>& input_shape = cached_input_.Shape();
    if (input_shape.size() < 2) {
        throw std::logic_error("CosineDenseLayer::Backward requires a successful Forward call");
    }
    std::vector<size_t> shape = input_shape;
    shape.back() = classes_;
    if (!EndsIn(grad_output, classes_) || grad_output.Shape() != shape) {
        throw std::invalid_argument("CosineDense backward needs a Float32 gradient of its output's shape");
    }
    try {
        const af::array g = scale_ * AsRows(grad_output, classes_);
        const UnitRows x(AsRows(cached_input_, in_features_));
        const UnitRows w(TensorToAf(weight_));
        af::array weight_grad = w.Through(DeviceMatMulTN(g, x.rows));
        weight_grad.eval();
        af::array grad_input = x.Through(DeviceMatMul(g, w.rows));
        if (input_shape.size() == 3) {
            grad_input = af::moddims(grad_input, static_cast<dim_t>(input_shape[0]),
                                     static_cast<dim_t>(input_shape[1]), static_cast<dim_t>(input_shape[2]));
        }
        grad_input.eval();
        weight_grad_ = Tensor::FromSemanticArray(weight_grad, weight_.Shape());
        return Tensor::FromSemanticArray(grad_input, input_shape);
    } catch (const af::exception& e) {
        ThrowCosineDenseDeviceError("CosineDenseLayer::Backward", e);
    }
}

void CosineDenseLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    const auto found = params.find("weight");
    if (found == params.end()) return;
    if (found->second.Shape() != weight_.Shape() || found->second.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("CosineDense: weight must be Float32 [" + std::to_string(classes_) + ", " +
                                    std::to_string(in_features_) + "]");
    }
    weight_ = found->second.Clone();
}

}  // namespace cyxwiz
