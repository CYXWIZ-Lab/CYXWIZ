#include "model_tensors.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace cyxwiz::servernode {

namespace {

std::string InWords(const std::vector<int64_t>& shape) {
    std::string words = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        words += (i ? ", " : "") + (shape[i] < 0 ? std::string("any") : std::to_string(shape[i]));
    }
    return words + "]";
}

template <class From, class To>
std::vector<To> Converted(const cyxwiz::Tensor& tensor) {
    const auto* values = tensor.ReadData<From>();
    std::vector<To> converted(tensor.NumElements());
    std::transform(values, values + converted.size(), converted.begin(), [](From value) { return static_cast<To>(value); });
    return converted;
}

template <class To>
std::vector<To> ValuesAs(const cyxwiz::Tensor& tensor) {
    switch (tensor.GetDataType()) {
        case cyxwiz::DataType::Float32: return Converted<float, To>(tensor);
        case cyxwiz::DataType::Float64: return Converted<double, To>(tensor);
        case cyxwiz::DataType::Int32: return Converted<int32_t, To>(tensor);
        case cyxwiz::DataType::Int64: return Converted<int64_t, To>(tensor);
        default: throw std::invalid_argument("The numbers are of a type that the node cannot convert.");
    }
}

}  // namespace

std::optional<cyxwiz::DataType> TypeNamed(const std::string& name) {
    if (name == "float32") return cyxwiz::DataType::Float32;
    if (name == "float64") return cyxwiz::DataType::Float64;
    if (name == "int32") return cyxwiz::DataType::Int32;
    if (name == "int64") return cyxwiz::DataType::Int64;
    return std::nullopt;
}

std::string ShapeProblem(const TensorSpec& spec, const std::vector<int64_t>& shape, size_t most_rows) {
    bool fits = shape.size() == spec.shape.size();
    for (size_t i = 0; fits && i < shape.size(); ++i) {
        fits = shape[i] > 0 && (spec.shape[i] < 0 || shape[i] == spec.shape[i]);
    }
    if (!fits) return "The model takes the shape " + InWords(spec.shape) + ", and the request has " + InWords(shape) + ".";
    if (shape.empty() || spec.shape[0] >= 0 || static_cast<size_t>(shape[0]) <= most_rows) return {};
    return "The model takes up to " + std::to_string(most_rows) + " rows at once, and the request has " +
           std::to_string(shape[0]) + ". Ask it in parts.";
}

cyxwiz::Tensor InType(const cyxwiz::Tensor& tensor, cyxwiz::DataType type) {
    if (tensor.GetDataType() == type) return tensor;
    const auto make = [&](const auto& values) { return cyxwiz::Tensor(tensor.Shape(), values.data(), type); };
    switch (type) {
        case cyxwiz::DataType::Float64: return make(ValuesAs<double>(tensor));
        case cyxwiz::DataType::Int32: return make(ValuesAs<int32_t>(tensor));
        case cyxwiz::DataType::Int64: return make(ValuesAs<int64_t>(tensor));
        default: return make(ValuesAs<float>(tensor));
    }
}

std::vector<size_t> ExampleShape(const TensorSpec& spec) {
    std::vector<size_t> shape;
    for (const auto dim : spec.shape) shape.push_back(dim > 0 ? static_cast<size_t>(dim) : 1);
    return shape;
}

cyxwiz::Tensor ExampleOf(const TensorSpec& spec) {
    const auto shape = ExampleShape(spec);
    const auto elements = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
    const std::vector<float> values(elements, static_cast<float>(spec.example));
    const cyxwiz::Tensor example(shape, values.data(), cyxwiz::DataType::Float32);
    return InType(example, TypeNamed(spec.dtype).value_or(cyxwiz::DataType::Float32));
}

std::vector<float> AsFloats(const cyxwiz::Tensor& tensor) { return ValuesAs<float>(tensor); }

}  // namespace cyxwiz::servernode
