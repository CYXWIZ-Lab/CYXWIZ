// model_tensors.h - what a request gives a served model, checked against what the model takes
#pragma once

#include "model_loader.h"

#include <optional>
#include <string>

namespace cyxwiz::servernode {

// The type a specification names; empty: none that a Tensor can hold
std::optional<cyxwiz::DataType> TypeNamed(const std::string& name);

// Why the model cannot take an input of this shape; empty: it can
std::string ShapeProblem(const TensorSpec& spec, const std::vector<int64_t>& shape, size_t most_rows);

// The same numbers as `type`
cyxwiz::Tensor InType(const cyxwiz::Tensor& tensor, cyxwiz::DataType type);

// Its shape with 1 for each open size
std::vector<size_t> ExampleShape(const TensorSpec& spec);

// The smallest request, made up of the example value alone
cyxwiz::Tensor ExampleOf(const TensorSpec& spec);

// The values of a tensor as float32, whatever numbers it holds
std::vector<float> AsFloats(const cyxwiz::Tensor& tensor);

}  // namespace cyxwiz::servernode
