#pragma once

#include "cyxwiz/sequential.h"
#include <arrayfire.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pycyxwiz_bindings {

using BatchLengths = std::optional<std::vector<int32_t>>;

inline void ValidateLengths(size_t rows, size_t steps, const std::vector<int32_t>& lengths) {
    if (!rows || lengths.size() != rows || steps > std::numeric_limits<int32_t>::max() / rows)
        throw std::invalid_argument("Expected one length per row and an indexable batch of steps");
    for (int32_t n : lengths) {
        if (n <= 0 || static_cast<size_t>(n) > steps)
            throw std::invalid_argument("Each sequence length must be between 1 and the number of steps");
    }
}

inline cyxwiz::Tensor MaskTokenTargets(const cyxwiz::Tensor& targets, const std::vector<int32_t>& lengths,
                                       int32_t ignore) {
    const auto& shape = targets.Shape();
    if (shape.size() != 2 || targets.GetDataType() != cyxwiz::DataType::Int32)
        throw std::invalid_argument("Token targets must be Int32 [batch, steps]");
    ValidateLengths(shape[0], shape[1], lengths);
    const cyxwiz::SequenceLengths batch(
        cyxwiz::Tensor({shape[0]}, lengths.data(), cyxwiz::DataType::Int32), shape[1]);
    const auto ids = targets.GetSemanticArray();
    return cyxwiz::Tensor::FromSemanticArray(af::select(batch.Valid().GetSemanticArray() != 0,
        ids, af::constant(ignore, ids.dims(), s32)), shape);
}

// Share one batch mask across all readers. A failed forward must not leave
// unvisited modules holding lengths for an unrelated batch.
inline cyxwiz::Tensor SequenceForward(cyxwiz::SequentialModel& model, const cyxwiz::Tensor& input,
                                      const BatchLengths& lengths) {
    if (!lengths) return model.Forward(input);
    const auto& shape = input.Shape();
    if (shape.size() != 3)
        throw std::invalid_argument("lengths requires [batch, steps, features]");
    ValidateLengths(shape[0], shape[1], *lengths);
    std::vector<cyxwiz::SequenceLengthReader*> readers;
    for (size_t i = 0; i < model.Size(); ++i) {
        if (auto* reader = dynamic_cast<cyxwiz::SequenceLengthReader*>(model.GetModule(i))) readers.push_back(reader);
    }
    if (readers.empty()) throw std::invalid_argument("No module in this model reads sequence lengths");
    auto batch = std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({lengths->size()}, lengths->data(), cyxwiz::DataType::Int32), shape[1]);
    try {
        for (auto* reader : readers) reader->SetSequenceLengths(batch);
        return model.Forward(input);
    } catch (...) {
        for (auto* reader : readers) reader->SetSequenceLengths(nullptr);
        throw;
    }
}

inline void BindSequenceModules(pybind11::class_<cyxwiz::SequentialModel>& model) {
    namespace py = pybind11;
    using cyxwiz::SequentialModel;
    model.def("add_index_select", [](SequentialModel& self, int dim, std::vector<int> indices) {
        if (indices.empty() || indices.size() > (std::numeric_limits<int>::max)())
            throw std::invalid_argument("Index selection requires a nonempty, indexable list of indices");
        self.Add<cyxwiz::TensorShapeModule>(cyxwiz::TensorShapeOp::IndexSelect,
                                           std::vector<size_t>{}, dim, std::move(indices));
    }, py::arg("dim"), py::arg("indices"),
       "Select indices on a sample axis (0 is steps in [batch, steps, features]). Negative axes and "
       "indices count from the end. Backward sums gradients for repeated indices.");
    model.def("add_reshape", [](SequentialModel& self, std::vector<size_t> sample_shape) {
        if (sample_shape.empty())
            throw std::invalid_argument("Reshape requires a sample shape without the batch axis");
        size_t count = 1;
        for (size_t extent : sample_shape) {
            if (!extent || extent > (std::numeric_limits<int>::max)() / count)
                throw std::invalid_argument("Reshape requires positive dimensions and an indexable sample");
            count *= extent;
        }
        self.Add<cyxwiz::ReshapeModule>(std::move(sample_shape));
    }, py::arg("sample_shape"),
       "Reshape each sample to positive dimensions while preserving the batch, including a batch of one.");
    model.def("add_time_distributed", [](SequentialModel& self, size_t width, size_t units, bool bias) {
        if (!width || !units || width > std::numeric_limits<int32_t>::max() / units)
            throw std::invalid_argument("Invalid Time Distributed dimensions");
        self.Add<cyxwiz::TimeDistributedDenseModule>(width, units, bias);
    }, py::arg("in_features"), py::arg("out_features"), py::arg("use_bias") = true,
       "Apply the same Dense layer to every step of [batch, steps, features]");
    model.def("add_lstm", [](SequentialModel& self, size_t width, size_t hidden, size_t layers, bool bidi,
                             bool sequences, float dropout) {
        self.Add<cyxwiz::LSTMModule>(width, hidden, layers, bidi, sequences, dropout);
    }, py::arg("input_size"), py::arg("hidden_size"), py::arg("num_layers") = 1, py::arg("bidirectional") = false,
       py::arg("return_sequences") = false, py::arg("dropout") = 0.0f, "Add a batch-first LSTM");
    model.def("add_gru", [](SequentialModel& self, size_t width, size_t hidden, size_t layers, bool bidi,
                            bool sequences, float dropout) {
        self.Add<cyxwiz::GRUModule>(width, hidden, layers, bidi, sequences, dropout);
    }, py::arg("input_size"), py::arg("hidden_size"), py::arg("num_layers") = 1, py::arg("bidirectional") = false,
       py::arg("return_sequences") = false, py::arg("dropout") = 0.0f, "Add a batch-first GRU");
    model.def("add_rnn", [](SequentialModel& self, size_t width, size_t hidden, size_t layers, bool bidi,
                            bool sequences, float dropout, const std::string& activation) {
        self.Add<cyxwiz::RNNModule>(width, hidden, layers, sequences, activation, bidi, dropout);
    }, py::arg("input_size"), py::arg("hidden_size"), py::arg("num_layers") = 1, py::arg("bidirectional") = false,
       py::arg("return_sequences") = false, py::arg("dropout") = 0.0f, py::arg("nonlinearity") = "tanh",
       "Add a batch-first RNN with tanh or relu");
    model.def("add_attentive_pool", [](SequentialModel& self, size_t channels, size_t attention, bool context) {
        self.Add<cyxwiz::AttentivePoolModule>(channels, attention, context);
    }, py::arg("channels"), py::arg("attention_size") = 128, py::arg("context") = true,
       "Pool [batch, steps, channels] into weighted means and standard deviations");
    model.def("add_cosine_dense", [](SequentialModel& self, size_t width, size_t classes, float scale) {
        self.Add<cyxwiz::CosineDenseModule>(width, classes, scale);
    }, py::arg("in_features"), py::arg("classes"), py::arg("scale") = 30.0f,
       "Add a classifier returning scaled cosine scores");
}

}  // namespace pycyxwiz_bindings
