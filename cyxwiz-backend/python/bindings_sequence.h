#pragma once

#include "cyxwiz/sequential.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace pycyxwiz_bindings {

using BatchLengths = std::optional<std::vector<int32_t>>;

// Share one batch mask across all readers. A failed forward must not leave
// unvisited modules holding lengths for an unrelated batch.
inline cyxwiz::Tensor SequenceForward(cyxwiz::SequentialModel& model, const cyxwiz::Tensor& input,
                                      const BatchLengths& lengths) {
    if (!lengths) return model.Forward(input);
    const auto& shape = input.Shape();
    if (shape.size() != 3 || lengths->empty() || lengths->size() != shape[0] ||
        shape[1] > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("lengths requires one length per row of [batch, steps, features]");
    }
    for (int32_t n : *lengths) {
        if (n <= 0 || static_cast<size_t>(n) > shape[1])
            throw std::invalid_argument("Each sequence length must be between 1 and the number of steps");
    }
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
