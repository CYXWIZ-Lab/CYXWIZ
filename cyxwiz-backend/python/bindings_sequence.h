#pragma once

#include "cyxwiz/sequential.h"
#include "cyxwiz/token_prefix_lengths.h"
#include <arrayfire.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace pycyxwiz_bindings {

// Only token_lengths creates device counts. Exposing arbitrary mutable
// tensors here would allow unchecked out-of-range indices into readers.
struct TokenLengths {
    std::shared_ptr<const cyxwiz::SequenceLengths> batch;
};
using LengthInput = std::variant<TokenLengths, std::vector<int32_t>>;
using BatchLengths = std::optional<LengthInput>;

// Convert after invalidating the saved forward. Explicitly require Python's
// integer index protocol: pybind's arithmetic fallback can truncate NumPy
// floating-point scalars through __int__.
inline BatchLengths ReadLengths(const pybind11::object& lengths) {
    namespace py = pybind11;
    if (lengths.is_none()) return std::nullopt;
    if (py::isinstance<TokenLengths>(lengths)) return LengthInput{lengths.cast<TokenLengths>()};
    if (!py::isinstance<py::sequence>(lengths) || py::isinstance<py::bytes>(lengths))
        throw std::invalid_argument("Expected token_lengths or one Int32 length per row");
    std::vector<int32_t> counts;
    for (py::handle count : lengths) {
        if (PyBool_Check(count.ptr()) || !PyIndex_Check(count.ptr()))
            throw std::invalid_argument("Expected one Int32 length per row");
        const auto n = PyLong_AsLongLong(count.ptr());
        if (n == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            throw std::invalid_argument("Expected one Int32 length per row");
        }
        if (n < 1 || n > (std::numeric_limits<int32_t>::max)())
            throw std::invalid_argument("An Int32 length must be between 1 and the number of steps");
        counts.push_back(static_cast<int32_t>(n));
    }
    return LengthInput{std::move(counts)};
}

inline void ValidateLengths(size_t rows, size_t steps, const std::vector<int32_t>& lengths) {
    if (!rows || lengths.size() != rows || steps > std::numeric_limits<int32_t>::max() / rows)
        throw std::invalid_argument("Expected one length per row and an indexable batch of steps");
    for (int32_t n : lengths) {
        if (n <= 0 || static_cast<size_t>(n) > steps)
            throw std::invalid_argument("Each sequence length must be between 1 and the number of steps");
    }
}

inline std::shared_ptr<const cyxwiz::SequenceLengths> ResolveLengths(
    size_t rows, size_t steps, const LengthInput& lengths) {
    if (const auto* token = std::get_if<TokenLengths>(&lengths)) {
        if (rows != token->batch->Batch() || steps != token->batch->MaxLength())
            throw std::invalid_argument("Token lengths must match the batch and step dimensions");
        return token->batch;
    }
    const auto& counts = std::get<std::vector<int32_t>>(lengths);
    ValidateLengths(rows, steps, counts);
    return std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({rows}, counts.data(), cyxwiz::DataType::Int32), steps);
}

inline cyxwiz::Tensor MaskTokenTargets(const cyxwiz::Tensor& targets, const pybind11::object& lengths,
                                       int32_t ignore) {
    const auto& shape = targets.Shape();
    if (shape.size() != 2 || targets.GetDataType() != cyxwiz::DataType::Int32)
        throw std::invalid_argument("Token targets must be Int32 [batch, steps]");
    const auto counts = ReadLengths(lengths);
    if (!counts) throw std::invalid_argument("Token masking requires one Int32 length per row");
    const auto batch = ResolveLengths(shape[0], shape[1], *counts);
    const auto ids = targets.GetSemanticArray();
    return cyxwiz::Tensor::FromSemanticArray(af::select(batch->Valid().GetSemanticArray() != 0,
        ids, af::constant(ignore, ids.dims(), s32)), shape);
}

// Share one batch mask across all readers. A failed forward must not leave
// unvisited modules holding lengths for an unrelated batch.
inline cyxwiz::Tensor SequenceForward(cyxwiz::SequentialModel& model, const cyxwiz::Tensor& input,
                                      const BatchLengths& lengths) {
    const auto& shape = input.Shape();
    if (auto* embedding = dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0))) {
        if (shape.size() != 2 || input.GetDataType() != cyxwiz::DataType::Int32)
            throw std::invalid_argument("Embedding requires Int32 token IDs [batch, steps]");
        if (!shape[0] || !shape[1] ||
            shape[1] > (std::numeric_limits<int32_t>::max)() / embedding->EmbeddingDim() / shape[0])
            throw std::invalid_argument("Embedding requires an indexable output [batch, steps, features]");
    } else if (lengths && shape.size() != 3) {
        throw std::invalid_argument("lengths requires [batch, steps, features] or token IDs before Embedding");
    }
    if (!lengths) return model.Forward(input);
    auto batch = ResolveLengths(shape[0], shape[1], *lengths);
    std::vector<cyxwiz::SequenceLengthReader*> readers;
    for (size_t i = 0; i < model.Size(); ++i) {
        if (auto* reader = dynamic_cast<cyxwiz::SequenceLengthReader*>(model.GetModule(i))) readers.push_back(reader);
    }
    if (readers.empty()) throw std::invalid_argument("No module in this model reads sequence lengths");
    try {
        for (auto* reader : readers) reader->SetSequenceLengths(batch);
        return model.Forward(input);
    } catch (...) {
        for (auto* reader : readers) reader->SetSequenceLengths(nullptr);
        throw;
    }
}

// The Python Sequential owns this shape, never a tensor or a pointer to a
// batch. Only a successful training forward through a token stack arms it.
inline pybind11::object TakeTokenForward(cyxwiz::SequentialModel& model) {
    namespace py = pybind11;
    if (!dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0))) return py::none();
    auto owner = py::cast(&model, py::return_value_policy::reference);
    auto previous = py::getattr(owner, "_token_forward", py::none());
    owner.attr("_token_forward") = py::none();
    return previous;
}

inline cyxwiz::Tensor ModelForward(cyxwiz::SequentialModel& model, const cyxwiz::Tensor& input,
                                   const pybind11::object& lengths) {
    namespace py = pybind11;
    TakeTokenForward(model);
    auto output = SequenceForward(model, input, ReadLengths(lengths));
    if (auto* embedding = dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0));
        embedding && embedding->IsTraining()) {
        auto owner = py::cast(&model, py::return_value_policy::reference);
        owner.attr("_token_forward") = py::make_tuple(model.Size(), output.Shape());
    }
    return output;
}

inline cyxwiz::Tensor ModelBackward(cyxwiz::SequentialModel& model, const cyxwiz::Tensor& gradient) {
    if (auto* embedding = dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0))) {
        auto state = TakeTokenForward(model);
        if (state.is_none() || !embedding->IsTraining())
            throw std::invalid_argument("Token backward requires a new training forward");
        const auto expected = state.cast<std::pair<size_t, std::vector<size_t>>>();
        if (expected.first != model.Size() || gradient.GetDataType() != cyxwiz::DataType::Float32 ||
            expected.second != gradient.Shape())
            throw std::invalid_argument("Token gradient must be Float32 and match the forward output shape");
    }
    return model.Backward(gradient);
}

inline float SequenceFloat(double value, const char* name) {
    if (!std::isfinite(value) || value < 0 || value > (std::numeric_limits<float>::max)() ||
        (value != 0 && static_cast<float>(value) == 0.0f))
        throw std::invalid_argument(std::string(name) + " must be a finite nonnegative Float32 value");
    return static_cast<float>(value);
}

inline void BindSequenceModules(pybind11::module_& m, pybind11::class_<cyxwiz::SequentialModel>& model) {
    namespace py = pybind11;
    using cyxwiz::SequentialModel;
    py::class_<TokenLengths>(m, "TokenLengths",
        "Device-resident row lengths from token_lengths. Reuse for attention and token targets in the same batch.");
    m.def("token_lengths", [](const cyxwiz::Tensor& ids, int32_t padding_idx) {
        if (padding_idx < 0 || ids.Shape().size() != 2 || ids.GetDataType() != cyxwiz::DataType::Int32)
            throw std::invalid_argument("Expected Int32 token IDs [batch, steps] and a nonnegative padding_idx");
        return TokenLengths{std::make_shared<const cyxwiz::SequenceLengths>(
            cyxwiz::TokenPrefixLengths(ids, padding_idx), ids.Shape()[1])};
    }, py::arg("ids"), py::arg("padding_idx"),
       "Count steps before the first padding ID, counting one for an empty row. Pass the result as lengths.");
    model.def("add_embedding", [](SequentialModel& self, size_t vocabulary, size_t width,
                                  int padding_idx, double max_norm) {
        if (!width || vocabulary > (std::numeric_limits<int32_t>::max)() / width)
            throw std::invalid_argument("Embedding requires an indexable weight table");
        self.Add<cyxwiz::EmbeddingModule>(vocabulary, width, padding_idx, SequenceFloat(max_norm, "max_norm"));
    }, py::arg("num_embeddings"), py::arg("embedding_dim"), py::arg("padding_idx") = -1,
       py::arg("max_norm") = 0.0,
       "Embed Int32 [batch, steps] token IDs. A padding row has zero output and receives no gradient.");
    model.def("add_positional_encoding", [](SequentialModel& self, size_t width, size_t steps) {
        if (!width || !steps || width > (std::numeric_limits<int32_t>::max)() / steps)
            throw std::invalid_argument("Positional encoding requires positive, indexable dimensions");
        self.Add<cyxwiz::PositionalEncodingModule>(width, steps);
    }, py::arg("d_model"), py::arg("max_sequence_length") = 512,
       "Add sinusoidal positions to Float32 [batch, steps, d_model].");
    model.def("add_transformer_encoder", [](SequentialModel& self, size_t width, size_t heads,
                                            size_t hidden, double dropout, bool norm_first, double ffn_dropout) {
        constexpr size_t limit = (std::numeric_limits<int32_t>::max)();
        if (!width || !heads || width % heads || !hidden || width > limit / width || hidden > limit / width)
            throw std::invalid_argument("Transformer encoder needs indexable weights and d_model divisible by num_heads");
        const auto residual = SequenceFloat(dropout, "dropout");
        const auto ffn = SequenceFloat(ffn_dropout, "ffn_dropout");
        if (residual >= 1 || ffn >= 1)
            throw std::invalid_argument("Transformer encoder dropout rates must be below one");
        self.Add<cyxwiz::TransformerEncoderModule>(width, heads, hidden, residual, norm_first, ffn);
    }, py::arg("d_model"), py::arg("num_heads"), py::arg("dim_feedforward") = 2048,
       py::arg("dropout") = 0.1, py::arg("norm_first") = false, py::arg("ffn_dropout") = 0.0,
       "Add a bidirectional Transformer encoder with optional right-padding lengths.");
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
