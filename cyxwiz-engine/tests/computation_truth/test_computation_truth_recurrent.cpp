// LSTMModule / GRUModule / RNNModule and bidirectional LSTMLayer / GRULayer /
// RNNLayer against PyTorch nn.LSTM / nn.GRU / nn.RNN (TOFIX140).
//
// fixtures/recurrent_pytorch.json (generate_recurrent_fixtures.py): batch-first,
// 1-2 layers, uni- and bidirectional, full sequence or last step, hidden up to 64,
// and padded rows (TOFIX242 2.5f): the module and the layer read the batch's
// lengths and give PyTorch's packed result (pack_padded_sequence); a padded
// row's output is also the one the same row gives unpadded in a batch of its own.
// Each case checks the output, dL/dx and every weight / bias gradient on the
// active ArrayFire backend (CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu),
// once through the neural providers where they serve the case and once with
// the providers off (the ArrayFire path).
#include "../oracle/oracle_test.h"

#include <cyxwiz/layers/recurrent.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/optimizers/optimizer_base.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(1);
    }
}

cyxwiz::Tensor ReadTensor(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto values = j.at("values").get<std::vector<float>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

void CheckTensor(const cyxwiz::Tensor& actual, const json& expected, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<float>>();
    Check(actual.Shape() == shape, what + ": shape");
    const float* data = actual.ReadData<float>();
    double worst = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(data[i]) - values[i]);
        const double allowed = 2e-4 + 2e-4 * std::abs(values[i]);
        worst = (std::max)(worst, diff);
        Check(diff <= allowed, what + ": element " + std::to_string(i) + " is " + std::to_string(data[i]) +
                                   ", PyTorch " + std::to_string(values[i]));
    }
    (void)worst;
}

std::unique_ptr<cyxwiz::Module> MakeModule(const json& c) {
    const size_t in = c.at("input_size").get<size_t>(), hidden = c.at("hidden_size").get<size_t>();
    const size_t layers = c.at("num_layers").get<size_t>();
    const bool bi = c.at("bidirectional").get<bool>(), seq = c.at("return_sequences").get<bool>();
    const std::string kind = c.at("kind").get<std::string>();
    if (kind == "LSTM") return std::make_unique<cyxwiz::LSTMModule>(in, hidden, layers, bi, seq);
    if (kind == "GRU") return std::make_unique<cyxwiz::GRUModule>(in, hidden, layers, bi, seq);
    return std::make_unique<cyxwiz::RNNModule>(in, hidden, layers, seq, c.at("nonlinearity").get<std::string>(), bi);
}

// A padded case's lengths (int32 [batch], the input's steps as the maximum);
// null for an unpadded case.
std::shared_ptr<const cyxwiz::SequenceLengths> LengthsOf(const json& c) {
    if (!c.contains("lengths")) return nullptr;
    const auto lengths = c.at("lengths").get<std::vector<int32_t>>();
    const auto shape = c.at("input").at("shape").get<std::vector<size_t>>();
    return std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), shape[1]);
}

void GiveLengths(cyxwiz::Module& module, const std::shared_ptr<const cyxwiz::SequenceLengths>& lengths) {
    if (lengths) dynamic_cast<cyxwiz::SequenceLengthReader&>(module).SetSequenceLengths(lengths);
}

// A bidirectional layer keys the module's layer{L}.forward.X as layer{L}_X
// and layer{L}.reverse.X as layer{L}_X_reverse (gradients: layer{L}_grad_X
// and layer{L}_grad_X_reverse).
std::string LayerKey(const std::string& module_key, bool gradient) {
    const size_t dot1 = module_key.find('.'), dot2 = module_key.find('.', dot1 + 1);
    const bool reverse = module_key.substr(dot1 + 1, dot2 - dot1 - 1) == "reverse";
    return module_key.substr(0, dot1) + (gradient ? "_grad_" : "_") + module_key.substr(dot2 + 1) +
           (reverse ? "_reverse" : "");
}

// The fixture's final-step data as full-sequence data for a bidirectional
// layer, which always returns the whole sequence: the module output is the
// forward half at the last step joined with the reverse half at the first
// (PyTorch's h_n[-2], h_n[-1]), and its gradient expands with zeros
// elsewhere.
cyxwiz::Tensor FinalStep(const cyxwiz::Tensor& sequence, const std::vector<int32_t>& lengths = {}) {
    const auto& shape = sequence.Shape();
    const size_t half = shape[2] / 2;
    std::vector<float> values(shape[0] * shape[2]);
    const float* data = sequence.ReadData<float>();
    for (size_t b = 0; b < shape[0]; ++b)
        for (size_t f = 0; f < shape[2]; ++f) {
            const size_t last = lengths.empty() ? shape[1] - 1 : static_cast<size_t>(lengths[b] - 1);
            const size_t t = f < half ? last : 0;
            values[b * shape[2] + f] = data[(b * shape[1] + t) * shape[2] + f];
        }
    return cyxwiz::Tensor({shape[0], shape[2]}, values.data(), cyxwiz::DataType::Float32);
}

cyxwiz::Tensor ExpandFinalStep(const cyxwiz::Tensor& final_step, size_t seq, const std::vector<int32_t>& lengths = {}) {
    const auto& shape = final_step.Shape();
    const size_t half = shape[1] / 2;
    std::vector<float> values(shape[0] * seq * shape[1], 0.0f);
    const float* data = final_step.ReadData<float>();
    for (size_t b = 0; b < shape[0]; ++b)
        for (size_t f = 0; f < shape[1]; ++f) {
            const size_t last = lengths.empty() ? seq - 1 : static_cast<size_t>(lengths[b] - 1);
            const size_t t = f < half ? last : 0;
            values[(b * seq + t) * shape[1] + f] = data[b * shape[1] + f];
        }
    return cyxwiz::Tensor({shape[0], seq, shape[1]}, values.data(), cyxwiz::DataType::Float32);
}

// A bidirectional LSTMLayer / GRULayer / RNNLayer (batch_first) directly against the
// fixture: output, dx and every forward and reverse gradient.
void CheckBidirectionalLayer(const json& c, const std::string& name) {
    const int in = c.at("input_size").get<int>(), hidden = c.at("hidden_size").get<int>();
    const int layers = c.at("num_layers").get<int>();
    const std::string kind = c.at("kind").get<std::string>();
    std::unique_ptr<cyxwiz::Layer> layer;
    if (kind == "LSTM") layer = std::make_unique<cyxwiz::LSTMLayer>(in, hidden, layers, true, true, 0.0f);
    else if (kind == "GRU") layer = std::make_unique<cyxwiz::GRULayer>(in, hidden, layers, true, true, 0.0f);
    else layer = std::make_unique<cyxwiz::RNNLayer>(in, hidden, layers, true, true,
                                                    c.at("nonlinearity").get<std::string>());
    std::map<std::string, cyxwiz::Tensor> parameters;
    for (const auto& [k, v] : c.at("parameters").items()) parameters[LayerKey(k, false)] = ReadTensor(v);
    layer->SetParameters(parameters);

    const cyxwiz::Tensor input = ReadTensor(c.at("input"));
    const bool seq = c.at("return_sequences").get<bool>();
    const std::vector<int32_t> lengths =
        c.contains("lengths") ? c.at("lengths").get<std::vector<int32_t>>() : std::vector<int32_t>{};
    if (const auto sequence_lengths = LengthsOf(c)) {
        if (auto* lstm = dynamic_cast<cyxwiz::LSTMLayer*>(layer.get())) lstm->SetSequenceLengths(sequence_lengths);
        if (auto* gru = dynamic_cast<cyxwiz::GRULayer*>(layer.get())) gru->SetSequenceLengths(sequence_lengths);
        if (auto* rnn = dynamic_cast<cyxwiz::RNNLayer*>(layer.get())) rnn->SetSequenceLengths(sequence_lengths);
    }
    const cyxwiz::Tensor output = layer->Forward(input);
    CheckTensor(seq ? output : FinalStep(output, lengths), c.at("output"), name + " output");
    const cyxwiz::Tensor grad_output = ReadTensor(c.at("grad_output"));
    CheckTensor(layer->Backward(seq ? grad_output : ExpandFinalStep(grad_output, input.Shape()[1], lengths)),
                c.at("grad_input"), name + " dx");
    const auto all = layer->GetParameters();
    for (const auto& [k, expected] : c.at("parameter_gradients").items()) {
        const auto it = all.find(LayerKey(k, true));
        Check(it != all.end(), name + ": no gradient " + LayerKey(k, true));
        CheckTensor(it->second, expected, name + " d" + k);
    }
}

// Each padded row run alone, unpadded (a batch of one of its own length):
// its output is the padded batch's at its real steps (and its final step).
void CheckRowsAlone(const json& c, const std::map<std::string, cyxwiz::Tensor>& parameters, const std::string& name) {
    const auto lengths = c.at("lengths").get<std::vector<int32_t>>();
    const auto shape = c.at("input").at("shape").get<std::vector<size_t>>();
    const auto x = c.at("input").at("values").get<std::vector<float>>();
    const auto y = c.at("output").at("values").get<std::vector<float>>();
    const auto y_shape = c.at("output").at("shape").get<std::vector<size_t>>();
    const bool seq = c.at("return_sequences").get<bool>();
    for (size_t b = 0; b < lengths.size(); ++b) {
        const size_t steps = static_cast<size_t>(lengths[b]);
        std::vector<float> row(x.begin() + static_cast<std::ptrdiff_t>(b * shape[1] * shape[2]),
                               x.begin() + static_cast<std::ptrdiff_t>((b * shape[1] + steps) * shape[2]));
        auto module = MakeModule(c);
        module->SetParameters(parameters);
        const cyxwiz::Tensor alone = module->Forward(cyxwiz::Tensor({1, steps, shape[2]}, row.data()));
        const float* got = alone.ReadData<float>();
        const size_t width = y_shape.back();
        const size_t values = seq ? steps * width : width;
        for (size_t i = 0; i < values; ++i) {
            const float expected = seq ? y[(b * shape[1]) * width + i] : y[b * width + i];
            Check(std::abs(got[i] - expected) <= 2e-4 + 2e-4 * std::abs(expected),
                  name + ": row " + std::to_string(b) + " alone differs from it padded at value " + std::to_string(i));
        }
    }
}

// A one-direction layer that returns every step (a tagger, an LSTM language
// model) with lengths gives, at the real steps, bit for bit what it gives
// without them, and with a gradient that is 0 at the pads (padded targets are
// ignored) the same input and weight gradients, bit for bit: such runs train
// exactly as before (TOFIX242 2.5f).
void CheckUnchangedAtRealSteps(const json& c, const std::map<std::string, cyxwiz::Tensor>& parameters,
                               const std::string& name) {
    const auto lengths = c.at("lengths").get<std::vector<int32_t>>();
    const cyxwiz::Tensor input = ReadTensor(c.at("input"));
    const auto& shape = input.Shape();
    // The upstream gradient with 0 past each row's length
    auto grad = c.at("grad_output").at("values").get<std::vector<float>>();
    const size_t width = grad.size() / (shape[0] * shape[1]);
    for (size_t b = 0; b < shape[0]; ++b)
        for (size_t t = static_cast<size_t>(lengths[b]); t < shape[1]; ++t)
            for (size_t f = 0; f < width; ++f) grad[(b * shape[1] + t) * width + f] = 0.0f;
    const cyxwiz::Tensor upstream({shape[0], shape[1], width}, grad.data());
    std::vector<std::vector<float>> runs[2];
    for (int with_lengths = 0; with_lengths < 2; ++with_lengths) {
        auto module = MakeModule(c);
        module->SetParameters(parameters);
        if (with_lengths) GiveLengths(*module, LengthsOf(c));
        const cyxwiz::Tensor y = module->Forward(input);
        const cyxwiz::Tensor dx = module->Backward(upstream);
        const auto copy = [](const cyxwiz::Tensor& t) {
            const float* d = t.ReadData<float>();
            return std::vector<float>(d, d + t.NumElements());
        };
        std::vector<float> out = copy(y);
        for (size_t b = 0; b < shape[0]; ++b)
            for (size_t t = static_cast<size_t>(lengths[b]); t < shape[1]; ++t)
                for (size_t f = 0; f < width; ++f) out[(b * shape[1] + t) * width + f] = 0.0f;
        runs[with_lengths].push_back(out);
        runs[with_lengths].push_back(copy(dx));
        for (const auto& [key, g] : module->GetGradients()) runs[with_lengths].push_back(copy(g));
    }
    Check(runs[0] == runs[1], name + ": with lengths, the real steps' outputs and every gradient are bit for bit "
                                     "the ones without lengths");
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "recurrent_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_RECURRENT_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    Check(cyxwiz::test::BeginOracleTest("test_computation_truth_recurrent"), "requested test device");
    std::ifstream in(FixturePath(argv[0]));
    Check(static_cast<bool>(in), "cannot open the recurrent fixture");
    const json fixture = json::parse(in);
    size_t passed = 0, layer_passed = 0;
    for (const bool providers : {true, false}) {
    cyxwiz::SetNeuralProvidersDisabledForTesting(!providers);
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>() + (providers ? "" : " [ArrayFire]");
        try {
            auto module = MakeModule(c);
            std::map<std::string, cyxwiz::Tensor> parameters;
            for (const auto& [k, v] : c.at("parameters").items()) parameters[k] = ReadTensor(v);
            module->SetParameters(parameters);

            GiveLengths(*module, LengthsOf(c));
            CheckTensor(module->Forward(ReadTensor(c.at("input"))), c.at("output"), name + " output");
            CheckTensor(module->Backward(ReadTensor(c.at("grad_output"))), c.at("grad_input"), name + " dx");
            // Gradients come keyed like the parameters they belong to.
            const auto gradients = module->GetGradients();
            for (const auto& [k, expected] : c.at("parameter_gradients").items()) {
                const auto it = gradients.find(k);
                Check(it != gradients.end(), name + ": no gradient " + k);
                CheckTensor(it->second, expected, name + " d" + k);
            }
            if (c.contains("lengths")) CheckRowsAlone(c, parameters, name);
            // On one route (the providers run unpadded batches only)
            if (!providers && c.contains("lengths") && !c.at("bidirectional").get<bool>() &&
                c.at("return_sequences").get<bool>())
                CheckUnchangedAtRealSteps(c, parameters, name);
            std::cout << "  ok " << name << " (" << module->GetName() << ")" << std::endl;
            ++passed;
        } catch (const std::exception& error) {
            Check(false, name + ": " + error.what());
        }
    }
    for (const auto& c : fixture.at("cases")) {
        if (!c.at("bidirectional").get<bool>()) continue;
        const std::string name = c.at("name").get<std::string>() + " layer" + (providers ? "" : " [ArrayFire]");
        try {
            CheckBidirectionalLayer(c, name);
            std::cout << "  ok " << name << std::endl;
            ++layer_passed;
        } catch (const std::exception& error) {
            Check(false, name + ": " + error.what());
        }
    }
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    // Large shapes on the ArrayFire path: no reference, but every step must
    // stay on the device (CUDA once refused GRU and large LSTM for generated-
    // kernel parameter overflow) and stay finite.
    const auto make = [](const std::string& kind, size_t in, size_t hidden, size_t layers, bool bi,
                         bool seq) -> std::unique_ptr<cyxwiz::Module> {
        if (kind == "LSTM") return std::make_unique<cyxwiz::LSTMModule>(in, hidden, layers, bi, seq);
        if (kind == "GRU") return std::make_unique<cyxwiz::GRUModule>(in, hidden, layers, bi, seq);
        return std::make_unique<cyxwiz::RNNModule>(in, hidden, layers, seq, "tanh", bi);
    };
    for (const std::string kind : {"LSTM", "GRU", "RNN"}) {
        for (const bool bi : {false, true}) {
            const size_t batch = 4, seq = 100, features = 32, hidden = 256;
            const auto module = make(kind, features, hidden, 2, bi, true);
            const std::string name = kind + (bi ? " bi" : "") + " h256 l2 s100 [ArrayFire]";
            try {
                const cyxwiz::Tensor x = cyxwiz::Tensor::Random({batch, seq, features}, cyxwiz::DataType::Float32);
                const cyxwiz::Tensor y = module->Forward(x);
                const cyxwiz::Tensor dx = module->Backward(cyxwiz::Tensor::Ones(y.Shape(), cyxwiz::DataType::Float32));
                for (const cyxwiz::Tensor* t : {&y, &dx}) {
                    const float* data = t->ReadData<float>();
                    for (size_t i = 0; i < t->NumElements(); ++i) Check(std::isfinite(data[i]), name + ": not finite");
                }
                std::cout << "  ok " << name << std::endl;
            } catch (const std::exception& error) {
                Check(false, name + ": " + error.what());
            }
        }
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    std::cout << "recurrent modules match PyTorch: " << passed << " cases" << std::endl;
    std::cout << "bidirectional recurrent layers match PyTorch: " << layer_passed << " cases" << std::endl;

    // Training through SequentialModel: the optimizer pairs each parameter
    // with the gradient of the same name, so 30 SGD steps on a fixed target
    // must at least halve the loss (it stalled when GetGradients returned the
    // weights themselves).
    for (const std::string kind : {"LSTM", "GRU", "RNN"}) {
        for (const bool bi : {false, true}) {
            const std::string name = kind + (bi ? " bi" : "") + " trains";
            try {
                cyxwiz::SequentialModel model;
                model.AddModule(make(kind, 3, 8, 1, bi, false));
                // A vanilla RNN overshoots at 0.5 (PyTorch nn.RNN diverges
                // there too) and converges at 0.1.
                auto optimizer = cyxwiz::CreateOptimizer(cyxwiz::OptimizerType::SGD, kind == "RNN" ? 0.1 : 0.5);
                const cyxwiz::Tensor x = cyxwiz::Tensor::Random({4, 5, 3}, cyxwiz::DataType::Float32);
                const size_t width = bi ? 16 : 8;
                const cyxwiz::Tensor target = cyxwiz::Tensor::Random({4, width}, cyxwiz::DataType::Float32) * 0.5f;
                double first = 0.0, last = 0.0;
                for (int step = 0; step < 30; ++step) {
                    const cyxwiz::Tensor y = model.Forward(x);
                    const cyxwiz::Tensor diff = y - target;
                    const float* d = diff.ReadData<float>();
                    double loss = 0.0;
                    for (size_t i = 0; i < diff.NumElements(); ++i) loss += 0.5 * d[i] * d[i];
                    if (step == 0) first = loss;
                    last = loss;
                    model.Backward(diff);
                    model.UpdateParameters(optimizer.get());
                }
                Check(last < 0.5 * first, name + ": loss " + std::to_string(first) + " -> " + std::to_string(last));
                std::cout << "  ok " << name << " (loss " << first << " -> " << last << ")" << std::endl;
            } catch (const std::exception& error) {
                Check(false, name + ": " + error.what());
            }
        }
    }
    return 0;
}
