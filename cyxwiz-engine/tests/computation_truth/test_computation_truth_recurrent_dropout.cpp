// Dropout between stacked LSTM / GRU / RNN layers with PyTorch's rules (Engine
// 2.0 core): nn.LSTM / nn.GRU / nn.RNN(num_layers=2, dropout=p) drop every
// level's output but the last, while training only.
//
// fixtures/recurrent_dropout_pytorch.json (generate_recurrent_dropout_fixtures.py):
// the eval output of 2-level uni- and bidirectional nets with dropout 0.3.
// For each case, through the module the model builder makes (LSTMModule,
// GRUModule, RNNModule with dropout 0.3):
//   - evaluation (SetTraining(false)) gives PyTorch's eval output, twice the same;
//   - training drops: its output differs from the evaluation output, but the
//     last level's output is not dropped (no element exactly 0);
//   - the run's seed decides the masks: the same seed, the same output; another
//     seed, another;
//   - the backward goes through the forward's masks: dL/dx matches central
//     differences of L = sum(output * r) taken with the same seed.
// Also one level with dropout 0.3 drops nothing (training == evaluation), as
// PyTorch. Active ArrayFire backend (CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu|cuda|opencl);
// dropout is drawn on ArrayFire, so the providers are off here.
#include "../oracle/oracle_test.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/sequential.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

int g_failures = 0;
double g_worst = 0.0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << message << std::endl;
    }
}

cyxwiz::Tensor ReadTensor(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto values = j.at("values").get<std::vector<float>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

std::vector<float> Values(const cyxwiz::Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

std::unique_ptr<cyxwiz::Module> MakeModule(const json& c, float dropout, size_t layers) {
    const size_t in = c.at("input_size").get<size_t>(), hidden = c.at("hidden_size").get<size_t>();
    const bool bi = c.at("bidirectional").get<bool>();
    const std::string kind = c.at("kind").get<std::string>();
    if (kind == "LSTM") return std::make_unique<cyxwiz::LSTMModule>(in, hidden, layers, bi, true, dropout);
    if (kind == "GRU") return std::make_unique<cyxwiz::GRUModule>(in, hidden, layers, bi, true, dropout);
    return std::make_unique<cyxwiz::RNNModule>(in, hidden, layers, true, "tanh", bi, dropout);
}

std::unique_ptr<cyxwiz::Module> FixtureModule(const json& c) {
    auto module = MakeModule(c, c.at("dropout").get<float>(), c.at("num_layers").get<size_t>());
    std::map<std::string, cyxwiz::Tensor> parameters;
    for (const auto& [k, v] : c.at("parameters").items()) parameters[k] = ReadTensor(v);
    module->SetParameters(parameters);
    return module;
}

// Within 1e-5 + 1e-5 * |PyTorch|; the worst difference is printed at the end.
bool Near(const cyxwiz::Tensor& actual, const json& expected, std::string& where) {
    const auto values = expected.at("values").get<std::vector<float>>();
    if (actual.Shape() != expected.at("shape").get<std::vector<size_t>>()) {
        where = "shape";
        return false;
    }
    const auto data = Values(actual);
    for (size_t i = 0; i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(data[i]) - values[i]);
        g_worst = (std::max)(g_worst, diff);
        if (diff > 1e-5 + 1e-5 * std::abs(values[i])) {
            where = "element " + std::to_string(i) + " is " + std::to_string(data[i]) + ", PyTorch " +
                    std::to_string(values[i]);
            return false;
        }
    }
    return true;
}

double Dot(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += static_cast<double>(a[i]) * b[i];
    return sum;
}

void CheckCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const cyxwiz::Tensor input = ReadTensor(c.at("input"));
    auto module = FixtureModule(c);

    // Evaluation: PyTorch's eval output, the same twice
    module->SetTraining(false);
    const cyxwiz::Tensor eval1 = module->Forward(input);
    const cyxwiz::Tensor eval2 = module->Forward(input);
    std::string where;
    Check(Near(eval1, c.at("eval_output"), where), name + ": evaluation is PyTorch's eval output (" + where + ")");
    Check(Values(eval1) == Values(eval2), name + ": evaluation gives the same output twice");

    // Training: dropout between the levels only
    module->SetTraining(true);
    cyxwiz::SeedCurrentArrayFireRandomEngine(7);
    const auto train1 = Values(module->Forward(input));
    Check(train1 != Values(eval1), name + ": training drops (its output differs from evaluation)");
    Check(std::none_of(train1.begin(), train1.end(), [](float v) { return v == 0.0f; }),
          name + ": the last level's output is not dropped (no element 0)");
    cyxwiz::SeedCurrentArrayFireRandomEngine(7);
    const auto train2 = Values(module->Forward(input));
    cyxwiz::SeedCurrentArrayFireRandomEngine(8);
    const auto train3 = Values(module->Forward(input));
    Check(train1 == train2, name + ": the same seed draws the same masks");
    Check(train1 != train3, name + ": another seed draws other masks");

    // The backward through the forward's masks: dL/dx against central
    // differences of L = sum(output * r), every forward with the same seed
    const auto r = Values(cyxwiz::Tensor::RandomSeeded(eval1.Shape(), 11, cyxwiz::DataType::Float32));
    const cyxwiz::Tensor r_tensor(eval1.Shape(), r.data(), cyxwiz::DataType::Float32);
    cyxwiz::SeedCurrentArrayFireRandomEngine(7);
    (void)module->Forward(input);
    const auto dx = Values(module->Backward(r_tensor));
    auto x = Values(input);
    const float step = 1e-2f;
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); i += 3) {
        const float keep = x[i];
        x[i] = keep + step;
        cyxwiz::SeedCurrentArrayFireRandomEngine(7);
        const double plus = Dot(Values(module->Forward(cyxwiz::Tensor(input.Shape(), x.data(), cyxwiz::DataType::Float32))), r);
        x[i] = keep - step;
        cyxwiz::SeedCurrentArrayFireRandomEngine(7);
        const double minus = Dot(Values(module->Forward(cyxwiz::Tensor(input.Shape(), x.data(), cyxwiz::DataType::Float32))), r);
        x[i] = keep;
        const double numeric = (plus - minus) / (2.0 * step);
        worst = (std::max)(worst, std::abs(numeric - dx[i]) / (std::max)(5e-2, std::abs(numeric) + std::abs(dx[i])));
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.2g", worst);
    Check(worst < 2e-2, name + ": the backward goes through the forward's masks (largest relative error " + text + ")");

    // One level: nothing to drop between levels
    auto one = MakeModule(c, 0.3f, 1);
    one->SetTraining(false);
    const auto one_eval = Values(one->Forward(input));
    one->SetTraining(true);
    cyxwiz::SeedCurrentArrayFireRandomEngine(7);
    Check(Values(one->Forward(input)) == one_eval, name + ": one level with dropout 0.3 drops nothing");
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "recurrent_dropout_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_RECURRENT_DROPOUT_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_recurrent_dropout")) return 1;
    std::ifstream in(FixturePath(argv[0]));
    if (!in) {
        std::cout << "FAIL: cannot open the recurrent dropout fixture" << std::endl;
        return 1;
    }
    const json fixture = json::parse(in);
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    size_t cases = 0;
    for (const auto& c : fixture.at("cases")) {
        const int before = g_failures;
        try {
            CheckCase(c);
        } catch (const std::exception& error) {
            Check(false, c.at("name").get<std::string>() + ": " + error.what());
        }
        if (g_failures == before) std::cout << "  ok " << c.at("name").get<std::string>() << std::endl;
        ++cases;
    }
    // The run asks a provider only where the layer would (the placement asks the same)
    Check(!cyxwiz::RecurrentLayerAsksProvider(true, true, 0.3f, 2),
          "a stacked layer with dropout trains on ArrayFire (no provider)");
    Check(cyxwiz::RecurrentLayerAsksProvider(true, false, 0.3f, 2),
          "evaluation of a stacked layer with dropout may use a provider (no dropout then)");
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_worst);
    std::cout << "worst difference from PyTorch: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s) in " << cases << " cases" << std::endl;
        return 1;
    }
    std::cout << "recurrent dropout follows PyTorch's rules: " << cases << " cases" << std::endl;
    return 0;
}
