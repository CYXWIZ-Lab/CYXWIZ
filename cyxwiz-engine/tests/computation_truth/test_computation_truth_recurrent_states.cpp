// LSTMLayer / GRULayer / RNNLayer final and initial states against PyTorch
// nn.LSTM / nn.GRU / nn.RNN (Engine 2.0 core): h_n (and c_n for an LSTM) are
// (num_layers * num_directions, batch, hidden) with index level * directions
// + direction, and an initial state (h0, c0) is read in the same order.
//
// fixtures/recurrent_states_pytorch.json (generate_recurrent_state_fixtures.py):
// batch-first, uni- and bidirectional, 1-2 layers, from zero and from a given
// state. Each case checks the output and the final states on the active
// ArrayFire backend (CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu|cuda|opencl), once
// through the neural providers where they serve the case and once on the
// ArrayFire path.
#include "../oracle/oracle_test.h"

#include <cyxwiz/layers/recurrent.h>
#include <cyxwiz/neural_provider.h>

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

// Within 1e-5 + 1e-5 * |PyTorch| of the fixture, element by element; the
// worst difference over every case is printed at the end.
void CheckTensor(const cyxwiz::Tensor& actual, const json& expected, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<float>>();
    if (actual.Shape() != shape) {
        Check(false, what + ": shape");
        return;
    }
    const float* data = actual.ReadData<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(data[i]) - values[i]);
        g_worst = (std::max)(g_worst, diff);
        if (diff > 1e-5 + 1e-5 * std::abs(values[i])) {
            Check(false, what + ": element " + std::to_string(i) + " is " + std::to_string(data[i]) + ", PyTorch " +
                             std::to_string(values[i]));
            return;
        }
    }
}

void CheckStates(const json& c, const std::string& name) {
    const int in = c.at("input_size").get<int>(), hidden = c.at("hidden_size").get<int>();
    const int layers = c.at("num_layers").get<int>();
    const bool bi = c.at("bidirectional").get<bool>();
    const std::string kind = c.at("kind").get<std::string>();
    std::map<std::string, cyxwiz::Tensor> parameters;
    for (const auto& [k, v] : c.at("parameters").items()) parameters[k] = ReadTensor(v);
    const cyxwiz::Tensor input = ReadTensor(c.at("input"));
    if (kind == "LSTM") {
        cyxwiz::LSTMLayer layer(in, hidden, layers, true, bi, 0.0f);
        layer.SetParameters(parameters);
        if (c.contains("h0")) layer.SetHiddenState(ReadTensor(c.at("h0")));
        if (c.contains("c0")) layer.SetCellState(ReadTensor(c.at("c0")));
        CheckTensor(layer.Forward(input), c.at("output"), name + " output");
        CheckTensor(layer.GetHiddenState(), c.at("h_n"), name + " h_n");
        CheckTensor(layer.GetCellState(), c.at("c_n"), name + " c_n");
    } else if (kind == "GRU") {
        cyxwiz::GRULayer layer(in, hidden, layers, true, bi, 0.0f);
        layer.SetParameters(parameters);
        if (c.contains("h0")) layer.SetHiddenState(ReadTensor(c.at("h0")));
        CheckTensor(layer.Forward(input), c.at("output"), name + " output");
        CheckTensor(layer.GetHiddenState(), c.at("h_n"), name + " h_n");
    } else {
        cyxwiz::RNNLayer layer(in, hidden, layers, true, bi, "tanh");
        layer.SetParameters(parameters);
        CheckTensor(layer.Forward(input), c.at("output"), name + " output");
        CheckTensor(layer.GetHiddenState(), c.at("h_n"), name + " h_n");
    }
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "recurrent_states_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_RECURRENT_STATES_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_recurrent_states")) return 1;
    std::ifstream in(FixturePath(argv[0]));
    if (!in) {
        std::cout << "FAIL: cannot open the recurrent states fixture" << std::endl;
        return 1;
    }
    const json fixture = json::parse(in);
    size_t cases = 0;
    for (const bool providers : {true, false}) {
        cyxwiz::SetNeuralProvidersDisabledForTesting(!providers);
        for (const auto& c : fixture.at("cases")) {
            const std::string name = c.at("name").get<std::string>() + (providers ? "" : " [ArrayFire]");
            const int before = g_failures;
            try {
                CheckStates(c, name);
            } catch (const std::exception& error) {
                Check(false, name + ": " + error.what());
            }
            if (g_failures == before) std::cout << "  ok " << name << std::endl;
            ++cases;
        }
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_worst);
    std::cout << "worst difference from PyTorch: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s) in " << cases << " cases" << std::endl;
        return 1;
    }
    std::cout << "recurrent final and initial states match PyTorch: " << cases << " cases" << std::endl;
    return 0;
}
