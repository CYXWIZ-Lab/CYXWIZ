// The Duration Average (TOFIX251 251.20b): the backend's DurationAverageModule,
// one value per frame averaged over each token's frames, on the device.
//
// Against PyTorch (fixtures/duration_average_pytorch.json,
// reference/generate_duration_average_fixtures.py): each token's frames taken
// as a slice and averaged in float64, within 2e-6; padding on both axes (the
// frames no token owns hold NaN), weights of 0 and 1 and any weights, a token
// without a weighted frame, a row whose weights are all 0, tokens of 0, 1 and
// hundreds of frames, a row cut at the frames.
//
// Engine against itself: the Length Regulator's frames averaged over the same
// durations give its input back; without Values, Predicted passes through with
// the shift on real tokens only; Values win over Predicted; no input gets a
// gradient; the lengths serve one forward; wrong inputs are refused.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::DataType;
using cyxwiz::DurationAverageModule;
using cyxwiz::LengthRegulatorModule;
using cyxwiz::Tensor;
using Shape = std::vector<size_t>;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

int g_failures = 0;
double g_worst = 0.0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << message << std::endl;
    }
}

std::vector<float> Host(const Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

Tensor Floats(const Shape& shape, const std::vector<float>& values) { return Tensor(shape, values.data(), DataType::Float32); }
Tensor Ints(const Shape& shape, const std::vector<int32_t>& values) { return Tensor(shape, values.data(), DataType::Int32); }

std::shared_ptr<const cyxwiz::SequenceLengths> Lengths(const std::vector<int32_t>& lengths, size_t steps) {
    return std::make_shared<const cyxwiz::SequenceLengths>(Ints({lengths.size()}, lengths), steps);
}

// Null is NaN: a frame no token owns.
std::vector<float> Values(const json& j) {
    std::vector<float> values;
    for (const auto& v : j.at("values")) values.push_back(v.is_null() ? kNan : static_cast<float>(v.get<double>()));
    return values;
}

void CheckValues(const Tensor& actual, const Shape& shape, const std::vector<double>& expected, const std::string& what) {
    bool same = actual.Shape() == shape && actual.GetDataType() == DataType::Float32 && actual.NumElements() == expected.size();
    const auto got = same ? Host(actual) : std::vector<float>{};
    for (size_t i = 0; same && i < expected.size(); ++i) {
        const double diff = std::abs(static_cast<double>(got[i]) - expected[i]);
        if (std::isfinite(diff)) g_worst = (std::max)(g_worst, diff);
        same = diff <= 2e-6 + 2e-6 * std::abs(expected[i]);
    }
    Check(same, what);
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "duration_average_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_DURATION_AVERAGE_FIXTURE);
}

void CheckCases(const json& fixture) {
    size_t cases = 0;
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const Shape shape = c.at("values").at("shape").get<Shape>();
        const auto values = Values(c.at("values"));
        const Tensor weights = c.contains("weights") ? Floats(shape, Values(c.at("weights"))) : Tensor();
        std::vector<int32_t> durations;
        for (const auto& row : c.at("durations"))
            for (const int d : row) durations.push_back(d);
        const size_t tokens = durations.size() / shape[0];
        const auto expected = c.at("output").at("values").get<std::vector<double>>();
        const Shape output{shape[0], tokens, 1};

        // Predicted holds NaN: it must not be read while Values has a value.
        const Tensor predicted = Floats({shape[0], tokens}, std::vector<float>(shape[0] * tokens, kNan));
        DurationAverageModule module;
        module.SetPredictedShift(5.0f);
        CheckValues(module.ForwardInputs({Floats(shape, values), weights, Ints({shape[0], tokens}, durations), predicted}),
                    output, expected, name + ": the average per token is PyTorch's");

        // The same with a last axis of 1 and int64 durations.
        const Shape wide{shape[0], shape[1], 1};
        const std::vector<int64_t> longs(durations.begin(), durations.end());
        const Tensor wide_weights = c.contains("weights") ? Floats(wide, Values(c.at("weights"))) : Tensor();
        DurationAverageModule again;
        CheckValues(again.ForwardInputs({Floats(wide, values), wide_weights,
                                         Tensor({shape[0], tokens}, longs.data(), DataType::Int64), Tensor()}),
                    output, expected, name + ": [batch, frames, 1] and int64 durations give the same");
        ++cases;
    }
    Check(cases >= 9, "the fixture's cases were read (" + std::to_string(cases) + ")");
}

// The Length Regulator repeats one value per token over its frames; the
// average over the same durations is that value again, 0 on a padded token.
void CheckRoundTrip() {
    const std::vector<int32_t> durations = {2, 5, 1, 3, 4, 1, 0, 0};
    const Tensor d = Ints({2, 4}, durations);
    const std::vector<float> x = {1.5f, -0.25f, 0.0f, 3.0f, -2.0f, 0.75f, 9.0f, 9.0f};
    LengthRegulatorModule regulator;
    const Tensor frames = regulator.ForwardInputs({Floats({2, 4, 1}, x), d, Tensor()});
    DurationAverageModule average;
    CheckValues(average.ForwardInputs({frames, Tensor(), d, Tensor()}), {2, 4, 1},
                {1.5, -0.25, 0.0, 3.0, -2.0, 0.75, 0.0, 0.0}, "the Length Regulator's frames average to its input");
}

void CheckPredicted() {
    const std::vector<float> p = {0.5f, -1.25f, 2.0f, 0.1f, 0.2f, 7.0f};
    for (const Shape& shape : {Shape{2, 3}, Shape{2, 3, 1}}) {
        const std::string which = shape.size() == 2 ? "[batch, tokens]" : "[batch, tokens, 1]";
        DurationAverageModule module;
        module.SetSequenceLengthsAt(DurationAverageModule::kTokenLengthsSlot, Lengths({3, 2}, 3));
        const Tensor plain = module.ForwardInputs({Tensor(), Tensor(), Tensor(), Floats(shape, p)});
        Check(plain.Shape() == Shape{2, 3, 1} && Host(plain) == std::vector<float>{0.5f, -1.25f, 2.0f, 0.1f, 0.2f, 0.0f},
              which + ": Predicted passes through exactly, 0 on a padded token");
        module.SetPredictedShift(0.75f);
        module.SetSequenceLengthsAt(DurationAverageModule::kTokenLengthsSlot, Lengths({3, 2}, 3));
        CheckValues(module.ForwardInputs({Tensor(), Tensor(), Tensor(), Floats(shape, p)}), {2, 3, 1},
                    {1.25, -0.5, 2.75, 0.85, 0.95, 0.0}, which + ": the shift is added on real tokens only");
        // No lengths this time: they served one forward.
        CheckValues(module.ForwardInputs({Tensor(), Tensor(), Tensor(), Floats(shape, p)}), {2, 3, 1},
                    {1.25, -0.5, 2.75, 0.85, 0.95, 7.75}, which + ": without lengths every token is real");
        Check(module.PredictedShift() == 0.75f, "the shift is kept");
    }
    for (const float bad : {kNan, std::numeric_limits<float>::infinity()}) {
        const auto speak = [&](std::vector<float> values, size_t at) {
            values[at] = bad;
            DurationAverageModule module;
            module.SetSequenceLengthsAt(DurationAverageModule::kTokenLengthsSlot, Lengths({3, 2}, 3));
            return Host(module.ForwardInputs({Tensor(), Tensor(), Tensor(), Floats({2, 3}, values)}));
        };
        std::string refused;
        try {
            speak(p, 1);
        } catch (const std::domain_error& e) {
            refused = e.what();
        }
        Check(refused.find("Predicted holds values that are not finite") != std::string::npos,
              std::to_string(bad) + " on a real token is refused: " + refused);
        Check(speak(p, 5)[5] == 0.0f, std::to_string(bad) + " on a padded token is not read");
    }
}

template <typename Error>
bool Refused(const std::function<void()>& run) {
    try {
        run();
    } catch (const Error&) {
        return true;
    }
    return false;
}

void CheckRules() {
    const Tensor values = Floats({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
    const Tensor durations = Ints({2, 2}, {1, 3, 2, 2});
    const Tensor predicted = Floats({2, 2}, {1, 1, 1, 1});
    const auto refused = [&](const std::string& what, const std::vector<Tensor>& inputs) {
        Check(Refused<std::invalid_argument>([&] { DurationAverageModule m; m.ForwardInputs(inputs); }), what + " is refused");
    };
    DurationAverageModule module;
    module.ForwardInputs({values, Tensor(), durations, predicted});
    const auto grads = module.BackwardInputs(Floats({2, 2, 1}, {1, 1, 1, 1}));
    Check(grads.size() == 4 && std::all_of(grads.begin(), grads.end(), [](const Tensor& g) { return g.Shape().empty(); }),
          "no input gets a gradient");
    Check(module.InputCount() == 4 && module.SequenceLengthSlots() == 1, "four inputs, one lengths slot");

    refused("neither Values nor Predicted", {Tensor(), Tensor(), durations, Tensor()});
    refused("Values without Durations", {values, Tensor(), Tensor(), predicted});
    refused("three inputs", {values, Tensor(), durations});
    refused("Values of two numbers per frame", {Floats({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}), Tensor(), durations, Tensor()});
    refused("whole-number Values", {Ints({2, 2}, {1, 1, 1, 1}), Tensor(), durations, Tensor()});
    refused("Weights for other frames", {values, Floats({2, 3}, {1, 1, 1, 1, 1, 1}), durations, Tensor()});
    refused("Durations that are not whole numbers", {values, Tensor(), predicted, Tensor()});
    refused("Durations for another batch", {values, Tensor(), Ints({1, 2}, {1, 3}), Tensor()});
    refused("Durations with a last axis of 1", {values, Tensor(), Ints({2, 2, 1}, {1, 3, 2, 2}), Tensor()});
    refused("Predicted of two numbers per token", {Tensor(), Tensor(), Tensor(), Floats({2, 1, 2}, {1, 1, 1, 1})});
    Check(Refused<std::invalid_argument>([&] {
              DurationAverageModule m;
              m.SetSequenceLengthsAt(0, Lengths({3, 3}, 3));
              m.ForwardInputs({Tensor(), Tensor(), Tensor(), predicted});
          }), "token lengths of another shape are refused");
    Check(Refused<std::invalid_argument>([&] { DurationAverageModule m; m.Forward(values); }), "one input is refused");
    Check(Refused<std::out_of_range>([&] { DurationAverageModule m; m.SetSequenceLengthsAt(1, nullptr); }),
          "a second lengths slot is refused");
    DurationAverageModule shifted;
    shifted.SetPredictedShift(1.0f);
    Check(Refused<std::invalid_argument>([&] { shifted.SetPredictedShift(kNan); }) && shifted.PredictedShift() == 1.0f,
          "a shift that is not a number is refused");
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_duration_average")) return 1;
    try {
        const auto path = FixturePath(argv[0]);
        std::ifstream in(path);
        Check(static_cast<bool>(in), "cannot open " + path.string());
        if (in) CheckCases(json::parse(in));
        CheckRoundTrip();
        CheckPredicted();
        CheckRules();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf("worst difference from PyTorch: %.3g\n", g_worst);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed" << std::endl;
        return 1;
    }
    std::cout << "Duration Average: all checks passed" << std::endl;
    return 0;
}
