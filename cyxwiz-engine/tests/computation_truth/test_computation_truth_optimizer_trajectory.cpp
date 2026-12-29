// 50-step optimizer trajectories against PyTorch, in which epsilon matters
// (TOFIX228 1.4, ORA-03). The 3-step fixtures in training_core_pytorch.json
// use gradients of 0.1 to 1: there a 1000x wrong epsilon passes. Here every
// optimizer runs 50 steps on a 4x5 parameter with gradients from 1e-8 to 1e-4
// ("tiny") and with exact zeros (whole steps, a column that never gets a
// gradient: "zeros"), in float32 and float64, and is compared at steps 1, 5,
// 10, 25 and 50. Its state is exported after step 25 and imported into a new
// optimizer, which finishes the run (the state carries all of it).
//
// Each case with an epsilon is also run with epsilon x10 and must then miss
// the fixture: the case can catch a wrong epsilon on this Engine, not only in
// the generator. Float64 cases run where the device has float64.
//
// Fixture: computation_truth/fixtures/optimizer_trajectory_pytorch.json
// (reference/generate_optimizer_trajectory_fixtures.py).

#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/dense.h>
#include <cyxwiz/optimizers/adaptive.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/tensor.h>

#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cyxwiz/optimizers/lr_warmup.h>
#include <limits>
#include <stdexcept>
#include <cyxwiz/optimizers/lamb.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::Tensor;
using Params = std::map<std::string, Tensor>;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

void CheckDenseOptimizers() {
    using Type = cyxwiz::OptimizerType;
    const std::vector<Type> kinds = {Type::Lion, Type::Adamax, Type::RAdam, Type::Adafactor,
                                     Type::Muon, Type::ASGD, Type::Rprop, Type::LARS};
    const float data[] = {0, 1, -0.25f, 0.5f, 2, -3};
    for (const auto type : kinds) {
        const std::string name = cyxwiz::GetDenseOptimizerSpec(type).name;
        auto optimizer = cyxwiz::CreateOptimizer(type, 0.02);
        Params params{{"w", Tensor({2, 3}, data)}, {"bias", Tensor::Ones({3})}};
        Params grads{{"w", Tensor::Ones({2, 3})}};
        optimizer->Step(params, grads);
        const float first = params.at("w").ReadData<float>()[0];
        if (type == Type::Lion || type == Type::Rprop || type == Type::RAdam)
            Check(std::abs(first + 0.02f) < 1e-6f, name + " first update");
        cyxwiz::OptimizerState state;
        std::string error;
        Check(optimizer->ExportState(state, error), name + " exports state");
        Check(state.optimizer_type == name && state.step_count == 1 && !state.tensors.count("updates/bias"),
              name + " skips absent gradients");
        if (type == Type::Adafactor) {
            Check(state.tensors.at("first_moment/w").Shape() == std::vector<size_t>{2, 1} &&
                  state.tensors.at("second_moment/w").Shape() == std::vector<size_t>{1, 3},
                  "Adafactor saves only row and column statistics");
        }
        if (type == Type::ASGD)
            Check(state.tensors.at("first_moment/w").ReadData<float>()[0] == first, "ASGD initializes the average");
        auto resumed = cyxwiz::CreateOptimizer(type, 0.02);
        Check(resumed->ImportState(state, error), name + " imports state");
        Params copy = params;
        auto invalid = state;
        invalid.tensors.erase("first_moment/w");
        Check(!resumed->ImportState(invalid, error), name + " refuses incomplete state");
        invalid = state;
        const int steps = 2;
        invalid.tensors.at("updates/w") = Tensor({1}, &steps, cyxwiz::DataType::Int32);
        Check(!resumed->ImportState(invalid, error), name + " refuses a parameter count past the global step");
        grads["w"] = Tensor({2, 3}, data);
        grads["bias"] = Tensor::Ones({3});
        optimizer->Step(params, grads);
        resumed->Step(copy, grads);
        for (const auto& [key, value] : params) {
            const auto* actual = copy.at(key).ReadData<float>();
            const auto* expected = value.ReadData<float>();
            for (size_t i = 0; i < value.NumElements(); ++i)
                Check(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) < 1e-6f,
                      name + " failed import is transactional, resumed " + key);
        }
        grads["w"] = Tensor::Ones({3, 2});
        bool refused = false;
        try {
            resumed->Step(copy, grads);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused && resumed->GetStepCount() == 2, name + " rejects mismatched shapes before updates");
    }
}

void CheckDenseBoundaries() {
    using Type = cyxwiz::OptimizerType;
    using cyxwiz::DenseOptimizer;
    // The true result fits Float32 even though intermediate products can overflow.
    const auto first = [](cyxwiz::Optimizer& opt, float p, float g, double expected, const char* what) {
        const float start[] = {p, 0};
        const float gradient[] = {g, 0};
        Params weights{{"w", Tensor({1, 2}, start)}};
        opt.Step(weights, {{"w", Tensor({1, 2}, gradient)}});
        const auto* result = weights.at("w").ReadData<float>();
        Check(std::abs(result[0] - expected) <= 1e-7 + 3e-6 * std::abs(expected) && result[1] == 0, what);
    };
    DenseOptimizer adamax(Type::Adamax, 2, {{"beta1", 0.5}});
    first(adamax, 0, 2e38f, -2, "Adamax divides before scaling a large first moment");
    DenseOptimizer muon(Type::Muon, 1, {{"ns_steps", 1}});
    first(muon, 0, 1e22f, -(3.4445 - 4.775 + 2.0315), "Muon normalizes a large row");
    DenseOptimizer lars(Type::LARS, 1, {{"trust_coefficient", 0.1}});
    first(lars, 1, 2e19f, 0.9, "LARS large norm");
    cyxwiz::LAMBOptimizer lamb(0.1, 0.9, 0.999, 1e-6, 0);
    first(lamb, 2e19f, 1, 1.8e19, "LAMB large norm");

    // The first parameter is new and the second has already stepped. A rate
    // that underflows only on the second must leave both parameters untouched.
    DenseOptimizer asgd(Type::ASGD, 1, {{"lambd", 1}, {"power", 200}});
    Params params{{"a", Tensor::Ones({1})}, {"b", Tensor::Ones({1})}};
    const Params grads{{"a", Tensor::Ones({1})}, {"b", Tensor::Ones({1})}};
    asgd.Step(params, {{"b", grads.at("b")}});
    bool rejected = false;
    try {
        asgd.Step(params, grads);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    cyxwiz::OptimizerState state;
    std::string error;
    Check(rejected && asgd.GetStepCount() == 1 && asgd.ExportState(state, error) &&
          !state.tensors.count("updates/a") && params.at("a").ReadData<float>()[0] == 1 &&
          params.at("b").ReadData<float>()[0] == -1, "ASGD refuses an underflowing eta before the first write");
    DenseOptimizer large(Type::ASGD, 1e-21, {{"lambd", 1e20}});
    Check(large.ExportState(state, error), "ASGD valid state");
    state.learning_rate = 1e20;
    Check(!large.ImportState(state, error) && large.GetLearningRate() == 1e-21,
          "ASGD rejects a restored rate whose shrinkage would overflow");
    large.SetLearningRate(0);
    first(large, 2e19f, 1, 2e19, "ASGD preserves weights at zero rate");
}

void CheckBoundaries() {
    CheckDenseOptimizers();
    CheckDenseBoundaries();
    using namespace cyxwiz;
    constexpr int last = (std::numeric_limits<int>::max)();
    const float one = 1, quarter = 0.25f;
    const Params gradients{{"weight", Tensor({1}, &quarter, DataType::Float32)}};
    for (auto type : {OptimizerType::SGD, OptimizerType::Adam, OptimizerType::AdamW, OptimizerType::NAdam,
                      OptimizerType::RMSprop, OptimizerType::AdaGrad, OptimizerType::Adadelta, OptimizerType::LAMB}) {
        auto opt = CreateOptimizer(type, 0.1);
        Params params{{"weight", Tensor({1}, &one, DataType::Float32)}};
        opt->Step(params, gradients);
        OptimizerState state;
        std::string error;
        Check(opt->ExportState(state, error), "export before overflow test");
        const auto label = state.optimizer_type;
        auto invalid = state;
        invalid.learning_rate = 1e100;
        Check(!opt->ImportState(invalid, error) && opt->GetLearningRate() == state.learning_rate,
              label + " refused an unrepresentable checkpoint rate transactionally");
        if (type == OptimizerType::NAdam) {
            // Computing the following Mu at INT_MAX must not overflow step + 1.
            const int penultimate = last - 1;
            state.step_count = penultimate;
            state.tensors.at("parameter_step/weight") = Tensor({1}, &penultimate, DataType::Int32);
            Check(opt->ImportState(state, error), "NAdam restored penultimate step");
            opt->Step(params, gradients);
            Check(opt->GetStepCount() == last && std::isfinite(params.at("weight").ReadData<float>()[0]),
                  "NAdam last representable update is finite");
            Check(opt->ExportState(state, error), "NAdam exported final state");
        }
        state.step_count = last;
        Check(opt->ImportState(state, error), label + " restored last step");
        const float before = params.at("weight").ReadData<float>()[0];
        bool called = false, rejected = false;
        try {
            opt->StepEach(params, gradients, [&](const std::string&, Tensor&) { called = true; });
        } catch (const std::overflow_error&) {
            rejected = true;
        }
        Check(rejected && !called && opt->GetStepCount() == last && params.at("weight").ReadData<float>()[0] == before,
              label + " refused count overflow before modifying weights");
        OptimizerState after;
        Check(opt->ExportState(after, error) && state.tensors.size() == after.tensors.size(),
              label + " exported unchanged state");
        for (const auto& [key, tensor] : state.tensors) {
            const auto& saved = after.tensors.at(key);
            Check(tensor.NumBytes() == saved.NumBytes() &&
                      std::memcmp(tensor.ReadData(), saved.ReadData(), tensor.NumBytes()) == 0,
                  label + " preserved state " + key);
        }
    }
    auto invalid = [](auto construct, const char* label) {
        try {
            construct();
            Check(false, label);
        } catch (const std::invalid_argument&) {}
    };
    invalid([] { AdamOptimizer opt(0.01, 0.9, 1.0 - 1e-10); }, "Adam beta2 rounded to 1");
    invalid([] { AdamWOptimizer opt(0.01, 0.9, 0.99, 1e-100); }, "AdamW epsilon rounded to zero");
    invalid([] { NAdamOptimizer opt(0.01, 1.0 - 1e-10); }, "NAdam beta1 rounded to 1");
    invalid([] { SGDOptimizer opt(1e100); }, "SGD learning rate overflow");
    invalid([] { SGDOptimizer opt(0.1, 1e-100); }, "SGD momentum rounded to zero");
    invalid([] { AdaGradOptimizer opt(0.01, 1e-100); }, "Adagrad epsilon rounded to zero");
    invalid([] { RMSpropOptimizer opt(0.01, 0.9, 1e100); }, "RMSprop epsilon overflow");
    invalid([] { SGDOptimizer opt(1e-100); }, "SGD learning rate rounded to zero");
    invalid([] { AdamOptimizer opt(std::numeric_limits<double>::quiet_NaN()); }, "NaN learning rate");
    invalid([] { RMSpropOptimizer opt(0.1, 1.0 - 1e-10); }, "RMSprop alpha rounded to one");
    SGDOptimizer gd(0.1, 0.0);
    Params params{{"weight", Tensor({1}, &one, DataType::Float32)}};
    gd.Step(params, gradients);
    Check(std::abs(params.at("weight").ReadData<float>()[0] - 0.975f) < 1e-6f, "plain gradient descent");
    gd.SetLearningRate(0.0);
    gd.Step(params, gradients);
    Check(std::abs(params.at("weight").ReadData<float>()[0] - 0.975f) < 1e-6f, "zero scheduled rate");
    invalid([&] { gd.SetLearningRate(-0.1); gd.Step(params, gradients); }, "negative scheduled learning rate");
    Check(gd.GetStepCount() == 2, "invalid scheduled rate did not advance the step");
    // Two individually valid Float32 settings can still overflow together.
    invalid([] { AdamWOptimizer opt(1e20, 0.9, 0.999, 1e-8, 1e20); }, "AdamW decay product overflow");
    AdamWOptimizer decay(0.01, 0.9, 0.999, 1e-8, 1e20);
    Params weights{{"weight", Tensor({1}, &one, DataType::Float32)}};
    const Params zeros{{"weight", Tensor::Zeros({1}, DataType::Float32)}};
    OptimizerState saved;
    std::string decay_error;
    Check(decay.ExportState(saved, decay_error), "valid AdamW state");
    saved.learning_rate = 1e20;
    Check(!decay.ImportState(saved, decay_error) && decay.GetLearningRate() == 0.01,
          "AdamW refused imported decay overflow");
    decay.SetLearningRate(1e20);
    invalid([&] { decay.Step(weights, zeros); }, "AdamW scheduled decay product overflow");
    Check(decay.GetStepCount() == 0 && weights.at("weight").ReadData<float>()[0] == one &&
              !decay.ExportState(saved, decay_error), "AdamW refused overflow before mutation and export");
    decay.SetLearningRate(1e-21);
    decay.Step(weights, zeros);
    Check(std::abs(weights.at("weight").ReadData<float>()[0] - 0.9f) < 1e-6f, "AdamW recovery");

    LRWarmup warmup(std::make_unique<SGDOptimizer>(0.1), 2);
    LRWarmupState snapshot;
    std::string error;
    Check(warmup.ExportState(snapshot, error), "warmup initial state");
    snapshot.current_step = last;
    snapshot.optimizer_state.learning_rate = snapshot.base_learning_rate;
    Check(warmup.ImportState(snapshot, error), "warmup restored last counter");
    try {
        warmup.Step(params, gradients);
        Check(false, "warmup counter overflow was accepted");
    } catch (const std::overflow_error&) {
        Check(warmup.GetOptimizer()->GetStepCount() == 0, "warmup refused before wrapped step");
    }
}

// Optional timing mode. No graph setup, random generation, transfers or
// correctness assertions inside the timed region. Synchronize each sample.
void Benchmark(const char* name, cyxwiz::Optimizer& opt, int steps_per_sample = 20) {
    Params params, gradients;
    for (int i = 0; i < 8; ++i) {
        const auto key = "layer" + std::to_string(i) + ".weight";
        params.emplace(key, Tensor::Ones({128, 128}, cyxwiz::DataType::Float32));
        gradients.emplace(key, Tensor::Ones({128, 128}, cyxwiz::DataType::Float32));
    }
    for (int i = 0; i < 5; ++i) opt.Step(params, gradients);
    af::sync();
    std::vector<double> samples;
    for (int rep = 0; rep < 7; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < steps_per_sample; ++i) opt.Step(params, gradients);
        af::sync();
        const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
        samples.push_back(us.count() / steps_per_sample);
    }
    std::sort(samples.begin(), samples.end());
    const float value = params.begin()->second.ReadData<float>()[0];
    Check(std::isfinite(value) && value < 1 && opt.GetStepCount() == 5 + 7 * steps_per_sample, name);
    std::printf("bench %s median_us %.3f min %.3f max %.3f value %.9g\n", name, samples[3],
                samples.front(), samples.back(), value);
    std::fflush(stdout);
}

void BenchmarkSteps() {
    cyxwiz::SGDOptimizer gd(0.001, 0), sgd(0.001, 0.9), nesterov(0.001, 0.9, 0.01, true);
    cyxwiz::AdamOptimizer adam(0.001);
    cyxwiz::AdamWOptimizer adamw(0.001);
    cyxwiz::NAdamOptimizer nadam(0.001);
    cyxwiz::RMSpropOptimizer rms(0.001, 0.99, 1e-8, 0.9);
    cyxwiz::AdaGradOptimizer adagrad(0.001);
    Benchmark("GD", gd);
    Benchmark("SGD", sgd);
    Benchmark("Nesterov", nesterov);
    Benchmark("Adam", adam);
    Benchmark("AdamW", adamw);
    Benchmark("NAdam", nadam);
    Benchmark("RMSprop", rms);
    Benchmark("Adagrad", adagrad);
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "optimizer_trajectory_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return CYXWIZ_OPTIMIZER_TRAJECTORY_FIXTURE;
}

std::unique_ptr<cyxwiz::Optimizer> MakeOptimizer(const std::string& name, const json& h, double epsilon_scale) {
    const auto get = [&h](const char* key) { return h.at(key).get<double>(); };
    if (name == "sgd_momentum") return std::make_unique<cyxwiz::SGDOptimizer>(get("learning_rate"), get("momentum"));
    if (name == "sgd_nesterov_decay")
        return std::make_unique<cyxwiz::SGDOptimizer>(get("learning_rate"), get("momentum"), get("weight_decay"), true);
    if (name == "adam")
        return std::make_unique<cyxwiz::AdamOptimizer>(get("learning_rate"), get("beta1"), get("beta2"),
                                                       get("epsilon") * epsilon_scale);
    if (name == "adamw")
        return std::make_unique<cyxwiz::AdamWOptimizer>(get("learning_rate"), get("beta1"), get("beta2"),
                                                        get("epsilon") * epsilon_scale, get("weight_decay"));
    if (name == "nadam")
        return std::make_unique<cyxwiz::NAdamOptimizer>(get("learning_rate"), get("beta1"), get("beta2"),
                                                        get("epsilon") * epsilon_scale);
    if (name == "rmsprop")
        return std::make_unique<cyxwiz::RMSpropOptimizer>(get("learning_rate"), get("alpha"),
                                                          get("epsilon") * epsilon_scale, get("momentum"));
    if (name == "adagrad")
        return std::make_unique<cyxwiz::AdaGradOptimizer>(get("learning_rate"), get("epsilon") * epsilon_scale);
    if (name == "adadelta") {
        auto optimizer = std::make_unique<cyxwiz::AdadeltaOptimizer>(get("rho"), get("epsilon") * epsilon_scale);
        optimizer->SetLearningRate(get("learning_rate"));
        return optimizer;
    }
    if (name == "lamb")
        return std::make_unique<cyxwiz::LAMBOptimizer>(get("learning_rate"), get("beta1"), get("beta2"),
                                                       get("epsilon") * epsilon_scale, get("weight_decay"));
    using Type = cyxwiz::OptimizerType;
    static const std::map<std::string, Type> dense{
        {"lion", Type::Lion}, {"adamax", Type::Adamax}, {"radam", Type::RAdam}, {"adafactor", Type::Adafactor},
        {"muon", Type::Muon}, {"asgd", Type::ASGD}, {"rprop", Type::Rprop}, {"lars", Type::LARS}};
    const auto kind = dense.find(name);
    if (kind == dense.end()) return nullptr;
    auto options = h.get<cyxwiz::DenseOptions>();
    options.erase("learning_rate");
    if (options.count("epsilon")) options.at("epsilon") *= epsilon_scale;
    return std::make_unique<cyxwiz::DenseOptimizer>(kind->second, get("learning_rate"), options);
}

Tensor MakeTensor(const std::vector<size_t>& shape, const std::vector<double>& values, bool float64) {
    if (float64) return Tensor(shape, values.data(), cyxwiz::DataType::Float64);
    std::vector<float> narrow(values.size());
    std::transform(values.begin(), values.end(), narrow.begin(), [](double v) { return static_cast<float>(v); });
    return Tensor(shape, narrow.data(), cyxwiz::DataType::Float32);
}

std::vector<double> Read(const Tensor& tensor) {
    std::vector<double> out(tensor.NumElements());
    if (tensor.GetDataType() == cyxwiz::DataType::Float64) {
        const double* data = tensor.ReadData<double>();
        std::copy(data, data + out.size(), out.begin());
    } else {
        const float* data = tensor.ReadData<float>();
        std::copy(data, data + out.size(), out.begin());
    }
    return out;
}

// max over elements of |a - e| / (atol + rtol |e|); above 1 is a miss.
double Excess(const std::vector<double>& actual, const std::vector<double>& expected, double atol, double rtol) {
    double worst = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double diff = std::abs(actual[i] - expected[i]);
        const double excess = std::isfinite(actual[i]) ? diff / (atol + rtol * std::abs(expected[i])) : 1e300;
        worst = std::max(worst, excess);
    }
    return worst;
}

struct Trajectory {
    double worst = 0.0;    // over every checkpoint, in tolerances
    double max_abs = 0.0;
    int worst_step = 0;
    std::string error;
};

// Runs a case to the end. With resume_after > 0 the state is exported after
// that step and a new optimizer imports it and finishes.
Trajectory Run(const json& c, const json& stream, double epsilon_scale, int resume_after) {
    Trajectory result;
    const bool float64 = c.at("dtype").get<std::string>() == "float64";
    const auto shape = stream.at("shape").get<std::vector<size_t>>();
    const double atol = c.at("tolerance").at("atol").get<double>();
    const double rtol = c.at("tolerance").at("rtol").get<double>();
    const std::string name = c.at("optimizer").get<std::string>();
    auto optimizer = MakeOptimizer(name, c.at("hyperparameters"), epsilon_scale);
    if (!optimizer) {
        result.error = "no Engine optimizer for " + name;
        return result;
    }
    Params parameters{{"weight", MakeTensor(shape, stream.at("initial_parameter").get<std::vector<double>>(), float64)}};
    const auto& gradients = stream.at("gradients");
    const auto& expected = c.at("expected");
    for (size_t index = 0; index < gradients.size(); ++index) {
        const int step = static_cast<int>(index) + 1;
        const Params gradient{{"weight", MakeTensor(shape, gradients.at(index).get<std::vector<double>>(), float64)}};
        optimizer->ZeroGrad();
        optimizer->Step(parameters, gradient);
        const Tensor& weight = parameters.at("weight");
        if (step == 1 && weight.GetDataType() != (float64 ? cyxwiz::DataType::Float64 : cyxwiz::DataType::Float32)) {
            result.error = std::string("the step changed the parameter's type from ") + (float64 ? "float64" : "float32");
            return result;
        }
        const std::string key = std::to_string(step);
        if (expected.contains(key)) {
            auto compare = [&](const Tensor& value, const json& reference, const std::string& label) {
                const auto actual = Read(value);
                const auto target = reference.get<std::vector<double>>();
                if (value.Shape() != shape || target.size() != actual.size()) {
                    result.error = label + " shape mismatch at step " + key;
                    return;
                }
                for (size_t i = 0; i < actual.size(); ++i) {
                    if (!std::isfinite(actual[i]) || !std::isfinite(target[i])) {
                        result.error = label + " nonfinite at step " + key;
                        return;
                    }
                    result.max_abs = std::max(result.max_abs, std::abs(actual[i] - target[i]));
                }
                const double excess = Excess(actual, target, atol, rtol);
                if (excess > result.worst) {
                    result.worst = excess;
                    result.worst_step = step;
                }
            };
            compare(weight, expected.at(key), "weight");
            if (name == "asgd") {
                // ASGD's public parameters are live weights. Check the
                // separate average against torch's ax across the restart.
                cyxwiz::OptimizerState state;
                if (!optimizer->ExportState(state, result.error)) return result;
                compare(state.tensors.at("first_moment/weight"), c.at("expected_average").at(key), "average");
            }
            if (!result.error.empty()) return result;
        }
        if (step == resume_after) {
            cyxwiz::OptimizerState state;
            std::string error;
            if (!optimizer->ExportState(state, error)) {
                result.error = "state export after step " + key + ": " + error;
                return result;
            }
            optimizer = MakeOptimizer(name, c.at("hyperparameters"), epsilon_scale);
            if (!optimizer->ImportState(state, error)) {
                result.error = "state import after step " + key + ": " + error;
                return result;
            }
        }
    }
    return result;
}

}  // namespace

int RunAll(int argc, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_optimizer_trajectory")) return EXIT_FAILURE;
    if (argc > 1 && std::string(argv[1]) == "--benchmark") {
        BenchmarkSteps();
        return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc > 1 && std::string(argv[1]) == "--benchmark-adam") {
        // Longer samples for noisy devices. Plain GD is the launch-cost control.
        cyxwiz::SGDOptimizer gd(0.001, 0);
        cyxwiz::AdamOptimizer adam(0.001);
        cyxwiz::AdamWOptimizer adamw(0.001);
        Benchmark("GD", gd, 200);
        Benchmark("Adam", adam, 200);
        Benchmark("AdamW", adamw, 200);
        return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 1) CheckBoundaries();
    std::ifstream in(FixturePath(argv[0]));
    if (!in) {
        std::printf("FAIL: no fixture at %s\n", FixturePath(argv[0]).string().c_str());
        return EXIT_FAILURE;
    }
    const json fixture = json::parse(in);
    const bool has_double = cyxwiz::test::DeviceComputesInDouble();
    // One case only: test_computation_truth_optimizer_trajectory <case name>
    const std::string only = argc > 1 ? argv[1] : "";
    size_t checked = 0, skipped = 0, refused = 0, epsilon_checked = 0;
    for (const auto& [case_name, c] : fixture.at("cases").items()) {
        if (!only.empty() && case_name != only) continue;
        if (c.at("dtype").get<std::string>() == "float64" && !has_double) {
            ++skipped;
            continue;
        }
        const json& stream = fixture.at("streams").at(c.at("stream").get<std::string>());
        Trajectory run;
        try {
            run = Run(c, stream, 1.0, c.at("resume_after").get<int>());
        } catch (const std::exception& e) {
            // The Engine's optimizers train float32 parameters and refuse
            // float64 by name; that is reported, not passed. Anything else fails.
            const std::string what = e.what();
            if (c.at("dtype").get<std::string>() == "float64" && what.find("requires Float32") != std::string::npos) {
                std::printf("  %-36s refused float64: %s\n", case_name.c_str(), what.c_str());
                ++refused;
                continue;
            }
            run.error = what;
        }
        if (!run.error.empty()) {
            Check(false, case_name + ": " + run.error);
            continue;
        }
        Check(run.worst <= 1.0, case_name + ": step " + std::to_string(run.worst_step) + " is " +
                                    std::to_string(run.worst) + " tolerances from PyTorch");
        std::printf("  %-36s worst %.3g tolerances (step %d), max abs %.9g\n",
                    case_name.c_str(), run.worst, run.worst_step, run.max_abs);
        std::fflush(stdout);
        ++checked;
        if (c.contains("epsilon_x10_tolerances")) {
            const Trajectory wrong = Run(c, stream, 10.0, 0);
            Check(wrong.error.empty() && wrong.worst > 10.0,
                  case_name + ": with epsilon x10 the run stays within " + std::to_string(wrong.worst) +
                      " tolerances; the case cannot catch a wrong epsilon here");
            ++epsilon_checked;
        }
    }
    Check(checked > 0, "no case ran");
    std::string skipped_note =
        skipped ? ", " + std::to_string(skipped) + " float64 cases skipped: no float64 here" : std::string();
    if (refused) skipped_note += ", " + std::to_string(refused) + " float64 cases refused by the Engine";
    if (failures == 0)
        std::printf("Optimizer trajectories match PyTorch %s: %zu cases of %d steps (%zu also caught a 10x "
                    "epsilon)%s\n",
                    fixture.at("oracle").at("version").get<std::string>().c_str(), checked,
                    fixture.at("steps").get<int>(), epsilon_checked, skipped_note.c_str());
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char** argv) {
    try {
        return RunAll(argc, argv);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
