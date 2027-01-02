#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "algorithms/arrayfire_backend_utils.h"
#include <cyxwiz/memory_manager.h>
#include <cyxwiz/optimizer.h>
#include <cyxwiz/tensor.h>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <arrayfire.h>

TEST_CASE("SGD optimizer creation", "[optimizer]") {
    auto opt = cyxwiz::CreateOptimizer(cyxwiz::OptimizerType::SGD, 0.01);
    REQUIRE(opt != nullptr);
    REQUIRE(opt->GetLearningRate() == 0.01);
}

TEST_CASE("Adam optimizer creation", "[optimizer]") {
    auto opt = cyxwiz::CreateOptimizer(cyxwiz::OptimizerType::Adam, 0.001);
    REQUIRE(opt != nullptr);
}

TEST_CASE("SGD optimizer updates parameters", "[optimizer]") {
    float param_data[] = {1.0f, -2.0f};
    float grad_data[] = {0.5f, -1.0f};

    std::map<std::string, cyxwiz::Tensor> params;
    std::map<std::string, cyxwiz::Tensor> grads;
    params.emplace("w", cyxwiz::Tensor({2}, param_data, cyxwiz::DataType::Float32));
    grads.emplace("w", cyxwiz::Tensor({2}, grad_data, cyxwiz::DataType::Float32));

    cyxwiz::SGDOptimizer opt(0.1);
    opt.Step(params, grads);

    const float* updated = params.at("w").Data<float>();
    REQUIRE(updated[0] > 0.949f);
    REQUIRE(updated[0] < 0.951f);
    REQUIRE(updated[1] > -1.901f);
    REQUIRE(updated[1] < -1.899f);
}

TEST_CASE("SGD weight decay and Nesterov momentum match torch.optim.SGD", "[optimizer][truth]") {
    // torch 2.10.0: p = [1, -2, 0.5], lr 0.1, three steps with these gradients:
    //   for g in grads: p.grad = g; optimizer.step()
    const std::vector<std::vector<float>> grads = {{0.5f, -1.0f, 0.25f}, {0.1f, 0.2f, -0.3f}, {-0.4f, 0.05f, 0.6f}};
    struct Case {
        const char* name;
        double momentum, weight_decay;
        bool nesterov;
        float expected[3];
    };
    const Case cases[] = {
        {"momentum 0.9, weight decay 0.01, Nesterov", 0.9, 0.01, true, {0.86946553f, -1.70468664f, 0.377456427f}},
        {"momentum 0.9, weight decay 0.01", 0.9, 0.01, false, {0.880094767f, -1.76114941f, 0.426512361f}},
        {"weight decay 0.1, no momentum", 0.0, 0.1, false, {0.951394022f, -1.86738801f, 0.430346996f}},
        {"momentum 0.5, Nesterov", 0.5, 0.0, true, {0.948750019f, -1.85500002f, 0.415625036f}},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        float start[] = {1.0f, -2.0f, 0.5f};
        std::map<std::string, cyxwiz::Tensor> params;
        params.emplace("w", cyxwiz::Tensor({3}, start, cyxwiz::DataType::Float32));
        cyxwiz::SGDOptimizer opt(0.1, c.momentum, c.weight_decay, c.nesterov);
        for (const auto& g : grads) {
            std::map<std::string, cyxwiz::Tensor> step;
            step.emplace("w", cyxwiz::Tensor({3}, g.data(), cyxwiz::DataType::Float32));
            opt.Step(params, step);
        }
        const float* got = params.at("w").Data<float>();
        for (int i = 0; i < 3; ++i) REQUIRE(got[i] == Catch::Approx(c.expected[i]).margin(2e-6));
    }

    // A tensor named as taking no decay is stepped as without decay.
    float start[] = {1.0f, -2.0f, 0.5f};
    std::map<std::string, cyxwiz::Tensor> params, step;
    params.emplace("bias", cyxwiz::Tensor({3}, start, cyxwiz::DataType::Float32));
    step.emplace("bias", cyxwiz::Tensor({3}, grads[0].data(), cyxwiz::DataType::Float32));
    cyxwiz::SGDOptimizer skipping(0.1, 0.0, 0.1);
    skipping.SetNoDecayParameters({"bias"});
    skipping.Step(params, step);
    REQUIRE(params.at("bias").Data<float>()[0] == Catch::Approx(0.95f).margin(1e-6));

    REQUIRE_THROWS_AS(cyxwiz::SGDOptimizer(0.1, 0.0, 0.0, true), std::invalid_argument);
    REQUIRE_THROWS_AS(cyxwiz::SGDOptimizer(0.1, 0.9, -0.1), std::invalid_argument);

    // A state saved before these settings (momentum only) still loads into a plain SGD,
    // and a state with Nesterov does not load into one without.
    cyxwiz::SGDOptimizer plain(0.1, 0.9), nesterov(0.1, 0.9, 0.0, true);
    cyxwiz::OptimizerState saved;
    std::string error;
    REQUIRE(plain.ExportState(saved, error));
    REQUIRE(saved.hyperparameters == std::map<std::string, double>{{"momentum", 0.9}});
    REQUIRE(plain.ImportState(saved, error));
    REQUIRE_FALSE(nesterov.ImportState(saved, error));
}

// Every optimizer that decays leaves the named parameters out, and the ones a
// layer keeps out (a learned scale) join those already set.
TEST_CASE("Named parameters take no weight decay", "[optimizer][truth]") {
    const float start[] = {1.0f, -2.0f, 0.5f}, gradient[] = {0.2f, -0.1f, 0.3f};
    using Tensors = std::map<std::string, cyxwiz::Tensor>;
    const auto stepped = [&](cyxwiz::Optimizer& optimizer) {
        Tensors params, grads;
        for (const char* name : {"weight", "bias", "scale"}) {
            params.emplace(name, cyxwiz::Tensor({3}, start, cyxwiz::DataType::Float32));
            grads.emplace(name, cyxwiz::Tensor({3}, gradient, cyxwiz::DataType::Float32));
        }
        optimizer.Step(params, grads);
        std::map<std::string, std::vector<float>> out;
        for (const auto& [name, tensor] : params) {
            const float* values = tensor.ReadData<float>();
            out[name] = {values, values + 3};
        }
        return out;
    };
    using Make = std::function<std::unique_ptr<cyxwiz::Optimizer>(double)>;
    const std::vector<std::pair<std::string, Make>> optimizers = {
        {"SGD", [](double decay) { return std::make_unique<cyxwiz::SGDOptimizer>(0.1, 0.0, decay); }},
        {"AdamW", [](double decay) { return std::make_unique<cyxwiz::AdamWOptimizer>(0.1, 0.9, 0.999, 1e-8, decay); }},
        {"LAMB", [](double decay) { return std::make_unique<cyxwiz::LAMBOptimizer>(0.1, 0.9, 0.999, 1e-6, decay); }}};
    for (const auto& [name, make] : optimizers) {
        INFO(name);
        const auto decaying = make(0.5), plain = make(0.0), everything = make(0.5);
        decaying->SetNoDecayParameters({"bias"});
        decaying->AddNoDecayParameters({"scale"});
        REQUIRE(decaying->GetNoDecayParameters() == std::set<std::string>{"bias", "scale"});
        const auto got = stepped(*decaying), without = stepped(*plain), all = stepped(*everything);
        REQUIRE(got.at("bias") == without.at("bias"));
        REQUIRE(got.at("scale") == without.at("scale"));
        REQUIRE(got.at("weight") == all.at("weight"));
        REQUIRE(got.at("weight") != without.at("weight"));
    }
}

TEST_CASE("SGD validates the complete step before mutating parameters",
          "[optimizer][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float valid_gradient_values[] = {0.5f, -1.0f};
    const float invalid_gradient_values[] = {0.25f};
    std::map<std::string, cyxwiz::Tensor> params = {
        {"a", cyxwiz::Tensor(
                  {2}, parameter_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {2}, parameter_values, cyxwiz::DataType::Float32)},
    };
    const std::map<std::string, cyxwiz::Tensor> grads = {
        {"a", cyxwiz::Tensor(
                  {2}, valid_gradient_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {1}, invalid_gradient_values, cyxwiz::DataType::Float32)},
    };

    cyxwiz::SGDOptimizer optimizer(0.1, 0.9);
    REQUIRE_THROWS_AS(optimizer.Step(params, grads), std::invalid_argument);
    REQUIRE(optimizer.GetStepCount() == 0);
    const float* unchanged = params.at("a").ReadData<float>();
    REQUIRE(unchanged[0] == Catch::Approx(1.0f));
    REQUIRE(unchanged[1] == Catch::Approx(-2.0f));
}

TEST_CASE("Adaptive optimizers reject invalid hyperparameters",
          "[optimizer][truth]") {
    REQUIRE_THROWS_AS(
        cyxwiz::RMSpropOptimizer(-0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::RMSpropOptimizer(0.1, 1.1), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::RMSpropOptimizer(0.1, 0.9, -1.0e-8),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdaGradOptimizer(-0.1), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdaGradOptimizer(0.1, -1.0e-10),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdadeltaOptimizer(1.1), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdadeltaOptimizer(0.9, -1.0e-6),
        std::invalid_argument);
}

TEST_CASE("Adaptive optimizers preflight the complete step before mutation",
          "[optimizer][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float valid_gradient_values[] = {0.5f, -1.0f};
    const float invalid_gradient_values[] = {0.25f};
    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"a", cyxwiz::Tensor(
                  {2}, parameter_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {2}, parameter_values, cyxwiz::DataType::Float32)},
    };
    const std::map<std::string, cyxwiz::Tensor> gradients = {
        {"a", cyxwiz::Tensor(
                  {2}, valid_gradient_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {1}, invalid_gradient_values, cyxwiz::DataType::Float32)},
    };

    cyxwiz::RMSpropOptimizer optimizer(0.01, 0.9, 1.0e-8, 0.5);
    REQUIRE_THROWS_AS(
        optimizer.Step(parameters, gradients), std::invalid_argument);
    REQUIRE(optimizer.GetStepCount() == 0);
    const float* unchanged = parameters.at("a").ReadData<float>();
    REQUIRE(unchanged[0] == Catch::Approx(1.0f));
    REQUIRE(unchanged[1] == Catch::Approx(-2.0f));
    cyxwiz::OptimizerState state;
    std::string error;
    REQUIRE(optimizer.ExportState(state, error));
    REQUIRE(state.tensors.empty());
}

TEST_CASE("Adaptive optimizer state import is transactional",
          "[optimizer][checkpoint][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float gradient_values[] = {0.5f, -1.0f};
    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"weight", cyxwiz::Tensor(
                       {2}, parameter_values, cyxwiz::DataType::Float32)},
    };
    const std::map<std::string, cyxwiz::Tensor> gradients = {
        {"weight", cyxwiz::Tensor(
                       {2}, gradient_values, cyxwiz::DataType::Float32)},
    };
    cyxwiz::RMSpropOptimizer source(0.01, 0.9, 1.0e-8, 0.5);
    source.Step(parameters, gradients);
    cyxwiz::OptimizerState valid_state;
    std::string error;
    REQUIRE(source.ExportState(valid_state, error));

    cyxwiz::RMSpropOptimizer target(0.01, 0.9, 1.0e-8, 0.5);
    REQUIRE(target.ImportState(valid_state, error));
    auto invalid_state = valid_state;
    invalid_state.step_count = 99;
    invalid_state.tensors.erase("momentum_buffer/weight");
    REQUIRE_FALSE(target.ImportState(invalid_state, error));
    REQUIRE(error.find("incomplete") != std::string::npos);

    cyxwiz::OptimizerState preserved_state;
    REQUIRE(target.ExportState(preserved_state, error));
    REQUIRE(preserved_state.step_count == valid_state.step_count);
    REQUIRE(preserved_state.tensors.size() == valid_state.tensors.size());
}

TEST_CASE("LAMB rejects invalid hyperparameters", "[optimizer][truth]") {
    REQUIRE_THROWS_AS(
        cyxwiz::LAMBOptimizer(-0.001), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::LAMBOptimizer(0.001, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::LAMBOptimizer(0.001, 0.9, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::LAMBOptimizer(0.001, 0.9, 0.999, 0.0),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::LAMBOptimizer(0.001, 0.9, 0.999, 1.0e-6, -0.01),
        std::invalid_argument);
}

TEST_CASE("LAMB preflights the complete step before mutation",
          "[optimizer][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float valid_gradient_values[] = {0.5f, -1.0f};
    const float invalid_gradient_values[] = {0.25f};
    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"a", cyxwiz::Tensor(
                  {2}, parameter_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {2}, parameter_values, cyxwiz::DataType::Float32)},
    };
    const std::map<std::string, cyxwiz::Tensor> gradients = {
        {"a", cyxwiz::Tensor(
                  {2}, valid_gradient_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {1}, invalid_gradient_values, cyxwiz::DataType::Float32)},
    };

    cyxwiz::LAMBOptimizer optimizer;
    REQUIRE_THROWS_AS(
        optimizer.Step(parameters, gradients), std::invalid_argument);
    REQUIRE(optimizer.GetStepCount() == 0);
    const float* unchanged = parameters.at("a").ReadData<float>();
    REQUIRE(unchanged[0] == Catch::Approx(1.0f));
    REQUIRE(unchanged[1] == Catch::Approx(-2.0f));
    cyxwiz::OptimizerState state;
    std::string error;
    REQUIRE(optimizer.ExportState(state, error));
    REQUIRE(state.tensors.empty());
}

TEST_CASE("LAMB state import is transactional",
          "[optimizer][checkpoint][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float gradient_values[] = {0.5f, -1.0f};
    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"weight", cyxwiz::Tensor(
                       {2}, parameter_values, cyxwiz::DataType::Float32)},
    };
    const std::map<std::string, cyxwiz::Tensor> gradients = {
        {"weight", cyxwiz::Tensor(
                       {2}, gradient_values, cyxwiz::DataType::Float32)},
    };
    cyxwiz::LAMBOptimizer source(0.01, 0.9, 0.999, 1.0e-6, 0.02);
    source.Step(parameters, gradients);
    cyxwiz::OptimizerState valid_state;
    std::string error;
    REQUIRE(source.ExportState(valid_state, error));

    cyxwiz::LAMBOptimizer target(0.01, 0.9, 0.999, 1.0e-6, 0.02);
    REQUIRE(target.ImportState(valid_state, error));
    auto invalid_state = valid_state;
    invalid_state.step_count = 99;
    invalid_state.tensors.erase("second_moment/weight");
    REQUIRE_FALSE(target.ImportState(invalid_state, error));
    REQUIRE(error.find("incomplete") != std::string::npos);

    cyxwiz::OptimizerState preserved_state;
    REQUIRE(target.ExportState(preserved_state, error));
    REQUIRE(preserved_state.step_count == valid_state.step_count);
    REQUIRE(preserved_state.tensors.size() == valid_state.tensors.size());
}

TEST_CASE("Adam-family optimizers reject invalid hyperparameters",
          "[optimizer][truth]") {
    REQUIRE_THROWS_AS(cyxwiz::AdamOptimizer(-0.001), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdamOptimizer(0.001, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdamOptimizer(0.001, 0.9, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdamOptimizer(0.001, 0.9, 0.999, 0.0),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::AdamWOptimizer(0.001, 0.9, 0.999, 1.0e-8, -0.01),
        std::invalid_argument);
    REQUIRE_THROWS_AS(cyxwiz::NAdamOptimizer(-0.002), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::NAdamOptimizer(0.002, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::NAdamOptimizer(0.002, 0.9, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cyxwiz::NAdamOptimizer(0.002, 0.9, 0.999, 0.0),
        std::invalid_argument);
}

TEST_CASE("Adam family preflights the complete step before mutation",
          "[optimizer][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float valid_gradient_values[] = {0.5f, -1.0f};
    const float invalid_gradient_values[] = {0.25f};
    const auto make_parameters = [&]() {
        return std::map<std::string, cyxwiz::Tensor>{
            {"a", cyxwiz::Tensor(
                      {2}, parameter_values, cyxwiz::DataType::Float32)},
            {"b", cyxwiz::Tensor(
                      {2}, parameter_values, cyxwiz::DataType::Float32)},
        };
    };
    const std::map<std::string, cyxwiz::Tensor> gradients = {
        {"a", cyxwiz::Tensor(
                  {2}, valid_gradient_values, cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  {1}, invalid_gradient_values, cyxwiz::DataType::Float32)},
    };

    SECTION("AdamW rejects before decoupled weight decay") {
        auto parameters = make_parameters();
        cyxwiz::AdamWOptimizer optimizer(0.01, 0.9, 0.999, 1.0e-8, 0.1);
        REQUIRE_THROWS_AS(
            optimizer.Step(parameters, gradients), std::invalid_argument);
        REQUIRE(optimizer.GetStepCount() == 0);
        const float* unchanged = parameters.at("a").ReadData<float>();
        REQUIRE(unchanged[0] == Catch::Approx(1.0f));
        REQUIRE(unchanged[1] == Catch::Approx(-2.0f));
        cyxwiz::OptimizerState state;
        std::string error;
        REQUIRE(optimizer.ExportState(state, error));
        REQUIRE(state.tensors.empty());
    }

    SECTION("NAdam rejects before moment or schedule mutation") {
        auto parameters = make_parameters();
        cyxwiz::NAdamOptimizer optimizer;
        REQUIRE_THROWS_AS(
            optimizer.Step(parameters, gradients), std::invalid_argument);
        REQUIRE(optimizer.GetStepCount() == 0);
        const float* unchanged = parameters.at("a").ReadData<float>();
        REQUIRE(unchanged[0] == Catch::Approx(1.0f));
        REQUIRE(unchanged[1] == Catch::Approx(-2.0f));
        cyxwiz::OptimizerState state;
        std::string error;
        REQUIRE(optimizer.ExportState(state, error));
        REQUIRE(state.tensors.empty());
    }
}

TEST_CASE("AdamW and NAdam state imports are transactional",
          "[optimizer][checkpoint][truth]") {
    const float parameter_values[] = {1.0f, -2.0f};
    const float gradient_values[] = {0.5f, -1.0f};
    const auto make_parameters = [&]() {
        return std::map<std::string, cyxwiz::Tensor>{
            {"weight", cyxwiz::Tensor(
                           {2}, parameter_values,
                           cyxwiz::DataType::Float32)},
        };
    };
    const std::map<std::string, cyxwiz::Tensor> gradients = {
        {"weight", cyxwiz::Tensor(
                       {2}, gradient_values, cyxwiz::DataType::Float32)},
    };

    SECTION("AdamW") {
        auto parameters = make_parameters();
        cyxwiz::AdamWOptimizer source(0.01, 0.9, 0.999, 1.0e-8, 0.1);
        source.Step(parameters, gradients);
        cyxwiz::OptimizerState valid_state;
        std::string error;
        REQUIRE(source.ExportState(valid_state, error));
        REQUIRE(valid_state.optimizer_type == "AdamW");
        cyxwiz::AdamWOptimizer target(0.01, 0.9, 0.999, 1.0e-8, 0.1);
        REQUIRE(target.ImportState(valid_state, error));
        auto invalid_state = valid_state;
        invalid_state.step_count = 99;
        invalid_state.tensors.erase("second_moment/weight");
        REQUIRE_FALSE(target.ImportState(invalid_state, error));
        cyxwiz::OptimizerState preserved;
        REQUIRE(target.ExportState(preserved, error));
        REQUIRE(preserved.step_count == valid_state.step_count);
    }

    SECTION("NAdam") {
        auto parameters = make_parameters();
        cyxwiz::NAdamOptimizer source(0.01, 0.9, 0.999, 1.0e-8);
        source.Step(parameters, gradients);
        cyxwiz::OptimizerState valid_state;
        std::string error;
        REQUIRE(source.ExportState(valid_state, error));
        REQUIRE(valid_state.optimizer_type == "NAdam");
        cyxwiz::NAdamOptimizer target(0.01, 0.9, 0.999, 1.0e-8);
        REQUIRE(target.ImportState(valid_state, error));
        auto invalid_state = valid_state;
        invalid_state.step_count = 99;
        invalid_state.tensors.erase("mu_product/weight");
        REQUIRE_FALSE(target.ImportState(invalid_state, error));
        cyxwiz::OptimizerState preserved;
        REQUIRE(target.ExportState(preserved, error));
        REQUIRE(preserved.step_count == valid_state.step_count);
    }
}

TEST_CASE("Adam optimizer updates parameters", "[optimizer]") {
    float param_data[] = {1.0f, -2.0f};
    float grad_data[] = {0.5f, -1.0f};

    std::map<std::string, cyxwiz::Tensor> params;
    std::map<std::string, cyxwiz::Tensor> grads;
    params.emplace("w", cyxwiz::Tensor({2}, param_data, cyxwiz::DataType::Float32));
    grads.emplace("w", cyxwiz::Tensor({2}, grad_data, cyxwiz::DataType::Float32));

    cyxwiz::AdamOptimizer opt(0.001);
    opt.Step(params, grads);

    const float* updated = params.at("w").Data<float>();
    REQUIRE(updated[0] > 0.998f);
    REQUIRE(updated[0] < 1.0f);
    REQUIRE(updated[1] > -2.0f);
    REQUIRE(updated[1] < -1.998f);
}

TEST_CASE("Adam family preserves shaped moments on the first update", "[optimizer][adam-initialization]") {
    // Use distinct coordinates, signs and trailing singleton dimensions.
    // With these exact binary betas the first corrected moments are g and g^2.
    const std::vector<float> initial{1.f, -2.f, 0.5f, 3.f, -0.25f, 2.f};
    const std::vector<float> g{0.25f, -1.f, 2.f, -3.f, 0.03125f, 0.f};
    const std::vector<std::vector<size_t>> shapes{{2, 3}, {1, 3, 2}, {2, 1, 3, 1}};
    constexpr float lr = 0.125f, epsilon = 0.25f;
    const auto check = [&](cyxwiz::Optimizer& optimizer, float decay, float direction = 1.f) {
        std::map<std::string, cyxwiz::Tensor> params, grads;
        for (const auto& shape : shapes) {
            const auto name = std::to_string(shape.size());
            params.emplace(name, cyxwiz::Tensor(shape, initial.data(), cyxwiz::DataType::Float32));
            grads.emplace(name, cyxwiz::Tensor(shape, g.data(), cyxwiz::DataType::Float32));
        }
        optimizer.Step(params, grads);
        cyxwiz::OptimizerState state;
        std::string error;
        REQUIRE(optimizer.ExportState(state, error));
        REQUIRE(state.step_count == 1);
        for (const auto& shape : shapes) {
            const auto name = std::to_string(shape.size());
            CAPTURE(name, decay);
            const auto& value = params.at(name);
            const auto& first = state.tensors.at("first_moment/" + name);
            const auto& second = state.tensors.at("second_moment/" + name);
            REQUIRE(value.Shape() == shape);
            REQUIRE(first.Shape() == shape);
            REQUIRE(second.Shape() == shape);
            const float* updated = value.ReadData<float>();
            const float* m = first.ReadData<float>();
            const float* v = second.ReadData<float>();
            for (size_t i = 0; i < g.size(); ++i) {
                CAPTURE(i);
                REQUIRE(m[i] == 0.5f * g[i]);
                REQUIRE(v[i] == 0.25f * g[i] * g[i]);
                const float wanted = initial[i] * (1.f - lr * decay) -
                                     lr * direction * g[i] / (std::abs(g[i]) + epsilon);
                REQUIRE(updated[i] == Catch::Approx(wanted).margin(2e-6f));
            }
        }
    };
    cyxwiz::AdamOptimizer adam(lr, 0.5, 0.75, epsilon);
    check(adam, 0.f);
    cyxwiz::AdamWOptimizer adamw(lr, 0.5, 0.75, epsilon, 0.5);
    check(adamw, 0.5f);
    // The first Nesterov direction adds the scheduled share of m1 = g/2.
    const double mu1 = 0.5 * (1.0 - 0.5 * std::pow(0.96, 0.004));
    const double mu2 = 0.5 * (1.0 - 0.5 * std::pow(0.96, 0.008));
    cyxwiz::NAdamOptimizer nadam(lr, 0.5, 0.75, epsilon);
    check(nadam, 0.f, static_cast<float>(1.0 + 0.5 * mu2 / (1.0 - mu1 * mu2)));
}

TEST_CASE("Adam optimizer state resumes the exact next step", "[optimizer][checkpoint]") {
    float param_data[] = {1.0f, -2.0f};
    float grad_data[] = {0.5f, -1.0f};

    std::map<std::string, cyxwiz::Tensor> original_params;
    std::map<std::string, cyxwiz::Tensor> grads;
    original_params.emplace(
        "w", cyxwiz::Tensor({2}, param_data, cyxwiz::DataType::Float32));
    grads.emplace(
        "w", cyxwiz::Tensor({2}, grad_data, cyxwiz::DataType::Float32));

    cyxwiz::AdamOptimizer original(0.001, 0.9, 0.999, 1e-8);
    original.Step(original_params, grads);

    cyxwiz::OptimizerState state;
    std::string error;
    REQUIRE(original.ExportState(state, error));
    REQUIRE(error.empty());
    REQUIRE(state.optimizer_type == "Adam");
    REQUIRE(state.step_count == 1);
    REQUIRE(state.tensors.count("first_moment/w") == 1);
    REQUIRE(state.tensors.count("second_moment/w") == 1);
    REQUIRE(state.tensors.count("parameter_step/w") == 1);

    auto resumed_params = original_params;
    cyxwiz::AdamOptimizer resumed(0.001, 0.9, 0.999, 1e-8);
    REQUIRE(resumed.ImportState(state, error));
    REQUIRE(error.empty());
    REQUIRE(resumed.GetStepCount() == 1);

    auto legacy_state = state;
    legacy_state.tensors.erase("parameter_step/w");
    auto legacy_params = original_params;
    cyxwiz::AdamOptimizer legacy_resumed(0.001, 0.9, 0.999, 1e-8);
    REQUIRE(legacy_resumed.ImportState(legacy_state, error));
    REQUIRE(error.empty());

    original.Step(original_params, grads);
    resumed.Step(resumed_params, grads);
    legacy_resumed.Step(legacy_params, grads);

    const float* expected = original_params.at("w").Data<float>();
    const float* actual = resumed_params.at("w").Data<float>();
    REQUIRE(actual[0] == Catch::Approx(expected[0]).margin(1e-7f));
    REQUIRE(actual[1] == Catch::Approx(expected[1]).margin(1e-7f));
    const float* legacy_actual = legacy_params.at("w").Data<float>();
    REQUIRE(legacy_actual[0] == Catch::Approx(expected[0]).margin(1e-7f));
    REQUIRE(legacy_actual[1] == Catch::Approx(expected[1]).margin(1e-7f));
    REQUIRE(resumed.GetStepCount() == original.GetStepCount());

    auto incomplete = state;
    incomplete.tensors.erase("second_moment/w");
    REQUIRE_FALSE(resumed.ImportState(incomplete, error));
    REQUIRE(error.find("incomplete moment tensor pairs") != std::string::npos);
    REQUIRE(resumed.GetStepCount() == 2);
}

static bool HasArrayFireDeviceBackend() {
    try {
        af::Backend backend = af::getActiveBackend();
        return backend == AF_BACKEND_CUDA || backend == AF_BACKEND_OPENCL;
    } catch (...) {
        return false;
    }
}

TEST_CASE("SGD GPU step keeps parameters device resident until host read", "[optimizer][arrayfire]") {
    if (!HasArrayFireDeviceBackend()) {
        return;
    }

    std::map<std::string, cyxwiz::Tensor> params;
    std::map<std::string, cyxwiz::Tensor> grads;
    params.emplace("w", cyxwiz::Tensor(af::constant(1.0f, 2, f32)));
    grads.emplace("w", cyxwiz::Tensor(af::constant(0.5f, 2, f32)));

    const size_t before = cyxwiz::MemoryManager::GetAllocatedBytes();

    cyxwiz::SGDOptimizer opt(0.1);
    opt.Step(params, grads);

    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() == before);

    const float* updated = params.at("w").Data<float>();
    REQUIRE(updated[0] == Catch::Approx(0.95f));
    REQUIRE(updated[1] == Catch::Approx(0.95f));
    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() >= before + params.at("w").NumBytes());
}

TEST_CASE("Adam GPU step keeps parameters device resident until host read", "[optimizer][arrayfire]") {
    if (!HasArrayFireDeviceBackend()) {
        return;
    }

    std::map<std::string, cyxwiz::Tensor> params;
    std::map<std::string, cyxwiz::Tensor> grads;
    params.emplace("w", cyxwiz::Tensor(af::constant(1.0f, 2, f32)));
    grads.emplace("w", cyxwiz::Tensor(af::constant(0.5f, 2, f32)));

    const size_t before = cyxwiz::MemoryManager::GetAllocatedBytes();

    cyxwiz::AdamOptimizer opt(0.001);
    opt.Step(params, grads);

    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() == before);

    const float* updated = params.at("w").Data<float>();
    REQUIRE(updated[0] == Catch::Approx(0.999f));
    REQUIRE(updated[1] == Catch::Approx(0.999f));
    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() >= before + params.at("w").NumBytes());
}

static void RequireOptimizerKeepsParametersDeviceResident(cyxwiz::Optimizer& opt) {
    std::map<std::string, cyxwiz::Tensor> params;
    std::map<std::string, cyxwiz::Tensor> grads;
    params.emplace("w", cyxwiz::Tensor(af::constant(1.0f, 2, f32)));
    grads.emplace("w", cyxwiz::Tensor(af::constant(0.5f, 2, f32)));

    const size_t before = cyxwiz::MemoryManager::GetAllocatedBytes();

    opt.Step(params, grads);

    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() == before);

    const float* updated = params.at("w").Data<float>();
    REQUIRE(updated[0] < 1.0f);
    REQUIRE(updated[1] < 1.0f);
    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() >= before + params.at("w").NumBytes());
}

TEST_CASE("Adaptive GPU optimizers keep parameters device resident until host read", "[optimizer][arrayfire]") {
    if (!HasArrayFireDeviceBackend()) {
        return;
    }

    SECTION("AdamW") {
        cyxwiz::AdamWOptimizer opt(0.001);
        RequireOptimizerKeepsParametersDeviceResident(opt);
    }

    SECTION("RMSprop") {
        cyxwiz::RMSpropOptimizer opt(0.001);
        RequireOptimizerKeepsParametersDeviceResident(opt);
    }

    SECTION("AdaGrad") {
        cyxwiz::AdaGradOptimizer opt(0.01);
        RequireOptimizerKeepsParametersDeviceResident(opt);
    }

    SECTION("NAdam") {
        cyxwiz::NAdamOptimizer opt(0.002);
        RequireOptimizerKeepsParametersDeviceResident(opt);
    }

    SECTION("Adadelta") {
        cyxwiz::AdadeltaOptimizer opt;
        RequireOptimizerKeepsParametersDeviceResident(opt);
    }

    SECTION("LAMB") {
        cyxwiz::LAMBOptimizer opt(0.001);
        RequireOptimizerKeepsParametersDeviceResident(opt);
    }
}

// A parameter with a trailing size-1 dimension (a Linear(1 -> N) column, a
// [N, 1] output weight) keeps its shape through RMSprop, AdaGrad and Adadelta,
// so the second step runs, and the values follow torch.optim's update rules
// (TOFIX223 0.14: the update once rebuilt the shape from ArrayFire's dims,
// [4, 1] became [4], and step 2 threw a shape mismatch).
TEST_CASE("Adaptive optimizers keep a [N, 1] parameter's shape and match torch over two steps",
          "[optimizer][truth]") {
    const std::vector<float> start{0.5f, -1.0f, 2.0f, 0.25f};
    const std::vector<std::vector<float>> step_grads{{0.1f, -0.2f, 0.3f, 0.0f}, {-0.4f, 0.5f, 0.1f, 0.2f}};
    const auto run = [&](cyxwiz::Optimizer& opt, const std::function<void(std::vector<double>&, const std::vector<float>&)>& reference) {
        std::map<std::string, cyxwiz::Tensor> params;
        params.emplace("w", cyxwiz::Tensor({4, 1}, start.data(), cyxwiz::DataType::Float32));
        std::vector<double> expected(start.begin(), start.end());
        for (const auto& g : step_grads) {
            std::map<std::string, cyxwiz::Tensor> grads;
            grads.emplace("w", cyxwiz::Tensor({4, 1}, g.data(), cyxwiz::DataType::Float32));
            opt.Step(params, grads);
            REQUIRE(params.at("w").Shape() == std::vector<size_t>{4, 1});
            reference(expected, g);
        }
        const float* got = params.at("w").ReadData<float>();
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK(got[i] == Catch::Approx(expected[i]).epsilon(1e-5).margin(1e-6));
        }
    };

    SECTION("RMSprop") {
        const double lr = 0.01, alpha = 0.9, eps = 1e-8;
        cyxwiz::RMSpropOptimizer opt(lr, alpha, eps);
        std::vector<double> v(4, 0.0);
        run(opt, [&](std::vector<double>& p, const std::vector<float>& g) {
            for (size_t i = 0; i < p.size(); ++i) {
                v[i] = alpha * v[i] + (1 - alpha) * g[i] * g[i];
                p[i] -= lr * g[i] / (std::sqrt(v[i]) + eps);
            }
        });
    }
    SECTION("AdaGrad") {
        const double lr = 0.05, eps = 1e-10;
        cyxwiz::AdaGradOptimizer opt(lr, eps);
        std::vector<double> sum(4, 0.0);
        run(opt, [&](std::vector<double>& p, const std::vector<float>& g) {
            for (size_t i = 0; i < p.size(); ++i) {
                sum[i] += g[i] * g[i];
                p[i] -= lr * g[i] / (std::sqrt(sum[i]) + eps);
            }
        });
    }
    SECTION("Adadelta") {
        const double rho = 0.9, eps = 1e-6, lr = 1.0;
        cyxwiz::AdadeltaOptimizer opt(rho, eps);
        std::vector<double> square_avg(4, 0.0), acc_delta(4, 0.0);
        run(opt, [&](std::vector<double>& p, const std::vector<float>& g) {
            for (size_t i = 0; i < p.size(); ++i) {
                square_avg[i] = rho * square_avg[i] + (1 - rho) * g[i] * g[i];
                const double delta = std::sqrt(acc_delta[i] + eps) / std::sqrt(square_avg[i] + eps) * g[i];
                acc_delta[i] = rho * acc_delta[i] + (1 - rho) * delta * delta;
                p[i] -= lr * delta;
            }
        });
    }
}
