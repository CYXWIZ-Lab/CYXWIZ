#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <cyxwiz/layers/linear.h>
#include <cyxwiz/linear_execution.h>
#include <cyxwiz/memory_manager.h>
#include <cyxwiz/tensor.h>
#include <limits>
#include <stdexcept>
#include <vector>

#include <arrayfire.h>

TEST_CASE("LinearLayer matches PyTorch forward and backward fixtures",
          "[linear][pytorch][route]") {
    const cyxwiz::ScopedLinearExecution short_run(true);
    SECTION("rank-2 biased") {
        cyxwiz::LinearLayer layer(3, 2, true);
        const float weights[] = {
            0.5f, -1.0f, 2.0f,
            -0.25f, 0.75f, 1.5f,
        };
        const float bias[] = {0.1f, -0.2f};
        layer.SetParameters({
            {"weight", cyxwiz::Tensor(
                           {2, 3}, weights, cyxwiz::DataType::Float32)},
            {"bias", cyxwiz::Tensor(
                         {2}, bias, cyxwiz::DataType::Float32)},
        });

        const float input_values[] = {
            1.0f, 2.0f, -1.0f,
            0.0f, -3.0f, 4.0f,
        };
        const auto output = layer.Forward(cyxwiz::Tensor(
            {2, 3}, input_values, cyxwiz::DataType::Float32));
        const float expected_output[] = {-3.4f, -0.45f, 11.1f, 3.55f};
        REQUIRE(output.Shape() == std::vector<size_t>{2, 2});
        for (size_t i = 0; i < 4; ++i) {
            REQUIRE(output.ReadData<float>()[i] ==
                    Catch::Approx(expected_output[i]).margin(1e-5f));
        }

        const float grad_output_values[] = {1.0f, -0.5f, 0.25f, 2.0f};
        const auto grad_input = layer.Backward(cyxwiz::Tensor(
            {2, 2}, grad_output_values, cyxwiz::DataType::Float32));
        const float expected_grad_input[] = {
            0.625f, -1.375f, 1.25f,
            -0.375f, 1.25f, 3.5f,
        };
        REQUIRE(grad_input.Shape() == std::vector<size_t>{2, 3});
        for (size_t i = 0; i < 6; ++i) {
            REQUIRE(grad_input.ReadData<float>()[i] ==
                    Catch::Approx(expected_grad_input[i]).margin(1e-5f));
        }

        const auto gradients = layer.GetGradients();
        const float expected_grad_weight[] = {
            1.0f, 1.25f, 0.0f,
            -0.5f, -7.0f, 8.5f,
        };
        const float expected_grad_bias[] = {1.25f, 1.5f};
        for (size_t i = 0; i < 6; ++i) {
            REQUIRE(gradients.at("weight").ReadData<float>()[i] ==
                    Catch::Approx(expected_grad_weight[i]).margin(1e-5f));
        }
        for (size_t i = 0; i < 2; ++i) {
            REQUIRE(gradients.at("bias").ReadData<float>()[i] ==
                    Catch::Approx(expected_grad_bias[i]).margin(1e-5f));
        }
    }

    SECTION("rank-1 unbiased") {
        cyxwiz::LinearLayer layer(3, 2, false);
        const float weights[] = {
            0.5f, -1.0f, 2.0f,
            -0.25f, 0.75f, 1.5f,
        };
        layer.SetParameters({
            {"weight", cyxwiz::Tensor(
                           {2, 3}, weights, cyxwiz::DataType::Float32)},
        });

        const float input_values[] = {1.5f, -2.0f, 0.25f};
        const auto output = layer.Forward(cyxwiz::Tensor(
            {3}, input_values, cyxwiz::DataType::Float32));
        const float expected_output[] = {3.25f, -1.5f};
        REQUIRE(output.Shape() == std::vector<size_t>{2});
        for (size_t i = 0; i < 2; ++i) {
            REQUIRE(output.ReadData<float>()[i] ==
                    Catch::Approx(expected_output[i]).margin(1e-5f));
        }

        const float grad_output_values[] = {-0.75f, 1.25f};
        const auto grad_input = layer.Backward(cyxwiz::Tensor(
            {2}, grad_output_values, cyxwiz::DataType::Float32));
        const float expected_grad_input[] = {-0.6875f, 1.6875f, 0.375f};
        REQUIRE(grad_input.Shape() == std::vector<size_t>{3});
        for (size_t i = 0; i < 3; ++i) {
            REQUIRE(grad_input.ReadData<float>()[i] ==
                    Catch::Approx(expected_grad_input[i]).margin(1e-5f));
        }

        const auto gradients = layer.GetGradients();
        const float expected_grad_weight[] = {
            -1.125f, 1.5f, -0.1875f,
            1.875f, -2.5f, 0.3125f,
        };
        REQUIRE(gradients.count("bias") == 0);
        for (size_t i = 0; i < 6; ++i) {
            REQUIRE(gradients.at("weight").ReadData<float>()[i] ==
                    Catch::Approx(expected_grad_weight[i]).margin(1e-5f));
        }
    }
}

TEST_CASE("LinearLayer checks Dense products across the small OpenCL size limit", "[linear][route]") {
    const cyxwiz::ScopedLinearExecution short_run(true);
    struct Shape { size_t rows, inputs, outputs; };
    for (const auto& [rows, inputs, outputs] : std::vector<Shape>{
             {1, 1, 1}, {1, 3, 5}, {5, 1, 3}, {3, 5, 1}, {1, 16, 1},
             {3, 5, 7}, {8, 12, 16}, {8, 16, 4}, {16, 16, 16},
             {17, 3, 2}, {3, 17, 2}, {3, 2, 17}}) {
        CAPTURE(rows, inputs, outputs);
        // Exactly representable, asymmetric values make the contracted axes observable.
        const auto values = [](size_t count, size_t offset) {
            std::vector<float> v(count);
            for (size_t i = 0; i < count; ++i)
                v[i] = static_cast<float>(static_cast<int>((i * 3 + offset) % 13) - 6) / 8;
            return v;
        };
        const auto x = values(rows * inputs, 1);
        const auto w = values(outputs * inputs, 2);
        const auto dy = values(rows * outputs, 5);
        const auto bias = values(outputs, 7);
        std::vector<float> y(rows * outputs), dx(rows * inputs), dw(outputs * inputs), db(outputs);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t o = 0; o < outputs; ++o) {
                y[r * outputs + o] = bias[o];
                db[o] += dy[r * outputs + o];
                for (size_t i = 0; i < inputs; ++i) {
                    y[r * outputs + o] += x[r * inputs + i] * w[o * inputs + i];
                    dx[r * inputs + i] += dy[r * outputs + o] * w[o * inputs + i];
                    dw[o * inputs + i] += dy[r * outputs + o] * x[r * inputs + i];
                }
            }
        }
        using cyxwiz::Tensor;
        constexpr auto f32_type = cyxwiz::DataType::Float32;
        cyxwiz::LinearLayer layer(inputs, outputs, true);
        layer.SetParameters({{"weight", Tensor({outputs, inputs}, w.data(), f32_type)},
                             {"bias", Tensor({outputs}, bias.data(), f32_type)}});
        const auto output = layer.Forward(Tensor({rows, inputs}, x.data(), f32_type));
        const auto grad = layer.Backward(Tensor({rows, outputs}, dy.data(), f32_type));
        const auto gradients = layer.GetGradients();
        const auto check = [](const Tensor& tensor, const std::vector<size_t>& shape,
                              const std::vector<float>& expected) {
            REQUIRE(tensor.Shape() == shape);
            const float* data = tensor.ReadData<float>();
            REQUIRE(std::vector<float>(data, data + expected.size()) == expected);
        };
        check(output, {rows, outputs}, y);
        check(grad, {rows, inputs}, dx);
        check(gradients.at("weight"), {outputs, inputs}, dw);
        check(gradients.at("bias"), {outputs}, db);
    }
}

TEST_CASE("LinearLayer initializes on device and supplies zero gradients on demand", "[linear][route]") {
    using cyxwiz::DataType;
    using cyxwiz::MemoryManager;
    using cyxwiz::Tensor;
    for (bool use_bias : {true, false}) {
        CAPTURE(use_bias);
        const size_t before = MemoryManager::GetAllocatedBytes();
        cyxwiz::LinearLayer layer(5, 3, use_bias);
        const auto parameters = layer.GetParameters();
        REQUIRE(MemoryManager::GetAllocatedBytes() == before);
        REQUIRE(parameters.at("weight").Shape() == std::vector<size_t>{3, 5});
        REQUIRE(parameters.count("bias") == static_cast<size_t>(use_bias));
        {
            const auto gradients = layer.GetGradients();
            REQUIRE(gradients.size() == parameters.size());
            for (const auto& [name, parameter] : parameters) {
                const Tensor& gradient = gradients.at(name);
                REQUIRE(gradient.Shape() == parameter.Shape());
                REQUIRE(gradient.GetDataType() == DataType::Float32);
                const float* data = gradient.ReadData<float>();
                REQUIRE(data != nullptr);
                REQUIRE(std::vector<float>(data, data + gradient.NumElements()) ==
                        std::vector<float>(gradient.NumElements(), 0.f));
            }
        }
        REQUIRE(MemoryManager::GetAllocatedBytes() == before);
        layer.SetGradients(Tensor::Ones({3, 5}), use_bias ? Tensor::Ones({3}) : Tensor());
        const auto gradients = layer.GetGradients();
        REQUIRE(gradients.at("weight").ReadData<float>()[14] == 1.f);
        if (use_bias) REQUIRE(gradients.at("bias").ReadData<float>()[2] == 1.f);
    }
    REQUIRE_THROWS_AS(cyxwiz::LinearLayer(0, 3), std::invalid_argument);
    REQUIRE_THROWS_AS(cyxwiz::LinearLayer(5, 0, false), std::invalid_argument);
    constexpr size_t limit = (std::numeric_limits<size_t>::max)();
    REQUIRE_THROWS_AS(cyxwiz::LinearLayer(limit, 2), std::overflow_error);
    REQUIRE_THROWS_AS(cyxwiz::LinearLayer(2, limit / sizeof(float)), std::overflow_error);
}

TEST_CASE("LinearLayer rejects mismatched gradients and stale inputs", "[linear][contract]") {
    using cyxwiz::Tensor;
    const cyxwiz::ScopedLinearExecution short_run(true);
    cyxwiz::LinearLayer layer(3, 2);
    const auto x = Tensor::Ones({4, 3});
    const auto dy = Tensor::Ones({4, 2});
    REQUIRE_THROWS_AS(layer.Backward(dy), std::invalid_argument);
    layer.Forward(x);
    REQUIRE_THROWS_AS(layer.Backward(Tensor::Ones({4, 1})), std::invalid_argument);
    REQUIRE_THROWS_AS(layer.Backward(Tensor::Ones({1, 2})), std::invalid_argument);
    REQUIRE_THROWS_AS(layer.Backward(Tensor::Ones({2})), std::invalid_argument);
    REQUIRE_THROWS(layer.Forward(Tensor::Ones({4, 2})));
    REQUIRE_THROWS_AS(layer.Backward(dy), std::invalid_argument);
    layer.Forward(x);
    REQUIRE(layer.Backward(dy).Shape() == x.Shape());
}

TEST_CASE("LinearLayer refuses transposed weights with the same element count", "[linear][weights]") {
    cyxwiz::LinearLayer layer(3, 2, false);
    REQUIRE_THROWS_AS(layer.SetParameters({{"weight", cyxwiz::Tensor::Ones({3, 2})}}), std::invalid_argument);
    REQUIRE(layer.GetParameters().at("weight").Shape() == std::vector<size_t>{2, 3});
    REQUIRE(layer.Forward(cyxwiz::Tensor::Ones({4, 3})).Shape() == std::vector<size_t>{4, 2});
}

TEST_CASE("Linear execution keeps short-run work bounded without overflow", "[linear][contract]") {
    using cyxwiz::ScopedLinearExecution;
    CHECK(ScopedLinearExecution::ShortRun(8, 8));
    CHECK(ScopedLinearExecution::ShortRun(64, 1));
    CHECK_FALSE(ScopedLinearExecution::ShortRun(65, 1));
    CHECK_FALSE(ScopedLinearExecution::ShortRun(8, 9));
    CHECK_FALSE(ScopedLinearExecution::ShortRun(0, 1));
    CHECK_FALSE(ScopedLinearExecution::ShortRun(5, 0));
    CHECK_FALSE(ScopedLinearExecution::ShortRun(5, -1));
    CHECK_FALSE(ScopedLinearExecution::ShortRun((std::numeric_limits<size_t>::max)(), 2));
}

static bool HasArrayFireDeviceBackend() {
    try {
        af::Backend backend = af::getActiveBackend();
        return backend == AF_BACKEND_CUDA || backend == AF_BACKEND_OPENCL;
    } catch (...) {
        return false;
    }
}

TEST_CASE("LinearLayer GPU forward keeps output device resident until host read", "[linear][arrayfire]") {
    if (!HasArrayFireDeviceBackend()) {
        return;
    }

    cyxwiz::LinearLayer layer(3, 2, true);
    cyxwiz::Tensor input = cyxwiz::Tensor::FromArrayRowMajor2D(af::constant(1.0f, 4, 3, f32));

    const size_t before = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor output = layer.Forward(input);

    REQUIRE(output.Shape() == std::vector<size_t>{4, 2});
    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() == before);

    const float* host = output.Data<float>();
    REQUIRE(host != nullptr);
    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() >= before + output.NumBytes());
}

TEST_CASE("LinearLayer GPU backward keeps gradients device resident until host read", "[linear][arrayfire]") {
    if (!HasArrayFireDeviceBackend()) {
        return;
    }

    cyxwiz::LinearLayer layer(3, 2, true);
    cyxwiz::Tensor input = cyxwiz::Tensor::FromArrayRowMajor2D(af::constant(1.0f, 4, 3, f32));
    cyxwiz::Tensor output = layer.Forward(input);
    cyxwiz::Tensor grad_output = cyxwiz::Tensor::FromArrayRowMajor2D(af::constant(1.0f, 4, 2, f32));

    const size_t before = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor grad_input = layer.Backward(grad_output);
    auto gradients = layer.GetGradients();

    REQUIRE(grad_input.Shape() == std::vector<size_t>{4, 3});
    REQUIRE(gradients.at("weight").Shape() == std::vector<size_t>{2, 3});
    REQUIRE(gradients.at("bias").Shape() == std::vector<size_t>{2});
    const size_t after_backward = cyxwiz::MemoryManager::GetAllocatedBytes();
    REQUIRE(after_backward <= before);

    const float* grad_input_host = grad_input.Data<float>();
    const float* weight_grad_host = gradients.at("weight").Data<float>();
    const float* bias_grad_host = gradients.at("bias").Data<float>();
    REQUIRE(grad_input_host != nullptr);
    REQUIRE(weight_grad_host != nullptr);
    REQUIRE(bias_grad_host != nullptr);
    REQUIRE(cyxwiz::MemoryManager::GetAllocatedBytes() >=
            after_backward + grad_input.NumBytes() +
            gradients.at("weight").NumBytes() +
            gradients.at("bias").NumBytes());

    (void)output;
}
