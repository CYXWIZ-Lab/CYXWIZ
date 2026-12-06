#include "convolution_test_support.h"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/device.h>
#include <cyxwiz/layers/convolution.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz::test::convolution;

void ConfigureReferenceConv(cyxwiz::Conv2DLayer& layer) {
    const std::vector<float> weights{
        1.0f, 2.0f,
        3.0f, 4.0f,
    };
    const std::vector<float> bias{0.5f};
    layer.SetParameters({
        {"weights", cyxwiz::Tensor(
                        {2, 2, 1, 1}, weights.data(),
                        cyxwiz::DataType::Float32)},
        {"bias", cyxwiz::Tensor(
                     {1}, bias.data(), cyxwiz::DataType::Float32)},
    });
}


void ConfigureReferenceConvDeviceOnly(cyxwiz::Conv2DLayer& layer) {
    layer.SetParameters({
        {"weights", DeviceOnlyTensor(
                        {2, 2, 1, 1},
                        {1.0f, 2.0f, 3.0f, 4.0f})},
        {"bias", DeviceOnlyTensor({1}, {0.5f})},
    });
}


} // namespace

TEST_CASE("Conv2D computes deterministic forward and backward values",
          "[conv][conv2d][correctness]") {
    cyxwiz::Conv2DLayer layer(1, 1, 2, 1, 0, true);
    ConfigureReferenceConv(layer);

    const std::vector<float> input_values{
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
    };
    const cyxwiz::Tensor input(
        {3, 3, 1, 1}, input_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(
        layer.Forward(input),
        {2, 2, 1, 1},
        {37.5f, 47.5f, 67.5f, 77.5f});

    const std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f};
    const cyxwiz::Tensor grad_output(
        {2, 2, 1, 1}, grad_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(
        layer.Backward(grad_output),
        {3, 3, 1, 1},
        {
            1.0f, 4.0f, 4.0f,
            6.0f, 20.0f, 16.0f,
            9.0f, 24.0f, 16.0f,
        });

    const std::map<std::string, cyxwiz::Tensor> params =
        layer.GetParameters();
    CheckValues(
        params.at("grad_weights"),
        {2, 2, 1, 1},
        {37.0f, 47.0f, 67.0f, 77.0f});
    CheckValues(params.at("grad_bias"), {1}, {10.0f});
}

TEST_CASE("Conv2D preserves channel output and batch layout",
          "[conv][conv2d][correctness][layout]") {
    cyxwiz::Conv2DLayer layer(2, 2, 1, 1, 0, true);
    const std::vector<float> weights{
        1.0f, -1.0f,
        2.0f, 0.5f,
    };
    const std::vector<float> bias{0.5f, -0.5f};
    layer.SetParameters({
        {"weights", cyxwiz::Tensor(
                        {1, 1, 2, 2}, weights.data(),
                        cyxwiz::DataType::Float32)},
        {"bias", cyxwiz::Tensor(
                     {2}, bias.data(), cyxwiz::DataType::Float32)},
    });

    const std::vector<float> input_values{
        1.0f, 10.0f, 2.0f, 20.0f,
        3.0f, 30.0f, 4.0f, 40.0f,
    };
    const cyxwiz::Tensor input(
        {2, 1, 2, 2}, input_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(
        layer.Forward(input),
        {2, 1, 2, 2},
        {5.5f, 50.5f, -0.5f, -0.5f,
         11.5f, 110.5f, -1.5f, -10.5f});

    const std::vector<float> grad_values{
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
    };
    const cyxwiz::Tensor grad_output(
        {2, 1, 2, 2}, grad_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(
        layer.Backward(grad_output),
        {2, 1, 2, 2},
        {-2.0f, -2.0f, 3.5f, 6.0f,
         -2.0f, -2.0f, 13.5f, 16.0f});

    const std::map<std::string, cyxwiz::Tensor> params =
        layer.GetParameters();
    CheckValues(
        params.at("grad_weights"),
        {1, 1, 2, 2},
        {216.0f, 304.0f, 302.0f, 434.0f});
    CheckValues(params.at("grad_bias"), {2}, {14.0f, 22.0f});
}

TEST_CASE("Conv2D handles padding and stride in forward and backward",
          "[conv][conv2d][correctness][padding]") {
    cyxwiz::Conv2DLayer layer(1, 1, 2, 2, 1, false);
    const std::vector<float> weights(4, 1.0f);
    layer.SetParameters({
        {"weights", cyxwiz::Tensor(
                        {2, 2, 1, 1}, weights.data(),
                        cyxwiz::DataType::Float32)},
    });

    const std::vector<float> input_values{
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
    };
    const cyxwiz::Tensor input(
        {3, 3, 1, 1}, input_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(
        layer.Forward(input),
        {2, 2, 1, 1},
        {1.0f, 5.0f, 11.0f, 28.0f});

    const std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f};
    const cyxwiz::Tensor grad_output(
        {2, 2, 1, 1}, grad_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(
        layer.Backward(grad_output),
        {3, 3, 1, 1},
        {1.0f, 2.0f, 2.0f,
         3.0f, 4.0f, 4.0f,
         3.0f, 4.0f, 4.0f});
    CheckValues(
        layer.GetParameters().at("grad_weights"),
        {2, 2, 1, 1},
        {20.0f, 36.0f, 36.0f, 64.0f});
}

TEST_CASE("Conv2D updates parameters through a multi-batch SequentialModel",
          "[conv][conv2d][module][optimizer][multi_batch]") {
    auto module =
        std::make_unique<cyxwiz::Conv2DModule>(1, 1, 1, 1, 0, false);
    const std::vector<float> weights{2.0f};
    module->SetParameters({
        {"weights", cyxwiz::Tensor(
                        {1, 1, 1, 1}, weights.data(),
                        cyxwiz::DataType::Float32)},
    });

    cyxwiz::SequentialModel model;
    model.AddModule(std::move(module));
    const std::vector<float> input_values{3.0f, 4.0f};
    const cyxwiz::Tensor input(
        {1, 1, 1, 2}, input_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(model.Forward(input), {1, 1, 1, 2}, {6.0f, 8.0f});

    const std::vector<float> grad_values{1.0f, 2.0f};
    const cyxwiz::Tensor grad_output(
        {1, 1, 1, 2}, grad_values.data(),
        cyxwiz::DataType::Float32);
    CheckValues(model.Backward(grad_output), {1, 1, 1, 2}, {2.0f, 4.0f});
    CheckValues(
        model.GetGradients().at("layer0.weights"),
        {1, 1, 1, 1},
        {11.0f});

    cyxwiz::SGDOptimizer optimizer(0.1);
    model.UpdateParameters(&optimizer);
    CheckValues(
        model.GetParameters().at("layer0.weights"),
        {1, 1, 1, 1},
        {0.9f});
    CheckValues(model.Forward(input), {1, 1, 1, 2}, {2.7f, 3.6f});
}

TEST_CASE("Conv2D validates lifecycle shapes dtypes and parameters",
          "[conv][conv2d][validation]") {
    cyxwiz::Conv2DLayer layer(1, 1, 2, 1, 0, true);
    ConfigureReferenceConv(layer);
    const std::vector<float> input_values(9, 1.0f);
    const cyxwiz::Tensor input(
        {3, 3, 1, 1}, input_values.data(),
        cyxwiz::DataType::Float32);
    const std::vector<float> grad_values(4, 1.0f);
    const cyxwiz::Tensor grad(
        {2, 2, 1, 1}, grad_values.data(),
        cyxwiz::DataType::Float32);

    CHECK_THROWS_AS(layer.Backward(grad), std::logic_error);
    (void)layer.Forward(input);
    const std::vector<float> wrong_grad_values(2, 1.0f);
    const cyxwiz::Tensor wrong_grad(
        {1, 2, 1, 1}, wrong_grad_values.data(),
        cyxwiz::DataType::Float32);
    CHECK_THROWS_AS(layer.Backward(wrong_grad), std::runtime_error);

    const std::vector<float> wrong_channels(18, 1.0f);
    const cyxwiz::Tensor wrong_channel_input(
        {3, 3, 2, 1}, wrong_channels.data(),
        cyxwiz::DataType::Float32);
    CHECK_THROWS_AS(
        layer.Forward(wrong_channel_input), std::runtime_error);
    CHECK_THROWS_AS(layer.Backward(grad), std::logic_error);

    ConfigureReferenceConv(layer);
    (void)layer.Forward(input);
    ConfigureReferenceConv(layer);
    CHECK_THROWS_AS(layer.Backward(grad), std::logic_error);

    const std::vector<double> double_values(9, 1.0);
    const cyxwiz::Tensor double_input(
        {3, 3, 1, 1}, double_values.data(),
        cyxwiz::DataType::Float64);
    CHECK_THROWS_AS(layer.Forward(double_input), std::runtime_error);

    const std::vector<float> wrong_weights(3, 1.0f);
    layer.SetParameters({
        {"weights", cyxwiz::Tensor(
                        {3, 1, 1, 1}, wrong_weights.data(),
                        cyxwiz::DataType::Float32)},
    });
    CHECK_THROWS_AS(layer.Forward(input), std::runtime_error);

    CHECK_THROWS_AS(
        cyxwiz::Conv2DLayer(0, 1, 1), std::invalid_argument);
    CHECK_THROWS_AS(
        cyxwiz::Conv2DLayer(1, 1, 0), std::invalid_argument);
    CHECK_THROWS_AS(
        cyxwiz::Conv2DLayer(1, 1, 1, 0), std::invalid_argument);
    CHECK_THROWS_AS(
        cyxwiz::Conv2DLayer(1, 1, 1, 1, -1), std::invalid_argument);
}


TEST_CASE("Conv2D remains ArrayFire resident under strict fallback policy",
          "[conv][conv2d][arrayfire][residency]") {
    const cyxwiz::Device* current = cyxwiz::Device::GetCurrentDevice();
    REQUIRE(current != nullptr);
    const cyxwiz::DeviceType original_type = current->GetType();
    const int original_id = current->GetDeviceId();
    struct RestoreDevice {
        cyxwiz::DeviceType type;
        int id;
        ~RestoreDevice() {
            cyxwiz::Device(type, id).SetActive();
        }
    } restore{original_type, original_id};

    const cyxwiz::test::TestDeviceRequest& requested_device =
        cyxwiz::test::ProcessTestDevice();
    const std::string requested_backend =
        requested_device.is_default ? cyxwiz::CurrentArrayFireBackendName()
                                    : requested_device.name;
    size_t exercised_backends = 0;
    for (const cyxwiz::DeviceInfo& info :
         cyxwiz::Device::GetAvailableDevices()) {
        if ((info.type != cyxwiz::DeviceType::CPU &&
             info.type != cyxwiz::DeviceType::CUDA &&
             info.type != cyxwiz::DeviceType::OPENCL &&
             info.type != cyxwiz::DeviceType::ONEAPI) ||
            !info.device_selectable) {
            continue;
        }
        if (info.type == cyxwiz::DeviceType::ONEAPI &&
            !cyxwiz::IsUncertifiedOneAPITrainingEnabled()) {
            continue;
        }
        if (requested_backend != ExpectedBackendName(info.type)) {
            continue;
        }

        const cyxwiz::Device device(info.type, info.device_id);
        const cyxwiz::DeviceActivationResult activation =
            device.ActivateExact(true);
        if (!activation.success) {
            CHECK(info.type != cyxwiz::DeviceType::CPU);
            continue;
        }
        REQUIRE(activation.effective_type == info.type);
        REQUIRE(activation.effective_device_id == info.device_id);
        CHECK(cyxwiz::CurrentArrayFireBackendName() ==
              ExpectedBackendName(info.type));
        ++exercised_backends;

        cyxwiz::Conv2DLayer layer(1, 1, 2, 1, 1, true);
        ConfigureReferenceConvDeviceOnly(layer);
        const cyxwiz::Tensor input = DeviceOnlyTensor(
            {3, 3, 1, 2},
            {
                1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f,
                4.0f, 40.0f, 5.0f, 50.0f, 6.0f, 60.0f,
                7.0f, 70.0f, 8.0f, 80.0f, 9.0f, 90.0f,
            });

        ResetConvObservations();
        cyxwiz::Tensor output;
        cyxwiz::Tensor grad_input;
        {
            const cyxwiz::ScopedArrayFireHostSyncObserver host_observer(
                &CountConvHostSync);
            output = layer.Forward(input);
            grad_input = layer.Backward(DeviceOnlyOnes(output.Shape()));
            const std::map<std::string, cyxwiz::Tensor> params =
                layer.GetParameters();
            output.GetSemanticArray().eval();
            grad_input.GetSemanticArray().eval();
            params.at("grad_weights").GetSemanticArray().eval();
            params.at("grad_bias").GetSemanticArray().eval();
            af::sync();
        }

        CHECK(conv_host_sync_count == 0);
        CHECK(output.Shape() == std::vector<size_t>{4, 4, 1, 2});
        CHECK(grad_input.Shape() == input.Shape());
    }
    if (exercised_backends == 0) {
        if (requested_backend == "oneapi" &&
            !cyxwiz::IsUncertifiedOneAPITrainingEnabled()) {
            SKIP("oneAPI Conv2D is skipped by the existing uncertified-training policy");
        }
        SKIP("Requested ArrayFire backend is unavailable or failed execution validation");
    }
}

TEST_CASE("Conv2D runs padding wider than the kernel on the device",
          "[conv][conv2d][arrayfire][policy]") {
    // One ArrayFire path (TOFIX140): padding >= kernel is zero-padded on the
    // device, so the strict policy sees no fallback and no host sync.
    cyxwiz::Conv2DLayer layer(1, 1, 1, 1, 1, false);
    layer.SetParameters({
        {"weights", DeviceOnlyTensor({1, 1, 1, 1}, {2.0f})},
    });
    const cyxwiz::Tensor input = DeviceOnlyTensor({1, 1, 1, 1}, {3.0f});

    ResetConvObservations();
    cyxwiz::Tensor output;
    {
        const cyxwiz::ScopedArrayFireHostSyncObserver host_observer(
            &CountConvHostSync);
        output = layer.Forward(input);
        output.GetSemanticArray().eval();
    }
    CHECK(conv_host_sync_count == 0);
    CheckValues(
        output,
        {3, 3, 1, 1},
        {0.0f, 0.0f, 0.0f,
         0.0f, 6.0f, 0.0f,
         0.0f, 0.0f, 0.0f});
}


// Layers built from their constructors alone, with shapes that end in 1: one
// output filter, kernel 1, one depthwise output. Their initial weights keep the
// full rank and the first Forward runs (TOFIX223 0.14: the shape was guessed
// from ArrayFire's dims, trailing 1s dropped, and Forward threw).
TEST_CASE("Convolutions built from their constructors keep trailing size-1 weight dims",
          "[conv][correctness][layout]") {
    const auto random_input = [](std::vector<size_t> shape) {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        std::vector<float> values(n);
        for (size_t i = 0; i < n; ++i) values[i] = static_cast<float>((i * 37 % 17)) / 17.0f - 0.5f;
        return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
    };

    SECTION("Conv2D with one filter") {
        cyxwiz::Conv2DLayer layer(3, 1, 3);
        REQUIRE(layer.GetParameters().at("weights").Shape() == std::vector<size_t>{3, 3, 3, 1});
        const cyxwiz::Tensor out = layer.Forward(random_input({5, 5, 3, 2}));
        REQUIRE(out.Shape() == std::vector<size_t>{3, 3, 1, 2});
    }
    SECTION("Conv1D with kernel 1") {
        cyxwiz::Conv1DLayer layer(4, 3, 1);
        REQUIRE(layer.GetParameters().at("weights").Shape() == std::vector<size_t>{3, 4, 1});
        const cyxwiz::Tensor out = layer.Forward(random_input({5, 4, 2}));  // [L, C, N]
        REQUIRE(out.Shape() == std::vector<size_t>{5, 3, 2});
    }
    SECTION("DepthwiseConv2D with one output") {
        cyxwiz::DepthwiseConv2DLayer layer(1, 1, 3);
        REQUIRE(layer.GetParameters().at("weights").Shape() == std::vector<size_t>{3, 3, 1, 1});
        const cyxwiz::Tensor out = layer.Forward(random_input({5, 5, 1, 2}));
        REQUIRE(out.Shape() == std::vector<size_t>{3, 3, 1, 2});
    }
}
