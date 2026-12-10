#include "convolution_test_support.h"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "algorithms/arrayfire_backend_utils.h"
#include "algorithms/providers/opencl_conv2d_limits.h"

#include <cyxwiz/device.h>
#include <cyxwiz/layers/convolution.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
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

namespace {

// Normal values from the host's generator
cyxwiz::Tensor NormalTensor(const std::vector<size_t>& shape, unsigned seed) {
    size_t n = 1;
    for (const size_t d : shape) n *= d;
    std::vector<float> values(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : values) v = normal(rng);
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

// The largest difference of `got` from `want`, relative to want's largest value
double RelativeDifference(const cyxwiz::Tensor& got, const cyxwiz::Tensor& want) {
    if (got.Shape() != want.Shape()) return 1e30;
    const float* g = got.ReadData<float>();
    const float* w = want.ReadData<float>();
    double difference = 0.0, scale = 1e-6;
    for (size_t i = 0; i < want.NumElements(); ++i) {
        difference = std::max(difference, static_cast<double>(std::fabs(g[i] - w[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(w[i])));
    }
    return difference / scale;
}

struct Conv2dRun {
    cyxwiz::Tensor output, grad_input, grad_weights, grad_bias;
};

struct Conv2dCase {
    const char* name;
    size_t h, w, cin, cout, batch;
    int k, stride, pad;
    bool bias;
};

// One forward and backward of a fresh layer on `c`, from fixed values
Conv2dRun RunConv2d(const Conv2dCase& c) {
    const size_t k = static_cast<size_t>(c.k), stride = static_cast<size_t>(c.stride);
    const size_t pad = static_cast<size_t>(c.pad);
    const size_t oh = (c.h + 2 * pad - k) / stride + 1;
    const size_t ow = (c.w + 2 * pad - k) / stride + 1;
    std::map<std::string, cyxwiz::Tensor> parameters{{"weights", NormalTensor({k, k, c.cin, c.cout}, 1)}};
    if (c.bias) parameters.emplace("bias", NormalTensor({c.cout}, 2));
    const cyxwiz::Tensor x = NormalTensor({c.h, c.w, c.cin, c.batch}, 3);
    const cyxwiz::Tensor dy = NormalTensor({oh, ow, c.cout, c.batch}, 4);
    cyxwiz::Conv2DLayer layer(static_cast<int>(c.cin), static_cast<int>(c.cout), c.k, c.stride, c.pad, c.bias);
    layer.SetParameters(parameters);
    Conv2dRun result;
    result.output = layer.Forward(x);
    result.grad_input = layer.Backward(dy);
    const std::map<std::string, cyxwiz::Tensor> after = layer.GetParameters();
    result.grad_weights = after.at("grad_weights");
    if (c.bias) result.grad_bias = after.at("grad_bias");
    return result;
}

// The same with every provider turned off: the layer's own ArrayFire path
Conv2dRun RunConv2dOnArrayFire(const Conv2dCase& c) {
    struct Enable {
        ~Enable() { cyxwiz::SetNeuralProvidersDisabledForTesting(false); }
    } enable;
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    return RunConv2d(c);
}

// The output and every gradient of `got` within 1e-4 of `want`
void CheckSameConv2d(const Conv2dCase& c, const Conv2dRun& got, const Conv2dRun& want) {
    CHECK(RelativeDifference(got.output, want.output) < 1e-4);
    CHECK(RelativeDifference(got.grad_input, want.grad_input) < 1e-4);
    CHECK(RelativeDifference(got.grad_weights, want.grad_weights) < 1e-4);
    if (c.bias) CHECK(RelativeDifference(got.grad_bias, want.grad_bias) < 1e-4);
    WARN(c.name << ": largest relative differences, output " << RelativeDifference(got.output, want.output)
                << ", input gradient " << RelativeDifference(got.grad_input, want.grad_input)
                << ", weight gradient " << RelativeDifference(got.grad_weights, want.grad_weights)
                << ", bias gradient " << (c.bias ? RelativeDifference(got.grad_bias, want.grad_bias) : 0.0));
}

// Puts the thread's ArrayFire backend and device back
struct RestoreBackend {
    af::Backend backend = AF_BACKEND_CPU;
    int device = 0;
    bool active = false;
    ~RestoreBackend() {
        if (!active) return;
        try {
            af::setBackend(backend);
            af::setDevice(device);
        } catch (...) {
        }
    }
};

// Moves the thread to ArrayFire's OpenCL device 0 (`restore` moves it back),
// or skips the test: when the test device switch does not allow OpenCL (unset
// is the processor), ArrayFire has no OpenCL backend, or no provider runs
// device-resident work on that device (the OpenCL tenant declines an OpenCL
// device that is a processor when it runs)
void UseOpenclProviderDevice(RestoreBackend& restore) {
    if (!cyxwiz::test::TestDeviceAllows(cyxwiz::DeviceType::OPENCL)) {
        SKIP("the test device switch hides OpenCL (CYXWIZ_TEST_ARRAYFIRE_BACKEND=" +
             cyxwiz::test::ProcessTestDevice().name + ")");
    }
    try {
        restore.backend = af::getActiveBackend();
        restore.device = af::getDevice();
        af::setBackend(AF_BACKEND_OPENCL);
        af::setDevice(0);
        restore.active = true;
    } catch (...) {
        SKIP("ArrayFire's OpenCL backend is not available in this process");
    }
    cyxwiz::NeuralOpRequest probe;
    probe.op = cyxwiz::NeuralOp::DeviceProbe;
    probe.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    probe.device_resident = true;
    probe.elements = 4;
    auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(probe);
    const cyxwiz::Tensor input = cyxwiz::Tensor::FromSemanticArray(af::constant(1.0f, 4), {4});
    std::vector<cyxwiz::Tensor> outputs;
    if (!provider || !cyxwiz::ExecuteNeuralOpOnDevice(*provider, probe, {&input}, {{4}}, outputs).ok) {
        SKIP("no provider runs device-resident work on OpenCL device 0");
    }
}

cyxwiz::NeuralOpRequest LimitsRequest(cyxwiz::NeuralOp op, size_t h, size_t w, size_t cin, size_t cout,
                                      size_t batch, size_t k, size_t stride = 1, size_t pad = 0) {
    cyxwiz::Conv2dProviderShape shape;
    shape.batch = batch;
    shape.height = h;
    shape.width = w;
    shape.in_channels = cin;
    shape.out_channels = cout;
    shape.kernel = k;
    shape.stride = stride;
    shape.padding = pad;
    shape.bias = true;
    return cyxwiz::Conv2dProviderRequest(op, {cyxwiz::DeviceType::OPENCL, 0}, shape);
}

}  // namespace

// The OpenCL provider's own limits, as its QueryCapability applies them after
// the shared contract. No OpenCL device is needed: the rule is a function of
// the request.
TEST_CASE("The OpenCL provider's Conv2D limits", "[conv][conv2d][contract][neural_provider]") {
    namespace limits = cyxwiz::opencl_conv2d_limits;
    using cyxwiz::NeuralOp;
    using R = cyxwiz::BackendFallbackReason;
    CHECK(limits::kLargestKernelSide == 16u);
    CHECK(limits::kBackwardCeilingWeights == 8192u);
    CHECK(limits::kLaunchWorkBound == 4000000000u);
    const auto declined = [](const cyxwiz::NeuralOpRequest& r, cyxwiz::NeuralCapability& capability) {
        REQUIRE(cyxwiz::conv2d_contract::ContractError(r).empty());
        capability.supported = true;
        return limits::Declines(r, capability);
    };

    SECTION("kernel sides up to 16 are taken, larger ones declined forward and backward") {
        for (const NeuralOp op : {NeuralOp::Conv2dForward, NeuralOp::Conv2dBackward}) {
            INFO(cyxwiz::NeuralOpName(op));
            cyxwiz::NeuralCapability capability;
            CHECK_FALSE(declined(LimitsRequest(op, 20, 20, 2, 3, 2, 16), capability));
            CHECK(capability.supported);
            CHECK(capability.detail.empty());
            REQUIRE(declined(LimitsRequest(op, 20, 20, 2, 3, 2, 17), capability));
            CHECK_FALSE(capability.supported);
            CHECK(capability.reason == R::OpenclProviderUnsupportedContract);
            INFO(capability.detail);
            CHECK(capability.detail.find("kernel side 17 is above 16") != std::string::npos);
            CHECK(capability.detail.find("runs on ArrayFire") != std::string::npos);
        }
    }

    SECTION("the backward is taken up to 8,192 weights; above, only the forward") {
        cyxwiz::NeuralCapability capability;
        // 4 x 4 x 16 x 32 = 8,192: taken both ways
        CHECK_FALSE(declined(LimitsRequest(NeuralOp::Conv2dForward, 9, 9, 16, 32, 2, 4), capability));
        CHECK_FALSE(declined(LimitsRequest(NeuralOp::Conv2dBackward, 9, 9, 16, 32, 2, 4), capability));
        // 3 x 3 x 16 x 64 = 9,216: the forward taken, the backward declined
        CHECK_FALSE(declined(LimitsRequest(NeuralOp::Conv2dForward, 8, 8, 16, 64, 4, 3), capability));
        CHECK(capability.supported);
        REQUIRE(declined(LimitsRequest(NeuralOp::Conv2dBackward, 8, 8, 16, 64, 4, 3), capability));
        CHECK_FALSE(capability.supported);
        CHECK(capability.reason == R::OpenclProviderAboveRetentionCeiling);
        CHECK(std::string(cyxwiz::BackendFallbackReasonName(capability.reason)) ==
              "opencl_provider_above_retention_ceiling");
        INFO(capability.detail);
        CHECK(capability.detail.find("has 9,216 weights") != std::string::npos);
        CHECK(capability.detail.find("above 8,192") != std::string::npos);
        CHECK(capability.detail.find("measured 0.7x to 0.9x") != std::string::npos);
        CHECK(capability.detail.find("the forward stays on the provider") != std::string::npos);
    }

    SECTION("a launch of up to 4,000,000,000 multiply-adds is taken, a larger one declined") {
        // 1 x 1 x 1 kernel on 100 x 100 pixels, 100 output channels: 1,000,000
        // multiply-adds a sample
        const auto at = LimitsRequest(NeuralOp::Conv2dBackward, 100, 100, 1, 100, 4000, 1);
        const auto above = LimitsRequest(NeuralOp::Conv2dForward, 100, 100, 1, 100, 4001, 1);
        CHECK(limits::LaunchWork(at) == 4000000000u);
        CHECK(limits::LaunchWork(above) == 4001000000u);
        cyxwiz::NeuralCapability capability;
        CHECK_FALSE(declined(at, capability));
        for (const NeuralOp op : {NeuralOp::Conv2dForward, NeuralOp::Conv2dBackward}) {
            auto r = above;
            r.op = op;
            REQUIRE(declined(r, capability));
            CHECK(capability.reason == R::OpenclProviderUnsupportedContract);
            INFO(capability.detail);
            CHECK(capability.detail.find("4,001,000,000 multiply-adds a launch; above 4,000,000,000") !=
                  std::string::npos);
        }
        // Sizes whose product passes 64 bits count as the most there is, and
        // are declined
        const auto huge = LimitsRequest(NeuralOp::Conv2dForward, 23170, 23170, 1, 536870911, 536870911, 1);
        CHECK(limits::LaunchWork(huge) == std::numeric_limits<size_t>::max());
        CHECK(declined(huge, capability));
    }
}

// The OpenCL provider's direct convolution kernels against the layer's own
// ArrayFire path (providers turned off), on OpenCL device 0: the output and
// every gradient, with the provider required to have run both ways.
TEST_CASE("Conv2D on the OpenCL provider matches the layer's ArrayFire path",
          "[conv][conv2d][opencl]") {
    RestoreBackend restore;
    UseOpenclProviderDevice(restore);
    const Conv2dCase cases[] = {
        {"3x3, padding 1", 9, 9, 3, 5, 2, 3, 1, 1, true},
        {"5x5, padding 2", 11, 11, 2, 4, 2, 5, 1, 2, true},
        {"stride 2", 10, 10, 3, 6, 2, 3, 2, 1, true},
        {"padding 0", 8, 8, 4, 3, 2, 3, 1, 0, true},
        {"no bias", 9, 9, 3, 5, 2, 3, 1, 1, false},
        {"one channel in and out", 12, 12, 1, 1, 3, 3, 1, 1, true},
        {"non-square image", 7, 13, 3, 10, 2, 3, 1, 1, true},
        {"channels past one tile and one weight block", 6, 5, 40, 19, 3, 3, 1, 1, true},
        {"many pixels", 28, 28, 1, 8, 16, 3, 1, 1, true},
        {"kernel side 16, the largest taken", 20, 18, 2, 3, 2, 16, 1, 1, true},
        {"8,192 weights, the backward's ceiling", 9, 9, 16, 32, 2, 4, 1, 1, true},
    };
    for (const Conv2dCase& c : cases) {
        INFO(c.name);
        Conv2dRun provider;
        {
            const cyxwiz::ScopedNeuralProviderFailurePolicy fail(cyxwiz::NeuralProviderFailurePolicy::Fail);
            const cyxwiz::NeuralDispatchTally tally;
            provider = RunConv2d(c);
            for (const cyxwiz::NeuralOp op : {cyxwiz::NeuralOp::Conv2dForward, cyxwiz::NeuralOp::Conv2dBackward}) {
                const auto* entry = tally.Find("Conv2D", op, cyxwiz::DeviceType::OPENCL);
                INFO(cyxwiz::NeuralOpName(op));
                REQUIRE(entry != nullptr);
                CHECK(entry->provider_id == "cyxwiz.opencl-cell");
                CHECK(entry->ran == 1);
            }
        }
        CheckSameConv2d(c, provider, RunConv2dOnArrayFire(c));
    }
}

// Above the backward's ceiling the provider runs the forward and declines the
// backward, and the layer's ArrayFire backward reads only what both forwards
// leave (the input, the weights and the output's gradient): the gradients
// match a run on ArrayFire alone.
TEST_CASE("A Conv2D backward above the OpenCL provider's ceiling runs on ArrayFire after the provider's forward",
          "[conv][conv2d][opencl]") {
    RestoreBackend restore;
    UseOpenclProviderDevice(restore);
    const Conv2dCase cases[] = {
        {"16 to 64 channels at 8x8, 9,216 weights", 8, 8, 16, 64, 4, 3, 1, 1, true},
        {"32 to 32 channels, stride 2, no bias, 9,216 weights", 9, 9, 32, 32, 2, 3, 2, 1, false},
    };
    for (const Conv2dCase& c : cases) {
        INFO(c.name);
        Conv2dRun mixed;
        {
            const cyxwiz::ScopedNeuralProviderFailurePolicy fail(cyxwiz::NeuralProviderFailurePolicy::Fail);
            const cyxwiz::NeuralDispatchTally tally;
            mixed = RunConv2d(c);
            const auto* forward = tally.Find("Conv2D", cyxwiz::NeuralOp::Conv2dForward, cyxwiz::DeviceType::OPENCL);
            REQUIRE(forward != nullptr);
            CHECK(forward->provider_id == "cyxwiz.opencl-cell");
            CHECK(forward->ran == 1);
            const auto* backward =
                tally.Find("Conv2D", cyxwiz::NeuralOp::Conv2dBackward, cyxwiz::DeviceType::OPENCL);
            REQUIRE(backward != nullptr);
            INFO(backward->detail);
            CHECK(backward->ran == 0);
            CHECK(backward->failed == 0);
            CHECK(backward->declined == 1);
            CHECK(backward->provider_id == "cyxwiz.opencl-cell");
            CHECK(backward->reason == "opencl_provider_above_retention_ceiling");
        }
        CheckSameConv2d(c, mixed, RunConv2dOnArrayFire(c));
    }
}

// What the provider's kernels cannot hold is declined before any launch, so
// the layer runs on ArrayFire instead of failing: a kernel side above 16 both
// ways, and a call above the work bound of one launch.
TEST_CASE("The OpenCL provider declines Conv2D it cannot hold, and the layer runs on ArrayFire",
          "[conv][conv2d][opencl]") {
    RestoreBackend restore;
    UseOpenclProviderDevice(restore);

    const Conv2dCase wide = {"kernel side 17", 20, 18, 2, 3, 2, 17, 1, 1, true};
    Conv2dRun declined;
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy fail(cyxwiz::NeuralProviderFailurePolicy::Fail);
        const cyxwiz::NeuralDispatchTally tally;
        declined = RunConv2d(wide);
        for (const cyxwiz::NeuralOp op : {cyxwiz::NeuralOp::Conv2dForward, cyxwiz::NeuralOp::Conv2dBackward}) {
            const auto* entry = tally.Find("Conv2D", op, cyxwiz::DeviceType::OPENCL);
            INFO(cyxwiz::NeuralOpName(op));
            REQUIRE(entry != nullptr);
            INFO(entry->detail);
            CHECK(entry->ran == 0);
            CHECK(entry->failed == 0);
            CHECK(entry->declined == 1);
            CHECK(entry->reason == "opencl_provider_unsupported_contract");
            CHECK(entry->detail.find("kernel side 17 is above 16") != std::string::npos);
        }
    }
    CheckSameConv2d(wide, declined, RunConv2dOnArrayFire(wide));

    // Above the work bound (a batch of 64 of 64 -> 64 channels at 224 x 224:
    // 118,380,036,096 multiply-adds a launch): no provider is chosen, and a
    // call made anyway is refused before it touches a buffer
    const auto serving = cyxwiz::NeuralProviderRegistry::Instance().ListServing(cyxwiz::CaptureCurrentNeuralDeviceTarget());
    REQUIRE_FALSE(serving.empty());
    cyxwiz::Conv2dProviderShape shape;
    shape.batch = 64;
    shape.height = shape.width = 224;
    shape.in_channels = shape.out_channels = 64;
    shape.kernel = 3;
    shape.padding = 1;
    shape.bias = true;
    for (const cyxwiz::NeuralOp op : {cyxwiz::NeuralOp::Conv2dForward, cyxwiz::NeuralOp::Conv2dBackward}) {
        INFO(cyxwiz::NeuralOpName(op));
        const auto request = cyxwiz::Conv2dProviderRequest(op, cyxwiz::CaptureCurrentNeuralDeviceTarget(), shape);
        CHECK(cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request) == nullptr);
        const cyxwiz::NeuralCapability capability = serving.front()->QueryCapability(request);
        INFO(capability.detail);
        CHECK_FALSE(capability.supported);
        CHECK(capability.reason == cyxwiz::BackendFallbackReason::OpenclProviderUnsupportedContract);
        CHECK(capability.detail.find("118,380,036,096 multiply-adds a launch") != std::string::npos);
        cyxwiz::NeuralDeviceOpBuffers no_buffers;
        const cyxwiz::NeuralOpStatus refused = serving.front()->ExecuteDevice(request, no_buffers);
        CHECK_FALSE(refused.ok);
        CHECK(refused.reason == cyxwiz::BackendFallbackReason::OpenclProviderUnsupportedContract);
    }
}
