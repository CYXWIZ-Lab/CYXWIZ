#include <catch2/catch_test_macros.hpp>

// The small-network ops' contract the provider modules that serve them apply
// (one header in the providers' folder, not a public one).
#include "../../cyxwiz-backend/src/algorithms/providers/neural_mlp_contract.h"
#include "../../cyxwiz-backend/src/algorithms/providers/neural_provider_modules.h"
#include "../../cyxwiz-backend/src/algorithms/providers/opencl_mlp_ceiling.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cstddef>
#include <string>
#include <vector>

namespace {

// CartPole's policy (4-64-64-2, tanh) at `rows` rows, alone or with its value
// network (4-64-64-1, tanh)
cyxwiz::NeuralOpRequest Reference(cyxwiz::NeuralOp op, size_t rows, bool pair) {
    cyxwiz::NeuralOpRequest r;
    r.op = op;
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.batch = rows;
    r.training = op == cyxwiz::NeuralOp::MlpBackward;
    r.mlp_layers = 3;
    const size_t widths[] = {4, 64, 64, 2};
    for (size_t l = 0; l < 4; ++l) r.mlp_widths[l] = widths[l];
    r.mlp_activations[0] = r.mlp_activations[1] = cyxwiz::NeuralActivation::Tanh;
    if (pair) {
        r.mlp_networks = 2;
        r.mlp2_layers = 3;
        const size_t value[] = {4, 64, 64, 1};
        for (size_t l = 0; l < 4; ++l) r.mlp2_widths[l] = value[l];
        r.mlp2_activations[0] = r.mlp2_activations[1] = cyxwiz::NeuralActivation::Tanh;
    }
    return r;
}

// The forward's buffers for `r`: X, each network's W, b ... -> each Y[, each Z]
cyxwiz::NeuralDeviceOpBuffers ForwardBuffers(const cyxwiz::NeuralOpRequest& r) {
    cyxwiz::NeuralDeviceOpBuffers b;
    b.inputs.push_back({nullptr, r.batch * r.mlp_widths[0]});
    for (size_t n = 0; n < r.mlp_networks; ++n) {
        const auto c = cyxwiz::mlp_contract::ChainOf(r, n);
        for (size_t l = 0; l < c.layers; ++l) {
            b.inputs.push_back({nullptr, c.widths[l + 1] * c.widths[l]});
            b.inputs.push_back({nullptr, c.widths[l + 1]});
        }
    }
    for (size_t n = 0; n < r.mlp_networks; ++n) {
        const auto c = cyxwiz::mlp_contract::ChainOf(r, n);
        b.outputs.push_back({nullptr, r.batch * c.widths[c.layers]});
    }
    if (r.training)
        for (size_t n = 0; n < r.mlp_networks; ++n)
            b.outputs.push_back({nullptr, r.batch * cyxwiz::mlp_contract::ZWidth(cyxwiz::mlp_contract::ChainOf(r, n))});
    return b;
}

// The backward's: X, each network's W ..., Z, dY -> each network's dW, db
// ...[, each dX]
cyxwiz::NeuralDeviceOpBuffers BackwardBuffers(const cyxwiz::NeuralOpRequest& r) {
    cyxwiz::NeuralDeviceOpBuffers b;
    b.inputs.push_back({nullptr, r.batch * r.mlp_widths[0]});
    for (size_t n = 0; n < r.mlp_networks; ++n) {
        const auto c = cyxwiz::mlp_contract::ChainOf(r, n);
        for (size_t l = 0; l < c.layers; ++l) {
            b.inputs.push_back({nullptr, c.widths[l + 1] * c.widths[l]});
            if (r.mlp_parameter_gradients) {
                b.outputs.push_back({nullptr, c.widths[l + 1] * c.widths[l]});
                b.outputs.push_back({nullptr, c.widths[l + 1]});
            }
        }
        b.inputs.push_back({nullptr, r.batch * cyxwiz::mlp_contract::ZWidth(c)});
        b.inputs.push_back({nullptr, r.batch * c.widths[c.layers]});
    }
    if (r.mlp_input_gradient)
        for (size_t n = 0; n < r.mlp_networks; ++n) b.outputs.push_back({nullptr, r.batch * r.mlp_widths[0]});
    return b;
}

}  // namespace

TEST_CASE("The small-network contract is one rule for every provider module", "[neural_provider][mlp][contract]") {
    using cyxwiz::NeuralOp;
    using cyxwiz::mlp_contract::Error;

    SECTION("one or two networks, a rollout step or a minibatch, are taken") {
        for (const bool pair : {false, true}) {
            INFO((pair ? "two networks" : "one network"));
            CHECK(Error(Reference(NeuralOp::MlpForward, 1, pair)).empty());
            CHECK(Error(Reference(NeuralOp::MlpForward, size_t{1} << 20, pair)).empty());
            CHECK(Error(Reference(NeuralOp::MlpBackward, 256, pair)).empty());
            CHECK(Error(Reference(NeuralOp::MlpBackward, size_t{1} << 16, pair)).empty());
        }
        // The most: 8 layers, a 1,024-wide input, 512-wide layers
        auto r = Reference(NeuralOp::MlpForward, 8, false);
        r.mlp_layers = 8;
        r.mlp_widths[0] = 1024;
        for (size_t l = 1; l <= 8; ++l) r.mlp_widths[l] = 512;
        CHECK(Error(r).empty());
    }

    SECTION("each rule refuses with its own reason") {
        auto r = Reference(NeuralOp::MlpForward, 8, true);
        r.device_resident = false;
        CHECK(Error(r) == "mlp ops run device-resident only");

        r = Reference(NeuralOp::MlpForward, 8, true);
        r.dtype = cyxwiz::DataType::Float64;
        CHECK(Error(r) == "mlp ops are Float32 only");

        for (const size_t networks : {size_t{0}, size_t{3}}) {
            r = Reference(NeuralOp::MlpForward, 8, true);
            r.mlp_networks = networks;
            CHECK(Error(r) == "mlp runs one or two networks per launch");
        }

        for (const size_t rows : {size_t{0}, (size_t{1} << 20) + 1}) {
            r = Reference(NeuralOp::MlpForward, rows, false);
            CHECK(Error(r) == "mlp needs 1 to 1,048,576 rows");
        }
        r = Reference(NeuralOp::MlpBackward, (size_t{1} << 16) + 1, false);
        CHECK(Error(r) == "mlp_backward takes up to 65,536 rows");

        r = Reference(NeuralOp::MlpBackward, 64, false);
        r.mlp_parameter_gradients = false;
        r.mlp_input_gradient = false;
        CHECK(Error(r) == "mlp_backward gives the parameters' gradients, the input's, or both");

        r = Reference(NeuralOp::MlpForward, 8, true);
        r.mlp2_widths[0] = 5;
        CHECK(Error(r) == "two mlp networks need the same input width");

        r = Reference(NeuralOp::MlpForward, 8, true);
        r.mlp2_layers = 0;
        CHECK(Error(r) == "mlp needs 1 to 8 layers");
        r = Reference(NeuralOp::MlpForward, 8, false);
        r.mlp_layers = 9;
        CHECK(Error(r) == "mlp needs 1 to 8 layers");

        r = Reference(NeuralOp::MlpForward, 8, false);
        r.mlp_widths[0] = 1025;
        CHECK(Error(r) == "mlp input width must be 1 to 1024");

        r = Reference(NeuralOp::MlpForward, 8, true);
        r.mlp2_widths[2] = 513;
        CHECK(Error(r) == "mlp layer widths must be 1 to 512");
        r = Reference(NeuralOp::MlpForward, 8, false);
        r.mlp_widths[3] = 0;
        CHECK(Error(r) == "mlp layer widths must be 1 to 512");

        r = Reference(NeuralOp::MlpForward, 8, false);
        r.mlp_activations[1] = cyxwiz::NeuralActivation::SquaredRelu;
        CHECK(Error(r) == "mlp activation not supported (none, relu, leaky relu, elu, selu, gelu, swish, tanh, sigmoid)");

        r = Reference(NeuralOp::MlpForward, 8, false);
        r.op = NeuralOp::AdamStep;
        CHECK(Error(r) == "adam_step is not a small-network op");
    }
}

TEST_CASE("The small-network buffers are one rule for every provider module", "[neural_provider][mlp][contract]") {
    using cyxwiz::NeuralOp;
    using cyxwiz::mlp_contract::BufferError;
    const std::string forward_layout =
        "mlp_forward buffers do not match the request (X, each network's W_1, b_1 ... -> each Y[, each Z])";
    const std::string backward_layout =
        "mlp_backward buffers do not match the request (X, each network's W_1 ... W_L, Z, dY -> "
        "each network's dW_1, db_1 ...[, each dX])";

    SECTION("the forward, with and without Z") {
        for (const bool pair : {false, true})
            for (const bool training : {false, true}) {
                INFO((pair ? "two networks" : "one network") << (training ? ", training" : ""));
                auto r = Reference(NeuralOp::MlpForward, 8, pair);
                r.training = training;
                const auto good = ForwardBuffers(r);
                CHECK(BufferError(r, good).empty());
                // Every buffer one value off is refused
                for (size_t i = 0; i < good.inputs.size(); ++i) {
                    auto bad = good;
                    ++bad.inputs[i].elements;
                    CHECK(BufferError(r, bad) == forward_layout);
                }
                for (size_t o = 0; o < good.outputs.size(); ++o) {
                    auto bad = good;
                    ++bad.outputs[o].elements;
                    CHECK(BufferError(r, bad) == forward_layout);
                }
                auto missing = good;
                missing.outputs.pop_back();
                CHECK(BufferError(r, missing) == forward_layout);
            }
    }

    SECTION("the backward, with the parameters' gradients, the input's, or both") {
        for (const bool pair : {false, true})
            for (const bool parameters : {false, true})
                for (const bool input : {false, true}) {
                    if (!parameters && !input) continue;
                    INFO((pair ? "two networks" : "one network") << (parameters ? ", dW" : "") << (input ? ", dX" : ""));
                    auto r = Reference(NeuralOp::MlpBackward, 64, pair);
                    r.mlp_parameter_gradients = parameters;
                    r.mlp_input_gradient = input;
                    const auto good = BackwardBuffers(r);
                    CHECK(BufferError(r, good).empty());
                    for (size_t i = 0; i < good.inputs.size(); ++i) {
                        auto bad = good;
                        ++bad.inputs[i].elements;
                        CHECK(BufferError(r, bad) == backward_layout);
                    }
                    for (size_t o = 0; o < good.outputs.size(); ++o) {
                        auto bad = good;
                        ++bad.outputs[o].elements;
                        CHECK(BufferError(r, bad) == backward_layout);
                    }
                    auto extra = good;
                    extra.outputs.push_back({nullptr, 1});
                    CHECK(BufferError(r, extra) == backward_layout);
                }
    }
}

TEST_CASE("The registry of record's small-network reference requests are ones the contract takes",
          "[neural_provider][mlp][contract]") {
    for (const auto device : {cyxwiz::DeviceType::CUDA, cyxwiz::DeviceType::OPENCL}) {
        INFO(static_cast<int>(device));
        const cyxwiz::DeclaredComputePath* entry =
            cyxwiz::FindDeclaredComputePath(cyxwiz::GpuOperationFamily::FusedMlp, device);
        REQUIRE(entry != nullptr);
        const auto requests = cyxwiz::ReferenceProviderRequests(*entry, {device, 0});
        REQUIRE(requests.size() == 2);
        for (const auto& request : requests) CHECK(cyxwiz::mlp_contract::Error(request).empty());
    }
}

// The OpenCL provider's ceiling, as its QueryCapability applies it after the
// contract. No OpenCL device is needed: the rule is a function of the request.
TEST_CASE("The OpenCL provider leaves small-network calls above its ceiling on ArrayFire",
          "[neural_provider][mlp][contract]") {
    using cyxwiz::opencl_mlp_ceiling::Declines;
    using cyxwiz::opencl_mlp_ceiling::Work;
    const size_t ceiling = cyxwiz::provider_modules::kOpenclMlpCeilingWorkDefault;
    CHECK(ceiling == 5000000u);
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    CHECK(cyxwiz::OpenclProviderMlpCeilingWork() == ceiling);
#endif

    // The work: rows x the sum over the networks and layers of inputs x units
    // (CartPole's policy 4*64 + 64*64 + 64*2 = 4,480; its value network 4,416)
    CHECK(Work(Reference(cyxwiz::NeuralOp::MlpForward, 1, false)) == 4480u);
    CHECK(Work(Reference(cyxwiz::NeuralOp::MlpForward, 8, true)) == 8u * 8896u);
    CHECK(Work(Reference(cyxwiz::NeuralOp::MlpBackward, 256, true)) == 256u * 8896u);
    CHECK(cyxwiz::opencl_mlp_ceiling::Grouped(5000000) == "5,000,000");
    CHECK(cyxwiz::opencl_mlp_ceiling::Grouped(999) == "999");

    SECTION("at or under the ceiling: taken, the capability untouched") {
        cyxwiz::NeuralCapability capability;
        capability.supported = true;
        for (const auto op : {cyxwiz::NeuralOp::MlpForward, cyxwiz::NeuralOp::MlpBackward}) {
            CHECK_FALSE(Declines(Reference(op, 256, true), ceiling, capability));  // 2,277,376
            CHECK_FALSE(Declines(Reference(op, 562, true), ceiling, capability));  // 4,999,552
        }
        CHECK(capability.supported);
        CHECK(capability.detail.empty());
        auto at = Reference(cyxwiz::NeuralOp::MlpForward, 1, false);
        CHECK_FALSE(Declines(at, Work(at), capability));  // exactly at it
    }

    SECTION("above it: declined with its own reason, the work, the ceiling and the measurements") {
        cyxwiz::NeuralCapability capability;
        capability.supported = true;
        const auto r = Reference(cyxwiz::NeuralOp::MlpBackward, 563, true);  // 5,008,448
        REQUIRE(cyxwiz::mlp_contract::Error(r).empty());
        REQUIRE(Declines(r, ceiling, capability));
        CHECK_FALSE(capability.supported);
        CHECK(capability.reason == cyxwiz::BackendFallbackReason::OpenclProviderAboveRetentionCeiling);
        CHECK(std::string(cyxwiz::BackendFallbackReasonName(capability.reason)) ==
              "opencl_provider_above_retention_ceiling");
        INFO(capability.detail);
        CHECK(capability.detail.find("this call is 5,008,448 rows x weights") != std::string::npos);
        CHECK(capability.detail.find("above 5,000,000") != std::string::npos);
        CHECK(capability.detail.find("measured 0.3x to 0.9x") != std::string::npos);
        CHECK(capability.detail.find("stays on ArrayFire") != std::string::npos);
    }

    SECTION("the forward and the backward of one shape get one answer, and fewer rows are never refused") {
        for (size_t rows = 1; rows <= 4096; rows *= 2) {
            cyxwiz::NeuralCapability forward, backward;
            const bool f = Declines(Reference(cyxwiz::NeuralOp::MlpForward, rows, true), ceiling, forward);
            const bool b = Declines(Reference(cyxwiz::NeuralOp::MlpBackward, rows, true), ceiling, backward);
            CHECK(f == b);
            if (!f) {  // taken at `rows`: taken at every smaller count
                cyxwiz::NeuralCapability fewer;
                CHECK_FALSE(Declines(Reference(cyxwiz::NeuralOp::MlpBackward, rows / 2 + 1, true), ceiling, fewer));
            }
        }
    }

    SECTION("a ceiling of 0 declines nothing") {
        cyxwiz::NeuralCapability capability;
        CHECK_FALSE(Declines(Reference(cyxwiz::NeuralOp::MlpBackward, 65536, true), 0, capability));
    }

    SECTION("the registry of record's reference requests are under it") {
        const cyxwiz::DeclaredComputePath* entry =
            cyxwiz::FindDeclaredComputePath(cyxwiz::GpuOperationFamily::FusedMlp, cyxwiz::DeviceType::OPENCL);
        REQUIRE(entry != nullptr);
        for (const auto& request : cyxwiz::ReferenceProviderRequests(*entry, {cyxwiz::DeviceType::OPENCL, 0})) {
            cyxwiz::NeuralCapability capability;
            CHECK_FALSE(Declines(request, ceiling, capability));
        }
    }
}
