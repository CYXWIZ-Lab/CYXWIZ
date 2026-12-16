#include <catch2/catch_test_macros.hpp>

// The joint Adam step's contract the provider modules that serve it apply
// (one header in the providers' folder, not a public one).
#include "../../cyxwiz-backend/src/algorithms/providers/neural_adam_contract.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace {

// The bias corrections of a first step, as AdamOptimizer::StepTogether gives them
cyxwiz::NeuralOpRequest Reference(size_t tensors) {
    cyxwiz::NeuralOpRequest r;
    r.op = cyxwiz::NeuralOp::AdamStep;
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.adam_tensors = tensors;
    r.adam_learning_rate = 3e-4f;
    r.adam_bias_correction1 = 1.0f - r.adam_beta1;
    r.adam_bias_correction2 = 1.0f - r.adam_beta2;
    r.adam_max_norm = 0.5f;
    return r;
}

// Each tensor's param, grad, m, v and param', m', v' of `counts[t]` values
cyxwiz::NeuralDeviceOpBuffers Buffers(const std::vector<size_t>& counts) {
    cyxwiz::NeuralDeviceOpBuffers b;
    for (const size_t n : counts) {
        for (int i = 0; i < 4; ++i) b.inputs.push_back({nullptr, n});
        for (int i = 0; i < 3; ++i) b.outputs.push_back({nullptr, n});
    }
    return b;
}

}  // namespace

TEST_CASE("The joint Adam contract is one rule for every provider module", "[neural_provider][adam][contract]") {
    using cyxwiz::adam_contract::Error;
    using cyxwiz::NeuralOpRequest;

    SECTION("one tensor up to the most are taken, clipped or not") {
        for (const size_t tensors : {size_t{1}, size_t{12}, NeuralOpRequest::kMaxAdamTensors}) {
            INFO(tensors << " tensors");
            auto r = Reference(tensors);
            CHECK(Error(r).empty());
            r.adam_max_norm = 0.0f;
            CHECK(Error(r).empty());
        }
    }

    SECTION("each rule refuses with its own reason") {
        auto r = Reference(12);
        r.device_resident = false;
        CHECK(Error(r) == "adam_step runs device-resident only");

        r = Reference(12);
        r.dtype = cyxwiz::DataType::Float64;
        CHECK(Error(r) == "adam_step is Float32 only");

        r = Reference(0);
        CHECK(Error(r) == "adam_step takes 1 to 32 tensors");
        r = Reference(NeuralOpRequest::kMaxAdamTensors + 1);
        CHECK(Error(r) == "adam_step takes 1 to 32 tensors");

        for (const float bad : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN()}) {
            r = Reference(12);
            r.adam_bias_correction1 = bad;
            CHECK(Error(r) == "adam_step needs positive bias corrections");
            r = Reference(12);
            r.adam_bias_correction2 = bad;
            CHECK(Error(r) == "adam_step needs positive bias corrections");
        }

        r = Reference(12);
        r.op = cyxwiz::NeuralOp::PpoLoss;
        CHECK(Error(r) == "ppo_loss is not the joint Adam step");
    }
}

TEST_CASE("The joint Adam buffers are one rule for every provider module", "[neural_provider][adam][contract]") {
    using cyxwiz::adam_contract::BufferError;
    const auto r = Reference(3);
    CHECK(BufferError(r, Buffers({256, 64, 1})).empty());

    const std::string layout =
        "adam_step buffers do not match the request (param, grad, m, v -> param', m', v' per tensor)";
    CHECK(BufferError(r, Buffers({256, 64})) == layout);
    auto missing_output = Buffers({256, 64, 1});
    missing_output.outputs.pop_back();
    CHECK(BufferError(r, missing_output) == layout);

    const std::string sizes = "adam_step: a tensor's param, grad, m, v and outputs differ in size";
    CHECK(BufferError(r, Buffers({256, 0, 1})) == sizes);
    for (size_t slot = 0; slot < 7; ++slot) {
        INFO("slot " << slot);
        auto b = Buffers({256, 64, 1});
        auto& buffer = slot < 4 ? b.inputs[4 + slot] : b.outputs[3 + slot - 4];
        buffer.elements = 65;
        CHECK(BufferError(r, b) == sizes);
    }

    // The gradients' norm: one more output of one value, with the clip on
    auto with_norm = Buffers({256, 64, 1});
    CHECK_FALSE(cyxwiz::adam_contract::WantsNorm(r, with_norm));
    with_norm.outputs.push_back({nullptr, 1});
    CHECK(cyxwiz::adam_contract::WantsNorm(r, with_norm));
    CHECK(BufferError(r, with_norm).empty());
    const std::string norm = "adam_step: the norm output is one value, with the clip on";
    auto unclipped = r;
    unclipped.adam_max_norm = 0.0f;
    CHECK(BufferError(unclipped, with_norm) == norm);
    with_norm.outputs.back().elements = 2;
    CHECK(BufferError(r, with_norm) == norm);
}

TEST_CASE("The registry of record's Adam reference request is one the contract takes",
          "[neural_provider][adam][contract]") {
    for (const auto device : {cyxwiz::DeviceType::CUDA, cyxwiz::DeviceType::OPENCL}) {
        INFO(static_cast<int>(device));
        const cyxwiz::DeclaredComputePath* entry =
            cyxwiz::FindDeclaredComputePath(cyxwiz::GpuOperationFamily::JointAdam, device);
        REQUIRE(entry != nullptr);
        const auto requests = cyxwiz::ReferenceProviderRequests(*entry, {device, 0});
        REQUIRE(requests.size() == 1);
        CHECK(cyxwiz::adam_contract::Error(requests.front()).empty());
        CHECK(requests.front().adam_tensors == 13);
    }
}
