#include <catch2/catch_test_macros.hpp>

// The PPO contracts (sampling, the loss, the advantages) the provider modules
// that serve them apply (one header in the providers' folder, not a public
// one).
#include "../../cyxwiz-backend/src/algorithms/providers/neural_ppo_contract.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace {

cyxwiz::NeuralOpRequest ReferenceGae() {
    cyxwiz::NeuralOpRequest r;
    r.op = cyxwiz::NeuralOp::PpoGae;
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.batch = 8;
    r.ppo_steps = 256;
    return r;
}

// A rollout step's sampling (CartPole: 8 copies, 2 choices) or a minibatch's
// loss (64 rows, 6 actions)
cyxwiz::NeuralOpRequest Reference(cyxwiz::NeuralOp op) {
    cyxwiz::NeuralOpRequest r;
    r.op = op;
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.batch = op == cyxwiz::NeuralOp::PpoSample ? 8 : 64;
    r.ppo_discrete = op == cyxwiz::NeuralOp::PpoSample;
    r.ppo_width = op == cyxwiz::NeuralOp::PpoSample ? 2 : 6;
    return r;
}

cyxwiz::NeuralDeviceOpBuffers Buffers(const std::vector<size_t>& inputs, const std::vector<size_t>& outputs) {
    cyxwiz::NeuralDeviceOpBuffers b;
    for (const size_t n : inputs) b.inputs.push_back({nullptr, n});
    for (const size_t n : outputs) b.outputs.push_back({nullptr, n});
    return b;
}

}  // namespace

TEST_CASE("The GAE contract is one rule for every provider module", "[neural_provider][ppo][contract]") {
    using cyxwiz::ppo_contract::Error;
    using cyxwiz::ppo_contract::kMaxGaeElements;

    SECTION("the reference request and the largest call are taken") {
        CHECK(Error(ReferenceGae()).empty());
        auto r = ReferenceGae();
        r.batch = 1;
        r.ppo_steps = 1;
        CHECK(Error(r).empty());
        r.ppo_steps = kMaxGaeElements;
        CHECK(Error(r).empty());
        r.batch = 64;
        r.ppo_steps = kMaxGaeElements / 64;
        CHECK(Error(r).empty());
        r.batch = kMaxGaeElements;
        r.ppo_steps = 1;
        CHECK(Error(r).empty());
    }

    SECTION("each rule refuses with its own reason") {
        auto r = ReferenceGae();
        r.device_resident = false;
        CHECK(Error(r) == "ppo_gae runs device-resident only");

        r = ReferenceGae();
        r.dtype = cyxwiz::DataType::Float64;
        CHECK(Error(r) == "ppo_gae is Float32 only");

        const std::string sizes = "ppo_gae needs 1 to 2^26 steps x copies";
        r = ReferenceGae();
        r.batch = 0;
        CHECK(Error(r) == sizes);
        r = ReferenceGae();
        r.ppo_steps = 0;
        CHECK(Error(r) == sizes);
        r = ReferenceGae();
        r.batch = 64;
        r.ppo_steps = kMaxGaeElements / 64 + 1;
        CHECK(Error(r) == sizes);
        // A product past size_t is refused, not wrapped round to a small one
        r.batch = std::numeric_limits<size_t>::max() / 2 + 1;
        r.ppo_steps = 2;
        CHECK(Error(r) == sizes);
    }
}

TEST_CASE("The sampling and loss contracts are one rule for every provider module",
          "[neural_provider][ppo][contract]") {
    using cyxwiz::NeuralOp;
    using cyxwiz::ppo_contract::Error;
    using cyxwiz::ppo_contract::kMaxActions;
    using cyxwiz::ppo_contract::kMaxChoices;
    using cyxwiz::ppo_contract::kMaxLossRows;
    using cyxwiz::ppo_contract::kMaxSampleRows;

    SECTION("the reference requests and the largest calls are taken") {
        for (const NeuralOp op : {NeuralOp::PpoSample, NeuralOp::PpoLoss}) {
            INFO(cyxwiz::NeuralOpName(op));
            auto r = Reference(op);
            CHECK(Error(r).empty());
            r.batch = 1;
            r.ppo_width = 1;
            CHECK(Error(r).empty());
            r.batch = op == NeuralOp::PpoSample ? kMaxSampleRows : kMaxLossRows;
            r.ppo_discrete = true;
            r.ppo_width = kMaxChoices;
            CHECK(Error(r).empty());
            r.ppo_discrete = false;
            r.ppo_width = kMaxActions;
            CHECK(Error(r).empty());
        }
    }

    SECTION("each rule refuses with its own reason") {
        for (const NeuralOp op : {NeuralOp::PpoSample, NeuralOp::PpoLoss}) {
            const std::string name = cyxwiz::NeuralOpName(op);
            INFO(name);
            auto r = Reference(op);
            r.device_resident = false;
            CHECK(Error(r) == name + " runs device-resident only");

            r = Reference(op);
            r.dtype = cyxwiz::DataType::Float64;
            CHECK(Error(r) == name + " is Float32 only");

            const std::string rows = op == NeuralOp::PpoSample ? "ppo_sample takes 1 to 1,048,576 rows"
                                                               : "ppo_loss takes 1 to 65,536 rows";
            r = Reference(op);
            r.batch = 0;
            CHECK(Error(r) == rows);
            r.batch = (op == NeuralOp::PpoSample ? kMaxSampleRows : kMaxLossRows) + 1;
            CHECK(Error(r) == rows);

            const std::string widths = name + " takes 1 to 64 choices or 1 to 32 actions";
            r = Reference(op);
            r.ppo_width = 0;
            CHECK(Error(r) == widths);
            r.ppo_discrete = true;
            r.ppo_width = kMaxChoices + 1;
            CHECK(Error(r) == widths);
            r.ppo_discrete = false;
            r.ppo_width = kMaxActions + 1;
            CHECK(Error(r) == widths);
        }
        auto r = Reference(NeuralOp::PpoLoss);
        r.op = NeuralOp::AdamStep;
        CHECK(Error(r) == "adam_step is not one of PPO's operations");
    }
}

TEST_CASE("The PPO buffers are one rule for every provider module", "[neural_provider][ppo][contract]") {
    using cyxwiz::NeuralOp;
    using cyxwiz::ppo_contract::BufferError;

    auto sample = Reference(NeuralOp::PpoSample);  // 8 rows, 2 choices
    CHECK(BufferError(sample, Buffers({16, 8}, {24})).empty());
    CHECK(BufferError(sample, Buffers({16, 8, 2}, {24})) ==
          "ppo_sample buffers do not match (head, value[, log_std] -> packed)");
    sample.ppo_discrete = false;  // 8 rows, 2 actions: the actions row by row
    CHECK(BufferError(sample, Buffers({16, 8, 2}, {32})).empty());
    CHECK_FALSE(BufferError(sample, Buffers({16, 8, 2}, {24})).empty());

    auto loss = Reference(NeuralOp::PpoLoss);  // 64 rows, 6 actions
    CHECK(BufferError(loss, Buffers({384, 64, 384, 64, 64, 64, 64, 6}, {384, 64, 64, 6, 6})).empty());
    CHECK_FALSE(BufferError(loss, Buffers({384, 64, 384, 64, 64, 64, 64, 6}, {384, 64, 64, 6})).empty());
    loss.ppo_discrete = true;  // the actions are indices; no log_std
    CHECK(BufferError(loss, Buffers({384, 64, 64, 64, 64, 64, 64}, {384, 64, 64, 6})).empty());
    CHECK(BufferError(loss, Buffers({384, 64, 384, 64, 64, 64, 64}, {384, 64, 64, 6})) ==
          "ppo_loss buffers do not match (head, value, actions, old_log_prob, advantages, returns, "
          "old_values[, log_std] -> grad_head, grad_value, log_prob, statistics[, grad_log_std])");

    const auto gae = ReferenceGae();  // 256 steps of 8 copies
    CHECK(BufferError(gae, Buffers({2048, 2048, 2048, 8}, {2048, 2048})).empty());
    CHECK(BufferError(gae, Buffers({2048, 2048, 2048, 256}, {2048, 2048})) ==
          "ppo_gae buffers do not match (rewards, values, dones, last_values -> advantages, returns)");
}

TEST_CASE("The registry of record's PPO reference requests are ones the contract takes",
          "[neural_provider][ppo][contract]") {
    using cyxwiz::GpuOperationFamily;
    for (const auto family : {GpuOperationFamily::PpoSample, GpuOperationFamily::PpoLoss, GpuOperationFamily::PpoGae}) {
        for (const auto device : {cyxwiz::DeviceType::CUDA, cyxwiz::DeviceType::OPENCL}) {
            INFO(cyxwiz::GpuOperationFamilyName(family) << " " << static_cast<int>(device));
            const cyxwiz::DeclaredComputePath* entry = cyxwiz::FindDeclaredComputePath(family, device);
            REQUIRE(entry != nullptr);
            const auto requests = cyxwiz::ReferenceProviderRequests(*entry, {device, 0});
            REQUIRE(requests.size() == 1);
            CHECK(cyxwiz::ppo_contract::Error(requests.front()).empty());
            if (family == GpuOperationFamily::PpoGae) {
                CHECK(requests.front().batch == 8);
                CHECK(requests.front().ppo_steps == 256);
            }
        }
    }
}
