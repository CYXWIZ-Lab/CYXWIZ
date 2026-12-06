#include <catch2/catch_test_macros.hpp>

// The GAE contract the provider modules that serve PPO's advantages apply
// (one header in the providers' folder, not a public one).
#include "../../cyxwiz-backend/src/algorithms/providers/neural_ppo_gae_contract.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cstddef>
#include <limits>
#include <string>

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

}  // namespace

TEST_CASE("The GAE contract is one rule for every provider module", "[neural_provider][ppo][contract]") {
    using cyxwiz::ppo_gae_contract::Error;
    using cyxwiz::ppo_gae_contract::kMaxElements;

    SECTION("the reference request and the largest call are taken") {
        CHECK(Error(ReferenceGae()).empty());
        auto r = ReferenceGae();
        r.batch = 1;
        r.ppo_steps = 1;
        CHECK(Error(r).empty());
        r.ppo_steps = kMaxElements;
        CHECK(Error(r).empty());
        r.batch = 64;
        r.ppo_steps = kMaxElements / 64;
        CHECK(Error(r).empty());
        r.batch = kMaxElements;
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
        r.ppo_steps = kMaxElements / 64 + 1;
        CHECK(Error(r) == sizes);
        // A product past size_t is refused, not wrapped round to a small one
        r.batch = std::numeric_limits<size_t>::max() / 2 + 1;
        r.ppo_steps = 2;
        CHECK(Error(r) == sizes);
    }

    SECTION("the registry of record's reference request for GAE is one the contract takes") {
        for (const auto device : {cyxwiz::DeviceType::CUDA, cyxwiz::DeviceType::OPENCL}) {
            const cyxwiz::DeclaredComputePath* entry =
                cyxwiz::FindDeclaredComputePath(cyxwiz::GpuOperationFamily::PpoGae, device);
            REQUIRE(entry != nullptr);
            const auto requests = cyxwiz::ReferenceProviderRequests(*entry, {device, 0});
            REQUIRE(requests.size() == 1);
            CHECK(requests.front().batch == 8);
            CHECK(requests.front().ppo_steps == 256);
            CHECK(Error(requests.front()).empty());
        }
    }
}
