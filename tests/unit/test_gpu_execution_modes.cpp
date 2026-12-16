#include <catch2/catch_test_macros.hpp>

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include "../../cyxwiz-engine/tests/support/test_device_switch.h"

#include <arrayfire.h>

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

TEST_CASE("GPU execution mode and family names pin the declared spellings",
          "[gpu_execution][taxonomy]") {
    using namespace cyxwiz;

    CHECK(std::string(GpuExecutionModeName(
              GpuExecutionMode::DirectArrayFire)) == "direct_arrayfire");
    CHECK(std::string(GpuExecutionModeName(
              GpuExecutionMode::StagedArrayFire)) == "staged_arrayfire");
    CHECK(std::string(GpuExecutionModeName(
              GpuExecutionMode::NativeProvider)) == "native_provider");
    CHECK(std::string(GpuExecutionModeName(GpuExecutionMode::Cpu)) == "cpu");
    CHECK(std::string(GpuExecutionModeName(
              GpuExecutionMode::Unsupported)) == "unsupported");

    CHECK(std::string(GpuOperationFamilyName(
              GpuOperationFamily::Recurrent)) == "recurrent");
    CHECK(std::string(GpuOperationFamilyName(
              GpuOperationFamily::AttentionNormalization)) ==
          "attention_normalization");
    CHECK(std::string(GpuOperationFamilyName(
              GpuOperationFamily::GraphTensorOp)) == "graph_tensor_op");
}

TEST_CASE("Declared execution modes record the audited truth",
          "[gpu_execution][taxonomy]") {
    using namespace cyxwiz;

    // Changing any of these is an execution-strategy change and requires the
    // ticket's parity + benchmark evidence, not a drive-by edit.
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent) ==
          GpuExecutionMode::StagedArrayFire);

    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Evaluation) ==
          GpuExecutionMode::Cpu);

    // Families served by the engine's ArrayFire-tensor and graph-runtime
    // placement builders must all declare direct ArrayFire — those builders
    // stamp direct_arrayfire on their entries, and this is the cross-check
    // that keeps the stamp consistent with the family table.
    for (const auto family : {GpuOperationFamily::DenseMatmul,
                              GpuOperationFamily::EmbeddingIndexing,
                              GpuOperationFamily::AttentionNormalization,
                              GpuOperationFamily::ConvolutionPooling,
                              GpuOperationFamily::Activation,
                              GpuOperationFamily::Loss,
                              GpuOperationFamily::Optimizer,
                              GpuOperationFamily::Reduction,
                              GpuOperationFamily::Transform,
                              GpuOperationFamily::GraphTensorOp}) {
        INFO("family: " << GpuOperationFamilyName(family));
        CHECK(DeclaredGpuExecutionMode(family) ==
              GpuExecutionMode::DirectArrayFire);
    }

    // The one-argument overload is a family's ArrayFire mode, the same on
    // every device: it never names a provider. Which families run on a
    // provider, and on which device family, is the two-argument overload and
    // the table behind it (the cases below).
    for (const auto family : {GpuOperationFamily::Recurrent,
                              GpuOperationFamily::DenseMatmul,
                              GpuOperationFamily::EmbeddingIndexing,
                              GpuOperationFamily::AttentionNormalization,
                              GpuOperationFamily::ConvolutionPooling,
                              GpuOperationFamily::Activation,
                              GpuOperationFamily::Loss,
                              GpuOperationFamily::Optimizer,
                              GpuOperationFamily::Reduction,
                              GpuOperationFamily::Transform,
                              GpuOperationFamily::Evaluation,
                              GpuOperationFamily::GraphTensorOp}) {
        INFO("family: " << GpuOperationFamilyName(family));
        CHECK(DeclaredGpuExecutionMode(family) !=
              GpuExecutionMode::NativeProvider);
    }
}

// ---- The registry of record: family x device family ------------------------

namespace {

using cyxwiz::ComputePathStatus;
using cyxwiz::DeclaredComputePath;
using cyxwiz::DeviceType;
using cyxwiz::GpuExecutionMode;
using cyxwiz::GpuOperationFamily;

const DeviceType kDeviceFamilies[] = {DeviceType::CPU, DeviceType::CUDA, DeviceType::OPENCL, DeviceType::ONEAPI};

const GpuOperationFamily kEveryFamily[] = {
    GpuOperationFamily::Recurrent,          GpuOperationFamily::DenseMatmul,
    GpuOperationFamily::EmbeddingIndexing,  GpuOperationFamily::AttentionNormalization,
    GpuOperationFamily::ConvolutionPooling, GpuOperationFamily::Activation,
    GpuOperationFamily::Loss,               GpuOperationFamily::Optimizer,
    GpuOperationFamily::Reduction,          GpuOperationFamily::Transform,
    GpuOperationFamily::Evaluation,         GpuOperationFamily::GraphTensorOp,
    GpuOperationFamily::FusedAttention,     GpuOperationFamily::Convolution2d,
    GpuOperationFamily::FusedMlp,           GpuOperationFamily::JointAdam,
    GpuOperationFamily::PpoSample,          GpuOperationFamily::PpoLoss,
    GpuOperationFamily::PpoGae,             GpuOperationFamily::DeviceProbe,
};

// Every provider op, in the enum's order (kNeuralOpCount of them)
std::vector<cyxwiz::NeuralOp> EveryNeuralOp() {
    std::vector<cyxwiz::NeuralOp> ops;
    for (int i = 0; i < cyxwiz::kNeuralOpCount; ++i) ops.push_back(static_cast<cyxwiz::NeuralOp>(i));
    return ops;
}

std::string EntryName(const DeclaredComputePath& entry) {
    return std::string(cyxwiz::GpuOperationFamilyName(entry.family)) + " on " +
           cyxwiz::NeuralDevicePlatformName(entry.device);
}

// Whether ArrayFire has a backend for the device family on this machine: its
// library loads (nothing is activated)
bool DeviceFamilyPresent(DeviceType device) {
    int available = 0;
    try {
        available = af::getAvailableBackends();
    } catch (...) {
        return false;
    }
    switch (device) {
        case DeviceType::CPU: return (available & AF_BACKEND_CPU) != 0;
        case DeviceType::CUDA: return (available & AF_BACKEND_CUDA) != 0;
        case DeviceType::OPENCL: return (available & AF_BACKEND_OPENCL) != 0;
        case DeviceType::ONEAPI: return (available & AF_BACKEND_ONEAPI) != 0;
        default: return false;
    }
}

// CYXWIZ_EXPECT_PATH=registry: a shipped entry whose provider is absent on a
// device family this machine has is a failure, not a skip
bool RegistryPathRequired() {
    const char* value = std::getenv("CYXWIZ_EXPECT_PATH");
    return value != nullptr && std::string(value) == "registry";
}

// The registered provider `id` that serves `device`, or null
std::shared_ptr<cyxwiz::INeuralNetworkProvider> RegisteredProvider(const std::string& id, DeviceType device) {
    for (const auto& provider : cyxwiz::NeuralProviderRegistry::Instance().ListServing({device, 0}))
        if (id == provider->ProviderId()) return provider;
    return nullptr;
}

// Whether the provider takes the request on one of the family's first devices.
// The OpenCL provider answers its recurrent ops per device (its own GPU list),
// so the reference request is asked for each of them.
bool SupportedOnSomeDevice(const cyxwiz::INeuralNetworkProvider& provider, cyxwiz::NeuralOpRequest request,
                           std::string& last_detail, bool* contract = nullptr) {
    using R = cyxwiz::BackendFallbackReason;
    if (contract) *contract = false;
    for (int device_id = 0; device_id < 4; ++device_id) {
        request.target.device_id = device_id;
        const cyxwiz::NeuralCapability capability = provider.QueryCapability(request);
        if (capability.supported) return true;
        last_detail = std::string(cyxwiz::BackendFallbackReasonName(capability.reason)) + ": " + capability.detail;
        // Declined for what the request is, not for what this machine lacks
        // (no such device, a kernel library that did not load)
        if (contract && (capability.reason == R::NvidiaProviderUnsupportedContract ||
                         capability.reason == R::OpenclProviderUnsupportedContract ||
                         capability.reason == R::OneapiProviderUnsupportedContract ||
                         capability.reason == R::OpenclProviderBelowRetentionFloor ||
                         capability.reason == R::OneapiProviderBelowRetentionFloor ||
                         capability.reason == R::OpenclProviderAboveRetentionCeiling))
            *contract = true;
    }
    return false;
}

}  // namespace

TEST_CASE("The registry of record has one entry per family and device family", "[gpu_execution][taxonomy]") {
    using namespace cyxwiz;

    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::FusedAttention)) == "fused_attention");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::Convolution2d)) == "convolution_2d");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::FusedMlp)) == "fused_mlp");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::JointAdam)) == "joint_adam");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::PpoSample)) == "ppo_sample");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::PpoLoss)) == "ppo_loss");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::PpoGae)) == "ppo_gae");
    CHECK(std::string(GpuOperationFamilyName(GpuOperationFamily::DeviceProbe)) == "device_probe");
    CHECK(std::string(ComputePathStatusName(ComputePathStatus::Shipped)) == "shipped");
    CHECK(std::string(ComputePathStatusName(ComputePathStatus::Experimental)) == "experimental");
    CHECK(std::string(ComputePathStatusName(ComputePathStatus::Planned)) == "planned");
    // Appended, never renumbered: plugins compiled against the earlier header keep their values
    CHECK(static_cast<int>(GpuOperationFamily::GraphTensorOp) == 11);
    CHECK(static_cast<int>(GpuOperationFamily::FusedAttention) == 12);

    for (const auto family : kEveryFamily) {
        for (const auto device : kDeviceFamilies) {
            INFO(GpuOperationFamilyName(family) << " on " << NeuralDevicePlatformName(device));
            size_t rows = 0;
            for (size_t i = 0; i < kDeclaredComputePathCount; ++i)
                rows += kDeclaredComputePaths[i].family == family && kDeclaredComputePaths[i].device == device;
            CHECK(rows == 1);
            const DeclaredComputePath* entry = FindDeclaredComputePath(family, device);
            REQUIRE(entry != nullptr);
            const bool provider = entry->mode == GpuExecutionMode::NativeProvider;
            // A provider entry names its provider and the request it is promised for
            CHECK(provider == (std::string(entry->provider_id) != ""));
            if (!provider) {
                // ArrayFire (or the host) by decision: the family's own mode, no reference request
                CHECK(entry->mode == DeclaredGpuExecutionMode(family));
                CHECK(ReferenceProviderRequests(*entry, {device, 0}).empty());
                CHECK(entry->status == ComputePathStatus::Shipped);
            }
            CHECK(std::string(entry->note) != "");
        }
    }
    CHECK(kDeclaredComputePathCount == std::size(kEveryFamily) * std::size(kDeviceFamilies));
    // No ArrayFire route exists for these device families, so the table has no row for them
    CHECK(FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::METAL) == nullptr);
    CHECK(FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::VULKAN) == nullptr);
}

TEST_CASE("The registry of record says which path each family takes per device", "[gpu_execution][taxonomy]") {
    using namespace cyxwiz;

    // The table returns a native provider where the code runs one
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent, DeviceType::CUDA) == GpuExecutionMode::NativeProvider);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent, DeviceType::OPENCL) == GpuExecutionMode::NativeProvider);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent, DeviceType::CPU) == GpuExecutionMode::StagedArrayFire);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent, DeviceType::ONEAPI) == GpuExecutionMode::StagedArrayFire);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::FusedAttention, DeviceType::ONEAPI) ==
          GpuExecutionMode::NativeProvider);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Convolution2d, DeviceType::CUDA) == GpuExecutionMode::NativeProvider);
    for (const auto family : {GpuOperationFamily::FusedMlp, GpuOperationFamily::JointAdam, GpuOperationFamily::PpoSample,
                              GpuOperationFamily::PpoLoss, GpuOperationFamily::PpoGae}) {
        INFO(GpuOperationFamilyName(family));
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::CUDA) == GpuExecutionMode::NativeProvider);
        // Not offered on oneAPI or the CPU: ArrayFire runs it there
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::ONEAPI) == GpuExecutionMode::DirectArrayFire);
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::CPU) == GpuExecutionMode::DirectArrayFire);
    }
    // The joint Adam step is plain Adam's in every kind of run (a model
    // graph's training too, not the learners' alone): its promise goes up to
    // the request's own tensor limit, above which a step is the optimizer
    // family's, per tensor on ArrayFire
    CHECK(NeuralOpRequest::kMaxAdamTensors == 32);
    for (const auto device : {DeviceType::CUDA, DeviceType::OPENCL}) {
        INFO(static_cast<int>(device));
        const DeclaredComputePath* joint = FindDeclaredComputePath(GpuOperationFamily::JointAdam, device);
        REQUIRE(joint != nullptr);
        CHECK(std::string(joint->note).find("Plain Adam") != std::string::npos);
        CHECK(std::string(joint->note).find("up to 32 tensors") != std::string::npos);
        CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Optimizer, device) == GpuExecutionMode::DirectArrayFire);
    }
    // The networks, the joint Adam step and PPO's sampling, loss and
    // advantages on OpenCL: the OpenCL provider, experimental
    for (const auto family : {GpuOperationFamily::FusedMlp, GpuOperationFamily::JointAdam, GpuOperationFamily::PpoSample,
                              GpuOperationFamily::PpoLoss, GpuOperationFamily::PpoGae}) {
        INFO(GpuOperationFamilyName(family));
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::OPENCL) == GpuExecutionMode::NativeProvider);
        CHECK(FindDeclaredComputePath(family, DeviceType::OPENCL)->status == ComputePathStatus::Experimental);
        CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(family, DeviceType::OPENCL))) ==
              "cyxwiz.opencl-cell");
    }
    // A model's Dense layers on CUDA: the NVIDIA provider's fused chains, experimental;
    // ArrayFire on the other device families
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::DenseMatmul, DeviceType::CUDA) == GpuExecutionMode::NativeProvider);
    CHECK(FindDeclaredComputePath(GpuOperationFamily::DenseMatmul, DeviceType::CUDA)->status ==
          ComputePathStatus::Experimental);
    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::DenseMatmul, DeviceType::CUDA))) ==
          "cyxwiz.nvidia-cublas-cell");
    for (const auto device : {DeviceType::CPU, DeviceType::OPENCL, DeviceType::ONEAPI})
        CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::DenseMatmul, device) == GpuExecutionMode::DirectArrayFire);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Evaluation, DeviceType::CUDA) == GpuExecutionMode::Cpu);
    // A device family without rows: the family's ArrayFire mode
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent, DeviceType::METAL) == GpuExecutionMode::StagedArrayFire);

    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::CUDA))) ==
          "cyxwiz.nvidia-cublas-cell");
    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::CPU))) ==
          "arrayfire");
    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::Convolution2d, DeviceType::OPENCL))) ==
          "cyxwiz.opencl-cell");
    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::Evaluation, DeviceType::CUDA))) ==
          "host");

    // What ships today: the NVIDIA provider's families on CUDA. The OpenCL and
    // oneAPI providers are in developer builds only.
    for (size_t i = 0; i < kDeclaredComputePathCount; ++i) {
        const DeclaredComputePath& entry = kDeclaredComputePaths[i];
        if (entry.mode != GpuExecutionMode::NativeProvider) continue;
        INFO(EntryName(entry));
        if (entry.status == ComputePathStatus::Shipped) {
            CHECK(entry.device == DeviceType::CUDA);
            CHECK(std::string(entry.provider_id) == "cyxwiz.nvidia-cublas-cell");
        }
        if (entry.status != ComputePathStatus::Planned) {
            // No provider op without a parity test and a benchmark record
            CHECK(std::string(entry.parity_test) != "");
            if (entry.family != GpuOperationFamily::DeviceProbe) CHECK(std::string(entry.benchmark) != "");
        }
    }
}

TEST_CASE("Every provider op belongs to a family of the registry of record", "[gpu_execution][neural_provider]") {
    using namespace cyxwiz;

    // The count covers the enum: every op in it has a name, and the value one
    // past it has none (an op appended without raising kNeuralOpCount has one)
    const std::string no_name = NeuralOpName(static_cast<NeuralOp>(kNeuralOpCount + 1000));
    for (const NeuralOp op : EveryNeuralOp()) CHECK(std::string(NeuralOpName(op)) != no_name);
    CHECK(std::string(NeuralOpName(static_cast<NeuralOp>(kNeuralOpCount))) == no_name);
    // and an op the build does not know has no family: it is never classed as another's
    CHECK(!NeuralOpFamily(static_cast<NeuralOp>(kNeuralOpCount)).has_value());

    for (const NeuralOp op : EveryNeuralOp()) {
        INFO(NeuralOpName(op));
        REQUIRE(NeuralOpFamily(op).has_value());
        const GpuOperationFamily family = *NeuralOpFamily(op);
        const std::vector<NeuralOp> ops = NeuralOpsOfFamily(family);
        CHECK(std::find(ops.begin(), ops.end(), op) != ops.end());
        for (const auto device : kDeviceFamilies) CHECK(FindDeclaredComputePath(family, device) != nullptr);
        // "Offered" is read from the table
        for (const auto device : kDeviceFamilies) {
            const DeclaredComputePath* entry = FindDeclaredComputePath(family, device);
            REQUIRE(entry != nullptr);
            CHECK(NeuralProviderOfferedFor(device, op) == ComputePathRunsOnProvider(*entry));
        }
        CHECK(!NeuralProviderOfferedFor(DeviceType::METAL, op));
    }
    // Every family with provider ops is one of the provider-served groups
    for (const auto family : kEveryFamily) {
        for (const NeuralOp op : NeuralOpsOfFamily(family)) CHECK(NeuralOpFamily(op) == family);
    }
}

// Every NeuralOp a registered provider accepts has a provider entry naming
// that provider, and an op the table calls planned or ArrayFire is one no
// provider accepts. Asked with each family's reference request.
TEST_CASE("Every op a registered provider accepts has an entry naming it", "[gpu_execution][neural_provider]") {
    using namespace cyxwiz;

    size_t asked = 0;
    for (const auto& provider : NeuralProviderRegistry::Instance().List()) {
        const std::string id = provider->ProviderId();
        if (id.rfind("cyxwiz.", 0) != 0) continue;  // another test's stub
        const DeviceType device = provider->Platform();
        for (const NeuralOp op : EveryNeuralOp()) {
            REQUIRE(NeuralOpFamily(op).has_value());
            const GpuOperationFamily family = *NeuralOpFamily(op);
            const DeclaredComputePath* entry = FindDeclaredComputePath(family, device);
            REQUIRE(entry != nullptr);
            // The family's reference request: the provider's own device family's
            // (a provider with a floor is promised from its own reference up),
            // else whichever device family declares one
            std::vector<NeuralOpRequest> requests = ReferenceProviderRequests(*entry, {device, 0});
            for (const auto other : kDeviceFamilies) {
                if (!requests.empty()) break;
                const DeclaredComputePath* with_reference = FindDeclaredComputePath(family, other);
                if (with_reference) requests = ReferenceProviderRequests(*with_reference, {device, 0});
                if (!requests.empty()) break;
            }
            for (const NeuralOpRequest& request : requests) {
                if (request.op != op) continue;
                ++asked;
                std::string detail;
                bool contract = false;
                const bool accepts = SupportedOnSomeDevice(*provider, request, detail, &contract);
                INFO(id << " " << NeuralOpName(op) << " on " << NeuralDevicePlatformName(device) << ": "
                        << (accepts ? "accepted" : detail));
                if (accepts) {
                    CHECK(ComputePathRunsOnProvider(*entry));
                    CHECK(id == entry->provider_id);
                } else if (contract) {
                    // The provider does not take the reference request: the table must not promise it
                    CHECK(!(ComputePathRunsOnProvider(*entry) && id == entry->provider_id));
                }
            }
        }
    }
    if (asked == 0) WARN("no CyxWiz provider is registered in this process: nothing asked");
}

// For every shipped entry the registered provider answers `supported` to the
// reference request; the same for an experimental entry whose provider is
// registered. A planned entry is one no registered provider accepts.
// An entry is skipped, and said so, when its provider cannot be asked here:
// it is not built into this binary, providers are turned off, or this machine
// has no ArrayFire backend for the device family. CYXWIZ_EXPECT_PATH=registry
// makes "not built" and "turned off" failures for a shipped entry on a device
// family this machine has.
TEST_CASE("Shipped entries of the registry of record are served by their provider",
          "[gpu_execution][neural_provider]") {
    using namespace cyxwiz;

    const bool required = RegistryPathRequired();
    for (size_t i = 0; i < kDeclaredComputePathCount; ++i) {
        const DeclaredComputePath& entry = kDeclaredComputePaths[i];
        if (entry.mode != GpuExecutionMode::NativeProvider) continue;
        const NeuralDeviceTarget target{entry.device, 0};
        const std::vector<NeuralOpRequest> requests = ReferenceProviderRequests(entry, target);
        INFO(EntryName(entry) << " -> " << entry.provider_id << " (" << ComputePathStatusName(entry.status) << ")");

        if (entry.status == ComputePathStatus::Planned) {
            for (const NeuralOpRequest& request : requests) {
                for (const auto& provider : NeuralProviderRegistry::Instance().ListServing(target)) {
                    if (std::string(provider->ProviderId()).rfind("cyxwiz.", 0) != 0) continue;
                    std::string detail;
                    INFO(provider->ProviderId() << " " << NeuralOpName(request.op));
                    // Accepted: the entry is no longer planned; give it a status, a parity test and a benchmark
                    CHECK(!SupportedOnSomeDevice(*provider, request, detail));
                }
            }
            continue;
        }

        REQUIRE(!requests.empty());
        const auto provider = RegisteredProvider(entry.provider_id, entry.device);
        if (!provider) {
            const NeuralProviderAbsence absence = WhyNoNeuralProviderServes(target, requests.front().op);
            const std::string why = std::string(BackendFallbackReasonName(absence.reason)) + ": " + absence.Sentence();
            const bool present = DeviceFamilyPresent(entry.device);
            const bool cannot_ask = absence.reason == BackendFallbackReason::ProviderNotBuilt ||
                                    absence.reason == BackendFallbackReason::ProviderDisabled;
            const bool shipped = entry.status == ComputePathStatus::Shipped;
            if (shipped && present && (!cannot_ask || required)) {
                FAIL_CHECK(EntryName(entry) << ": the shipped provider " << entry.provider_id << " is absent (" << why
                                            << ")" << (required ? " and CYXWIZ_EXPECT_PATH=registry requires it" : ""));
            } else {
                WARN(EntryName(entry) << ": not checked, " << entry.provider_id << " cannot be asked here ("
                                      << (present ? why : std::string("this machine has no ArrayFire backend for it"))
                                      << ")");
            }
            continue;
        }
        for (const NeuralOpRequest& request : requests) {
            std::string detail;
            bool contract = false;
            const bool supported = SupportedOnSomeDevice(*provider, request, detail, &contract);
            INFO(NeuralOpName(request.op) << ": " << detail);
            // An experimental provider that is registered and cannot run here
            // (no device of its own, a kernel library that did not load) is
            // not asked; one that declines the request itself contradicts the entry
            if (!supported && !contract && entry.status == ComputePathStatus::Experimental) {
                WARN(EntryName(entry) << ": not checked, " << entry.provider_id << " cannot run "
                                      << NeuralOpName(request.op) << " here (" << detail << ")");
                continue;
            }
            CHECK(supported);
        }
    }
}

// The dispatch tally keys its entries by op, device family and layer, and
// counts every outcome; the same op of one layer on two device families, and
// of two layers on one, are separate entries.
TEST_CASE("The dispatch tally counts per op, device family and layer", "[gpu_execution][neural_provider]") {
    using namespace cyxwiz;

    const NeuralDispatchTally tally;
    const auto never = [](INeuralNetworkProvider&) { return NeuralOpStatus{}; };
    // No provider serves Metal: each of these is reported once as not served
    NeuralOpRequest lstm = RecurrentProviderRequest(NeuralOp::LstmForward, {DeviceType::METAL, 0}, {2, 4, 3, 5, 1});
    NeuralOpRequest gru = RecurrentProviderRequest(NeuralOp::GruForward, {DeviceType::METAL, 0}, {2, 4, 3, 5, 1});
    for (int call = 0; call < 3; ++call) {
        CHECK(!DispatchNeuralProviderOp(lstm, "LSTM", never));
        CHECK(!DispatchNeuralProviderOp(gru, "GRU", never));
        CHECK(!DispatchNeuralProviderOp(lstm, "Encoder LSTM", never));
    }
    REQUIRE(tally.Entries().size() == 3);
    for (const auto& entry : tally.Entries()) {
        CHECK(entry.not_served == 1);
        CHECK(entry.ran == 0);
        CHECK(entry.platform == DeviceType::METAL);
        CHECK(entry.device == NeuralDevicePlatformName(DeviceType::METAL));
        CHECK(entry.op == NeuralOpName(entry.op_code));
        CHECK(entry.reason == BackendFallbackReasonName(BackendFallbackReason::ProviderNotOffered));
    }
    const NeuralDispatchTally::Entry* found = tally.Find("Encoder LSTM", NeuralOp::LstmForward, DeviceType::METAL);
    REQUIRE(found != nullptr);
    CHECK(found->op_code == NeuralOp::LstmForward);
    CHECK(tally.Find("LSTM", NeuralOp::LstmForward, DeviceType::CUDA) == nullptr);
}

// ---- Verify's provider check (QualifyDeclaredComputePath) -------------------

namespace {

// The thread on ArrayFire's backend `backend`, device 0, for the test; back
// where it was afterwards. False when the backend has no device here.
class ScopedArrayFireDevice {
public:
    explicit ScopedArrayFireDevice(af::Backend backend) : backend_(af::getActiveBackend()), device_(af::getDevice()) {
        try {
            af::setBackend(backend);
            active_ = af::getDeviceCount() > 0;
            if (active_) af::setDevice(0);
        } catch (...) {
            active_ = false;
        }
    }
    ~ScopedArrayFireDevice() {
        try {
            af::setBackend(backend_);
            af::setDevice(device_);
        } catch (...) {
        }
    }
    ScopedArrayFireDevice(const ScopedArrayFireDevice&) = delete;
    ScopedArrayFireDevice& operator=(const ScopedArrayFireDevice&) = delete;
    bool Active() const { return active_; }

private:
    af::Backend backend_;
    int device_;
    bool active_ = false;
};

// A provider on the CPU for the check's own decisions: no GPU is used. It
// takes every request, declines every one, or has no use of the device.
class QualifyStubProvider final : public cyxwiz::INeuralNetworkProvider {
public:
    enum class Answer { Takes, Declines, Unavailable };
    QualifyStubProvider(const char* id, Answer answer) : id_(id), answer_(answer) {}
    const char* ProviderId() const override { return id_; }
    DeviceType Platform() const override { return DeviceType::CPU; }
    std::string Version() const override { return std::string(id_) + " 0.0.1 / check fixture"; }
    cyxwiz::NeuralCapability QueryCapability(const cyxwiz::NeuralOpRequest&) const override {
        cyxwiz::NeuralCapability capability;
        capability.supported = answer_ == Answer::Takes;
        capability.reason = answer_ == Answer::Unavailable ? cyxwiz::BackendFallbackReason::OpenclProviderUnavailable
                                                           : cyxwiz::BackendFallbackReason::NvidiaProviderUnsupportedContract;
        capability.detail = answer_ == Answer::Unavailable ? "the fixture has no device here" : "the fixture declines";
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(const cyxwiz::NeuralOpRequest&) const override { return {}; }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest&, cyxwiz::NeuralOpBuffers&) override {
        cyxwiz::NeuralOpStatus status;
        status.detail = "the fixture runs nothing";
        return status;
    }

private:
    const char* id_;
    Answer answer_;
};

// The device probe's entry, for a provider on the CPU (no such entry exists)
DeclaredComputePath ProbeEntryOnCpu(const char* provider_id) {
    DeclaredComputePath entry;
    entry.family = GpuOperationFamily::DeviceProbe;
    entry.device = DeviceType::CPU;
    entry.mode = GpuExecutionMode::NativeProvider;
    entry.provider_id = provider_id;
    entry.status = ComputePathStatus::Experimental;
    entry.reference = cyxwiz::compute_path_reference::Probe;
    return entry;
}

}  // namespace

// What the check decides when it cannot pass, each with its step and words.
// Stub providers on the CPU: nothing runs on a GPU.
TEST_CASE("Verify's provider check says why an entry is not verified",
          "[gpu_execution][neural_provider][qualification]") {
    using cyxwiz::ComputePathCheckResult;
    using cyxwiz::QualifyDeclaredComputePath;
    const ScopedArrayFireDevice cpu(AF_BACKEND_CPU);
    REQUIRE(cpu.Active());
    const cyxwiz::NeuralDeviceTarget target{DeviceType::CPU, 0};
    const std::string failed_reason =
        cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderFailedVerification);
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    struct Removed {
        cyxwiz::NeuralProviderRegistry& registry;
        ~Removed() {
            for (const char* id : {"cyxwiz.test-check-takes", "cyxwiz.test-check-second", "cyxwiz.test-check-declines",
                                   "cyxwiz.test-check-unavailable"})
                registry.UnregisterForTesting(id);
        }
    } removed{registry};

    SECTION("an entry that names no provider today is not checked") {
        const DeclaredComputePath* arrayfire = cyxwiz::FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::CPU);
        REQUIRE(arrayfire != nullptr);
        const auto check = QualifyDeclaredComputePath(*arrayfire, target);
        CHECK(check.result == ComputePathCheckResult::NotChecked);
        CHECK(check.stage == "contract");
        CHECK(check.reason.empty());
    }
    SECTION("another device than the entry's, or than the thread's, is not checked") {
        const auto check = QualifyDeclaredComputePath(ProbeEntryOnCpu("cyxwiz.test-check-takes"), {DeviceType::METAL, 0});
        CHECK(check.result == ComputePathCheckResult::NotChecked);
        CHECK(check.stage == "device");
        DeclaredComputePath on_metal = ProbeEntryOnCpu("cyxwiz.test-check-takes");
        on_metal.device = DeviceType::METAL;
        const auto thread = QualifyDeclaredComputePath(on_metal, {DeviceType::METAL, 0});
        CHECK(thread.result == ComputePathCheckResult::NotChecked);
        CHECK(thread.stage == "device");
        INFO(thread.detail);
        CHECK(thread.detail.find(std::string("ArrayFire's active device is ") +
                                 cyxwiz::NeuralDevicePlatformName(DeviceType::CPU) + " device 0") !=
              std::string::npos);
    }
    SECTION("no provider serves the device: absent, with the absence's reason") {
        const auto check = QualifyDeclaredComputePath(ProbeEntryOnCpu("cyxwiz.test-check-takes"), target);
        CHECK(check.result == ComputePathCheckResult::Absent);
        CHECK(check.reason ==
              cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderNotOffered));
        CHECK_FALSE(check.detail.empty());
    }
    SECTION("a provider with no use of the device is absent, with its own reason") {
        registry.Register(std::make_shared<QualifyStubProvider>("cyxwiz.test-check-unavailable",
                                                                QualifyStubProvider::Answer::Unavailable));
        const auto check = QualifyDeclaredComputePath(ProbeEntryOnCpu("cyxwiz.test-check-unavailable"), target);
        CHECK(check.result == ComputePathCheckResult::Absent);
        CHECK(check.reason ==
              cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::OpenclProviderUnavailable));
        CHECK(check.detail == "the fixture has no device here");
    }
    SECTION("a provider that declines its reference request failed, at the contract") {
        registry.Register(std::make_shared<QualifyStubProvider>("cyxwiz.test-check-declines",
                                                                QualifyStubProvider::Answer::Declines));
        const auto check = QualifyDeclaredComputePath(ProbeEntryOnCpu("cyxwiz.test-check-declines"), target);
        CHECK(check.result == ComputePathCheckResult::Failed);
        CHECK(check.reason == failed_reason);
        CHECK(check.stage == "contract");
        CHECK(check.detail.find("declines device_probe at the reference size") != std::string::npos);
        CHECK(check.detail.find("the fixture declines") != std::string::npos);
    }
    SECTION("a provider whose run fails failed, at the sample, under the Fail policy") {
        registry.Register(
            std::make_shared<QualifyStubProvider>("cyxwiz.test-check-takes", QualifyStubProvider::Answer::Takes));
        const auto check = QualifyDeclaredComputePath(ProbeEntryOnCpu("cyxwiz.test-check-takes"), target);
        CHECK(check.result == ComputePathCheckResult::Failed);
        CHECK(check.reason == failed_reason);
        CHECK(check.stage == "sample");
        CHECK(check.detail.find("cyxwiz.test-check-takes") != std::string::npos);
        // The check leaves the registry alone: applying a failure is the caller's
        CHECK_FALSE(registry.FailedVerification("cyxwiz.test-check-takes", target));
        // ... and the thread where it was
        CHECK(af::getActiveBackend() == AF_BACKEND_CPU);
    }
    SECTION("another provider that takes the request first: the entry's is not what runs") {
        registry.Register(
            std::make_shared<QualifyStubProvider>("cyxwiz.test-check-takes", QualifyStubProvider::Answer::Takes));
        registry.Register(
            std::make_shared<QualifyStubProvider>("cyxwiz.test-check-second", QualifyStubProvider::Answer::Takes));
        const auto check = QualifyDeclaredComputePath(ProbeEntryOnCpu("cyxwiz.test-check-second"), target);
        CHECK(check.result == ComputePathCheckResult::NotChecked);
        CHECK(check.stage == "path");
        CHECK(check.detail.find("cyxwiz.test-check-takes takes device_probe first") != std::string::npos);
    }
}

namespace {

// Every Shipped and Experimental provider entry of `device` on its device 0,
// as Verify's probe checks them. A Shipped entry must be verified; with
// CYXWIZ_EXPECT_PATH=registry an absent shipped provider fails too. An
// Experimental entry must not fail. Prints each check's time (the Verify
// budget is a few seconds per route).
void QualifyEveryEntryOn(DeviceType device, af::Backend backend) {
    if (!cyxwiz::test::TestDeviceAllows(device)) {
        SKIP("the test device switch hides " << cyxwiz::NeuralDevicePlatformName(device)
                                             << " (CYXWIZ_TEST_ARRAYFIRE_BACKEND="
                                             << cyxwiz::test::ProcessTestDevice().name << ")");
    }
    if (!DeviceFamilyPresent(device)) {
        WARN(cyxwiz::NeuralDevicePlatformName(device) << ": this machine has no ArrayFire backend for it; not checked");
        return;
    }
    const ScopedArrayFireDevice active(backend);
    if (!active.Active()) {
        WARN(cyxwiz::NeuralDevicePlatformName(device) << ": no device; not checked");
        return;
    }
    const bool required = RegistryPathRequired();
    double total_ms = 0.0;
    for (size_t i = 0; i < cyxwiz::kDeclaredComputePathCount; ++i) {
        const DeclaredComputePath& entry = cyxwiz::kDeclaredComputePaths[i];
        if (entry.device != device || !cyxwiz::ComputePathRunsOnProvider(entry)) continue;
        const cyxwiz::ComputePathCheck check = cyxwiz::QualifyDeclaredComputePath(entry, {device, 0});
        total_ms += check.milliseconds;
        const std::string said = EntryName(entry) + " (" + cyxwiz::ComputePathStatusName(entry.status) + "): " +
                                 cyxwiz::ComputePathCheckResultName(check.result) + " " + check.stage + " " +
                                 check.reason + " " + check.detail + ", largest difference " +
                                 std::to_string(check.largest_difference) + ", " +
                                 std::to_string(check.milliseconds) + " ms, module " + check.module_file + " " +
                                 check.module_version;
        INFO(said);
        WARN(said);
        CHECK(check.result != cyxwiz::ComputePathCheckResult::Failed);
        // The fused MLP entry, Verified: its kernels' speed beside ArrayFire
        // (on OpenCL only up to the provider's own ceiling)
        const cyxwiz::FusedSpeedMeasure& speed = check.fused_speed;
        if (entry.family == GpuOperationFamily::FusedMlp && check.result == cyxwiz::ComputePathCheckResult::Verified) {
            std::string points;
            for (const auto& point : speed.points)
                points += " [" + std::to_string(point.work) + ": fused " + std::to_string(point.fused_ms) +
                          " ms, ArrayFire " + std::to_string(point.arrayfire_ms) + " ms]";
            WARN(EntryName(entry) << " speed: " << cyxwiz::FusedSpeedBoundName(speed.bound) << ", faster up to "
                                  << speed.faster_up_to << " rows x weights, " << speed.milliseconds << " ms;"
                                  << points << (speed.note.empty() ? "" : "; " + speed.note));
            CHECK(!speed.points.empty());
            CHECK(speed.faster_up_to > 0);
            CHECK(speed.bound != cyxwiz::FusedSpeedMeasure::Bound::None);
            CHECK(speed.milliseconds < 3000.0);
        } else {
            CHECK(speed.bound == cyxwiz::FusedSpeedMeasure::Bound::None);
            CHECK(speed.points.empty());
        }
        if (entry.status != ComputePathStatus::Shipped) continue;
        if (check.result == cyxwiz::ComputePathCheckResult::Absent && !required) continue;
        CHECK(check.result == cyxwiz::ComputePathCheckResult::Verified);
    }
    WARN(cyxwiz::NeuralDevicePlatformName(device) << " device 0: every provider check took " << total_ms
                                                   << " ms together");
}

}  // namespace

TEST_CASE("Every shipped CUDA entry is verified on this machine's first CUDA device",
          "[gpu_execution][neural_provider][qualification][cuda]") {
    QualifyEveryEntryOn(DeviceType::CUDA, AF_BACKEND_CUDA);
}

TEST_CASE("Every shipped OpenCL entry is verified on this machine's first OpenCL device",
          "[gpu_execution][neural_provider][qualification][opencl]") {
    QualifyEveryEntryOn(DeviceType::OPENCL, AF_BACKEND_OPENCL);
}

TEST_CASE("Verify's speed measure finds where the fused kernels stop being faster",
          "[gpu_execution][neural_provider][qualification]") {
    using cyxwiz::DecideFusedSpeed;
    using cyxwiz::FusedSpeedMeasure;
    FusedSpeedMeasure measure;
    // Faster, then slower: interpolated linearly in work between the two
    measure.points = {{2'000'000, 0.5, 1.0}, {8'000'000, 0.8, 1.0}, {16'000'000, 1.4, 1.0}, {32'000'000, 2.6, 1.0}};
    DecideFusedSpeed(measure);
    CHECK(measure.bound == FusedSpeedMeasure::Bound::Crossed);
    // 0.2 ms ahead at 8M, 0.4 ms behind at 16M: a third of the way
    CHECK(measure.faster_up_to == 8'000'000 + 8'000'000 / 3);
    CHECK(std::string(cyxwiz::FusedSpeedBoundName(measure.bound)) == "crossed");
    // Even at a size: crossed there
    measure.points = {{2'000'000, 0.5, 1.0}, {8'000'000, 1.0, 1.0}};
    DecideFusedSpeed(measure);
    CHECK(measure.bound == FusedSpeedMeasure::Bound::Crossed);
    CHECK(measure.faster_up_to == 8'000'000);
    // Faster at every size: the largest, a lower bound
    measure.points = {{2'000'000, 0.5, 1.0}, {8'000'000, 0.6, 1.0}};
    DecideFusedSpeed(measure);
    CHECK(measure.bound == FusedSpeedMeasure::Bound::FasterAtEverySize);
    CHECK(measure.faster_up_to == 8'000'000);
    // Slower already at the smallest: the smallest, an upper bound
    measure.points = {{2'000'000, 1.5, 1.0}, {8'000'000, 2.0, 1.0}};
    DecideFusedSpeed(measure);
    CHECK(measure.bound == FusedSpeedMeasure::Bound::SlowerAtEverySize);
    CHECK(measure.faster_up_to == 2'000'000);
    // A size the provider did not take is skipped (the OpenCL ceiling)
    measure.points = {{2'000'000, 0.5, 1.0}, {8'000'000, 0.0, 0.0}};
    DecideFusedSpeed(measure);
    CHECK(measure.bound == FusedSpeedMeasure::Bound::FasterAtEverySize);
    CHECK(measure.faster_up_to == 2'000'000);
    // Nothing timed on both paths: not measured
    measure.points = {{2'000'000, 0.0, 0.0}};
    DecideFusedSpeed(measure);
    CHECK(measure.bound == FusedSpeedMeasure::Bound::None);
    CHECK(measure.faster_up_to == 0);
}
