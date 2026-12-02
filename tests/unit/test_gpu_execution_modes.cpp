#include <catch2/catch_test_macros.hpp>

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>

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
                         capability.reason == R::OpenclProviderBelowRetentionFloor))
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
        // Planned on OpenCL, not offered on oneAPI or the CPU: ArrayFire runs it there today
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::OPENCL) == GpuExecutionMode::DirectArrayFire);
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::ONEAPI) == GpuExecutionMode::DirectArrayFire);
        CHECK(DeclaredGpuExecutionMode(family, DeviceType::CPU) == GpuExecutionMode::DirectArrayFire);
    }
    // A graph's Dense layers on CUDA: a provider is planned, ArrayFire runs them
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::DenseMatmul, DeviceType::CUDA) == GpuExecutionMode::DirectArrayFire);
    CHECK(FindDeclaredComputePath(GpuOperationFamily::DenseMatmul, DeviceType::CUDA)->status == ComputePathStatus::Planned);
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Evaluation, DeviceType::CUDA) == GpuExecutionMode::Cpu);
    // A device family without rows: the family's ArrayFire mode
    CHECK(DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent, DeviceType::METAL) == GpuExecutionMode::StagedArrayFire);

    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::CUDA))) ==
          "cyxwiz.nvidia-cublas-cell");
    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::Recurrent, DeviceType::CPU))) ==
          "arrayfire");
    CHECK(std::string(DeclaredComputePathName(*FindDeclaredComputePath(GpuOperationFamily::FusedMlp, DeviceType::OPENCL))) ==
          "arrayfire");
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
            // The family's reference request, from whichever device family declares one
            std::vector<NeuralOpRequest> requests;
            for (const auto other : kDeviceFamilies) {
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
            const NeuralProviderAbsence absence = WhyNoNeuralProviderServes(entry.device, requests.front().op);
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
