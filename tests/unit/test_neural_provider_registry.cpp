// tofix68 phase 2: the provider registry and the capability-reporting-only
// NVIDIA skeleton. Valid in both build configurations — a portable build
// has an empty registry (the normal state); a provider-enabled build with
// a CUDA device registers the skeleton, which truthfully supports nothing.

#include <catch2/catch_test_macros.hpp>

#include "algorithms/providers/neural_provider_absence.h"
#include "core/compute_path_evidence.h"
#include "algorithms/providers/neural_provider_modules.h"
#include "core/sha256_digest.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/utilities.h>

#include <arrayfire.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

// Whether a provider module is in this test program's folder, where a build
// puts it beside the backend (`stem`: "cyxwiz-opencl-provider").
[[maybe_unused]] bool ProviderModuleBesideTests(const std::string& stem) {
#ifdef _WIN32
    wchar_t path[MAX_PATH];
    const DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) return true;  // unknown: assume it is there
    return std::filesystem::exists(std::filesystem::path(path).parent_path() / (stem + ".dll"));
#else
    (void)stem;
    return true;
#endif
}

// Canonical unsupported probe: attention is the next op family on the
// track68 roadmap and no provider claims it yet (RNN, LSTM and GRU are the
// executed recurrent ops as of P3).
cyxwiz::NeuralOpRequest MakeUnsupportedProbe() {
    cyxwiz::NeuralOpRequest request;
    request.target = {cyxwiz::DeviceType::CUDA, 0};
    request.op = cyxwiz::NeuralOp::AttentionForward;
    request.dtype = cyxwiz::DataType::Float32;
    request.batch = 8;
    request.seq = 16;
    request.input = 32;
    request.hidden = 64;
    request.heads = 4;
    return request;
}

// Device-keyed dispatch fixtures: one stub per device family, both
// claiming the SAME deliberately absurd tuple (Float64 keeps it outside
// the real provider's Float32 contract; the stubs ignore dtype). They obey
// the registry-wide truths the first test asserts for every provider.
class PlatformStubProvider final : public cyxwiz::INeuralNetworkProvider {
public:
    PlatformStubProvider(const char* id, cyxwiz::DeviceType platform)
        : id_(id), platform_(platform) {}
    const char* ProviderId() const override { return id_; }
    cyxwiz::DeviceType Platform() const override { return platform_; }
    std::string Version() const override {
        return std::string(id_) + " 9.9.9 / dispatch fixture";
    }
    cyxwiz::NeuralCapability QueryCapability(
        const cyxwiz::NeuralOpRequest& request) const override {
        cyxwiz::NeuralCapability capability;
        capability.supported =
            request.target.platform == platform_ &&
            request.op == cyxwiz::NeuralOp::LstmForward &&
            request.batch == 7777 && request.hidden == 7777 &&
            request.layers == 3;
        if (!capability.supported) {
            capability.detail = "stub supports only the fixture tuple";
        }
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(
        const cyxwiz::NeuralOpRequest&) const override {
        return {};
    }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest& request,
                                   cyxwiz::NeuralOpBuffers&) override {
        // Contract-shaped like the real provider: an unsupported tuple
        // fails typed as unsupported_contract, never as execution failure.
        cyxwiz::NeuralOpStatus status;
        status.ok = false;
        status.reason = cyxwiz::BackendFallbackReason::
            NvidiaProviderUnsupportedContract;
        status.detail = QueryCapability(request).detail;
        return status;
    }

private:
    const char* id_;
    cyxwiz::DeviceType platform_;
};

cyxwiz::NeuralOpRequest MakeFixtureRequest(cyxwiz::DeviceType platform) {
    cyxwiz::NeuralOpRequest request;
    request.target = {platform, 0};
    request.dtype = cyxwiz::DataType::Float64;  // real provider refuses
    request.op = cyxwiz::NeuralOp::LstmForward;
    request.batch = 7777;
    request.seq = 4;
    request.input = 8;
    request.hidden = 7777;
    request.layers = 3;
    return request;
}

} // namespace

TEST_CASE("Neural provider registry answers truthfully",
          "[gpu_execution][neural_provider]") {
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    const auto providers = registry.List();

    // Attention is not implemented yet, so no provider may claim it in
    // ANY build configuration.
    CHECK(registry.FindSupporting(MakeUnsupportedProbe()) == nullptr);

    for (const auto& provider : providers) {
        const auto capability =
            provider->QueryCapability(MakeUnsupportedProbe());
        CHECK_FALSE(capability.supported);
        // Each tenant answers with ITS OWN unsupported-contract code.
        CHECK(std::string(cyxwiz::BackendFallbackReasonName(capability.reason))
                  .find("_provider_unsupported_contract") != std::string::npos);
        CHECK_FALSE(capability.detail.empty());

        auto request = MakeUnsupportedProbe();
        cyxwiz::NeuralOpBuffers buffers;
        const auto status = provider->Execute(request, buffers);
        CHECK_FALSE(status.ok);
        CHECK(std::string(cyxwiz::BackendFallbackReasonName(status.reason))
                  .find("_provider_unsupported_contract") != std::string::npos);

        CHECK_FALSE(provider->Version().empty());
        CHECK(std::string(provider->ProviderId()).find("cyxwiz.") == 0);
    }

#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
    // Provider-enabled build on a machine with a CUDA device: the
    // skeleton must be registered and identify itself. (On a
    // provider-enabled build WITHOUT a device the probe declines and the
    // registry stays empty, which the loop above already tolerates.)
    bool found_nvidia = false;
    for (const auto& provider : providers) {
        if (std::string(provider->ProviderId()) ==
            "cyxwiz.nvidia-cublas-cell") {
            found_nvidia = true;
            CHECK(provider->Version().find("CUDA runtime") !=
                  std::string::npos);
        }
    }
    // Without a CUDA device (an Intel-only machine running this build) the
    // module is not there to find
    bool cuda_device = false;
    try {
        cuda_device = (af::getAvailableBackends() & AF_BACKEND_CUDA) != 0;
    } catch (...) {
    }
    if (cuda_device) {
        INFO("provider-enabled build: nvidia skeleton expected when a CUDA "
             "device is present");
        CHECK(found_nvidia);
    } else {
        WARN("no CUDA device on this machine; the NVIDIA provider is not expected");
    }
#else
    // No NVIDIA provider in this build. Other built-in tenants (OpenCL,
    // oneAPI) register themselves when their probe succeeds, which
    // depends on the device active when the registry is first used: after
    // earlier tests switched ArrayFire to OpenCL, the OpenCL tenant is
    // there. So only a CUDA provider must be absent.
    for (const auto& provider : providers) {
        CHECK(provider->Platform() != cyxwiz::DeviceType::CUDA);
    }
#endif
}

TEST_CASE("Neural provider registry dispatches on the selected device",
          "[gpu_execution][neural_provider]") {
    using cyxwiz::DeviceType;
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    // The stubs leave the process-wide registry when this test ends, pass or
    // fail: tests run in random order, and a CUDA stub left behind made later
    // tests see a CUDA provider that serves nothing.
    struct StubsRemoved {
        cyxwiz::NeuralProviderRegistry& registry;
        ~StubsRemoved() {
            registry.UnregisterForTesting("cyxwiz.test-stub-cuda");
            registry.UnregisterForTesting("cyxwiz.test-stub-opencl");
        }
    } stubs_removed{registry};
    registry.Register(std::make_shared<PlatformStubProvider>(
        "cyxwiz.test-stub-cuda", DeviceType::CUDA));
    registry.Register(std::make_shared<PlatformStubProvider>(
        "cyxwiz.test-stub-opencl", DeviceType::OPENCL));

    // Same tuple, different selected device -> different provider; the
    // CUDA stub must never answer an OpenCL-targeted run and vice versa.
    const auto cuda_pick = registry.FindSupporting(
        MakeFixtureRequest(DeviceType::CUDA));
    REQUIRE(cuda_pick != nullptr);
    CHECK(std::string(cuda_pick->ProviderId()) == "cyxwiz.test-stub-cuda");
    CHECK(cuda_pick->Platform() == DeviceType::CUDA);

    const auto opencl_pick = registry.FindSupporting(
        MakeFixtureRequest(DeviceType::OPENCL));
    REQUIRE(opencl_pick != nullptr);
    CHECK(std::string(opencl_pick->ProviderId()) ==
          "cyxwiz.test-stub-opencl");
    CHECK(opencl_pick->Platform() == DeviceType::OPENCL);

    // No provider serves the CPU family, and the fixture's cell request is
    // unserved on oneAPI too (the oneAPI tenant, when built and installed,
    // covers device-resident attention only): fail closed, the portable
    // path decides. A default-constructed request (CPU target) therefore
    // never selects a provider.
    CHECK(registry.FindSupporting(MakeFixtureRequest(DeviceType::CPU)) ==
          nullptr);
    CHECK(registry.FindSupporting(MakeFixtureRequest(DeviceType::ONEAPI)) ==
          nullptr);
#ifndef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    CHECK(registry.ListServing({DeviceType::ONEAPI, 0}).empty());
#endif
    cyxwiz::NeuralOpRequest unfilled = MakeFixtureRequest(DeviceType::CUDA);
    unfilled.target = {};
    CHECK(unfilled.target.platform == DeviceType::CPU);
    CHECK(registry.FindSupporting(unfilled) == nullptr);

    // Stage-1 filter lists exactly the providers of that family.
    for (const auto& provider : registry.ListServing({DeviceType::OPENCL, 0})) {
        CHECK(provider->Platform() == DeviceType::OPENCL);
    }
    for (const auto& provider : registry.ListServing({DeviceType::CUDA, 0})) {
        CHECK(provider->Platform() == DeviceType::CUDA);
    }

    // The capture helper reports a stable name for every family.
    CHECK(std::string(cyxwiz::NeuralDevicePlatformName(DeviceType::CUDA)) ==
          "cuda");
    CHECK(std::string(cyxwiz::NeuralDevicePlatformName(DeviceType::OPENCL)) ==
          "opencl");
    CHECK(std::string(cyxwiz::NeuralDevicePlatformName(DeviceType::ONEAPI)) ==
          "oneapi");
    CHECK(std::string(cyxwiz::NeuralDevicePlatformName(DeviceType::CPU)) ==
          "cpu");
    const auto current = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    CHECK(std::string(cyxwiz::NeuralDevicePlatformName(current.platform)) !=
          "unknown");
    CHECK(current.device_id >= 0);
}

TEST_CASE("Neural op names are stable identifiers",
          "[gpu_execution][neural_provider][taxonomy]") {
    using cyxwiz::NeuralOp;
    using cyxwiz::NeuralOpName;
    CHECK(std::string(NeuralOpName(NeuralOp::RnnForward)) == "rnn_forward");
    CHECK(std::string(NeuralOpName(NeuralOp::LstmForward)) ==
          "lstm_forward");
    CHECK(std::string(NeuralOpName(NeuralOp::LstmBackward)) ==
          "lstm_backward");
    CHECK(std::string(NeuralOpName(NeuralOp::GruForward)) == "gru_forward");
    CHECK(std::string(NeuralOpName(NeuralOp::AttentionForward)) ==
          "attention_forward");
}

// Why no provider serves a device family (the compute path standard): every
// reason, decided from the facts of a process. A pure function, so each one
// is checked on any machine and in any build.
TEST_CASE("An absent neural provider has a reason",
          "[gpu_execution][neural_provider][absence]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::DeviceType;
    using cyxwiz::NeuralOp;
    using cyxwiz::provider_absence::Facts;
    using cyxwiz::provider_absence::ModuleState;
    using cyxwiz::provider_absence::Reason;

    SECTION("NVIDIA: built is judged by the define only when no module is found") {
        Facts facts;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderNotBuilt);
        facts.nvidia_built = true;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderNotInstalled);
        // A module of another version is found: that is the reason, whatever was built
        facts.nvidia_module = ModuleState::WrongAbi;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderAbiMismatch);
        facts.nvidia_built = false;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderAbiMismatch);
        // The module loaded and registered nothing: it found no CUDA device
        facts.nvidia_module = ModuleState::Present;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::NvidiaProviderUnavailable);
    }
    SECTION("OpenCL is a module too: built is judged by the define only when no module is found") {
        Facts facts;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::LstmForward, facts) == BackendFallbackReason::ProviderNotBuilt);
        // The build made the module and it is not there (moved away, or the
        // OpenCL GPU pack is not installed)
        facts.opencl_built = true;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::LstmForward, facts) == BackendFallbackReason::ProviderNotInstalled);
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::AttentionForward, facts) ==
              BackendFallbackReason::ProviderNotInstalled);
        facts.opencl_module = ModuleState::WrongAbi;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::GruBackward, facts) == BackendFallbackReason::ProviderAbiMismatch);
        facts.opencl_built = false;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::GruBackward, facts) == BackendFallbackReason::ProviderAbiMismatch);
        // The module loaded and registered nothing: it found no OpenCL GPU
        facts.opencl_module = ModuleState::Present;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::LstmForward, facts) ==
              BackendFallbackReason::OpenclProviderUnavailable);
        // The NVIDIA module's state says nothing about OpenCL, and the reverse
        Facts nvidia_only;
        nvidia_only.nvidia_built = true;
        nvidia_only.nvidia_module = ModuleState::Present;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::LstmForward, nvidia_only) == BackendFallbackReason::ProviderNotBuilt);
        Facts opencl_only;
        opencl_only.opencl_built = true;
        opencl_only.opencl_module = ModuleState::Present;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::LstmForward, opencl_only) == BackendFallbackReason::ProviderNotBuilt);
        // In plain words, with what to do
        Facts moved_away;
        moved_away.opencl_built = true;
        CHECK(cyxwiz::DescribeNeuralProviderAbsence(Reason(DeviceType::OPENCL, NeuralOp::LstmForward, moved_away),
                                                    DeviceType::OPENCL)
                  .Sentence() == "OpenCL provider not installed. Install the OpenCL GPU pack.");
    }
    SECTION("oneAPI: its kernel library is absent, or of another version") {
        Facts facts;
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::AttentionForward, facts) == BackendFallbackReason::ProviderNotBuilt);
        facts.oneapi_built = true;
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::AttentionForward, facts) ==
              BackendFallbackReason::ProviderNotInstalled);
        facts.oneapi_kernels = ModuleState::WrongAbi;
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::AttentionForward, facts) ==
              BackendFallbackReason::ProviderAbiMismatch);
        facts.oneapi_kernels = ModuleState::Present;
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::AttentionForward, facts) ==
              BackendFallbackReason::OneapiProviderUnavailable);
    }
    SECTION("nothing offered comes first: there is nothing to build, install or turn on") {
        Facts everything;
        everything.nvidia_built = everything.opencl_built = everything.oneapi_built = true;
        everything.disabled = true;
        CHECK(Reason(DeviceType::CPU, NeuralOp::LstmForward, everything) == BackendFallbackReason::ProviderNotOffered);
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::Conv2dForward, everything) == BackendFallbackReason::ProviderNotOffered);
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::LstmForward, everything) == BackendFallbackReason::ProviderNotOffered);
        CHECK(Reason(DeviceType::METAL, NeuralOp::AttentionForward, everything) ==
              BackendFallbackReason::ProviderNotOffered);
        // Offered and turned off
        CHECK(Reason(DeviceType::CUDA, NeuralOp::PpoGae, everything) == BackendFallbackReason::ProviderDisabled);
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::GruBackward, everything) == BackendFallbackReason::ProviderDisabled);
    }
    SECTION("a module file that is there and does not load is not 'not installed'") {
        Facts facts;
        facts.nvidia_built = true;
        facts.nvidia_module = ModuleState::LoadFailed;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderLoadFailed);
        // Found, so the build flag does not decide
        facts.nvidia_built = false;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderLoadFailed);
        facts.opencl_module = ModuleState::LoadFailed;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::LstmForward, facts) == BackendFallbackReason::ProviderLoadFailed);
        // Nothing offered and turned off still come first
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::Conv2dForward, facts) == BackendFallbackReason::ProviderNotOffered);
        facts.disabled = true;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::MlpForward, facts) == BackendFallbackReason::ProviderDisabled);
    }
    SECTION("a provider that failed its check on the device is absent there with that reason") {
        Facts facts;
        facts.nvidia_built = true;
        facts.nvidia_module = ModuleState::Present;
        facts.failed_verification = true;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::GruForward, facts) == BackendFallbackReason::ProviderFailedVerification);
        facts.opencl_module = ModuleState::Present;
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::AttentionForward, facts) ==
              BackendFallbackReason::ProviderFailedVerification);
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::Conv2dBackward, facts) == BackendFallbackReason::ProviderNotOffered);
        facts.disabled = true;
        CHECK(Reason(DeviceType::CUDA, NeuralOp::GruForward, facts) == BackendFallbackReason::ProviderDisabled);
    }
}

TEST_CASE("What each provider family offers is declared",
          "[gpu_execution][neural_provider][absence]") {
    using cyxwiz::DeviceType;
    using cyxwiz::NeuralOp;
    using cyxwiz::NeuralProviderOfferedFor;
    const NeuralOp all[] = {NeuralOp::RnnForward,       NeuralOp::RnnBackward,       NeuralOp::LstmForward,
                            NeuralOp::LstmBackward,     NeuralOp::GruForward,        NeuralOp::GruBackward,
                            NeuralOp::AttentionForward, NeuralOp::AttentionBackward, NeuralOp::DeviceProbe,
                            NeuralOp::Conv2dForward,    NeuralOp::Conv2dBackward,    NeuralOp::MlpForward,
                            NeuralOp::MlpBackward,      NeuralOp::AdamStep,          NeuralOp::PpoSample,
                            NeuralOp::PpoLoss,          NeuralOp::PpoGae};
    for (const NeuralOp op : all) {
        INFO(cyxwiz::NeuralOpName(op));
        CHECK(NeuralProviderOfferedFor(DeviceType::CUDA, op));
        CHECK_FALSE(NeuralProviderOfferedFor(DeviceType::CPU, op));
        const bool recurrent = op == NeuralOp::RnnForward || op == NeuralOp::RnnBackward ||
                               op == NeuralOp::LstmForward || op == NeuralOp::LstmBackward ||
                               op == NeuralOp::GruForward || op == NeuralOp::GruBackward;
        const bool attention =
            op == NeuralOp::AttentionForward || op == NeuralOp::AttentionBackward || op == NeuralOp::DeviceProbe;
        const bool ppo = op == NeuralOp::PpoSample || op == NeuralOp::PpoLoss || op == NeuralOp::PpoGae;
        const bool mlp = op == NeuralOp::MlpForward || op == NeuralOp::MlpBackward;
        CHECK(NeuralProviderOfferedFor(DeviceType::OPENCL, op) ==
              (recurrent || attention || ppo || mlp || op == NeuralOp::AdamStep || op == NeuralOp::Conv2dForward ||
               op == NeuralOp::Conv2dBackward));
        CHECK(NeuralProviderOfferedFor(DeviceType::ONEAPI, op) == attention);
    }
    // No registered provider claims an op its family does not declare: the
    // declaration says what exists, so a provider must not exceed it.
    // (Checked for the ops a request can be built for without device memory.)
    for (const auto& provider : cyxwiz::NeuralProviderRegistry::Instance().List()) {
        if (std::string(provider->ProviderId()).rfind("cyxwiz.test-stub-", 0) == 0) continue;  // this file's stubs
        for (const NeuralOp op : all) {
            cyxwiz::NeuralOpRequest request = MakeUnsupportedProbe();
            request.op = op;
            request.target = {provider->Platform(), 0};
            if (provider->QueryCapability(request).supported) {
                INFO(provider->ProviderId() << " supports " << cyxwiz::NeuralOpName(op));
                CHECK(NeuralProviderOfferedFor(provider->Platform(), op));
            }
        }
    }
}

TEST_CASE("An absence reason has a name and one sentence saying what to do",
          "[gpu_execution][neural_provider][absence]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::DescribeNeuralProviderAbsence;
    using cyxwiz::DeviceType;

    const auto not_installed = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderNotInstalled, DeviceType::CUDA);
    CHECK(not_installed.reason == BackendFallbackReason::ProviderNotInstalled);
    CHECK(not_installed.fixable);
    CHECK(not_installed.name == "NVIDIA provider not installed");
    CHECK(not_installed.fix == "Install the CUDA GPU pack.");
    CHECK(not_installed.Sentence() == "NVIDIA provider not installed. Install the CUDA GPU pack.");

    const auto not_built = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderNotBuilt, DeviceType::CUDA);
    CHECK(not_built.name == "NVIDIA provider not built");
    CHECK(not_built.fix ==
          "This build has no NVIDIA provider: install the CUDA GPU pack, or build with the gpu-dev preset.");
    CHECK(DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderNotBuilt, DeviceType::OPENCL).fix ==
          "This build has no OpenCL provider: build with the gpu-dev preset.");
    const auto opencl_missing = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderNotInstalled, DeviceType::OPENCL);
    CHECK(opencl_missing.name == "OpenCL provider not installed");
    CHECK(opencl_missing.fix == "Install the OpenCL GPU pack.");
    const auto opencl_other = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderAbiMismatch, DeviceType::OPENCL);
    CHECK(opencl_other.name == "OpenCL provider from another Engine version");
    CHECK(opencl_other.fix == "Install the OpenCL GPU pack of this Engine version.");

    const auto mismatch = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderAbiMismatch, DeviceType::CUDA);
    CHECK(mismatch.name == "NVIDIA provider from another Engine version");
    CHECK(mismatch.fix == "Install the CUDA GPU pack of this Engine version.");
    const auto kernels = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderAbiMismatch, DeviceType::ONEAPI);
    CHECK(kernels.name == "oneAPI kernel library from another Engine version");
    CHECK(kernels.fix == "Rebuild or reinstall cyxwiz-oneapi-kernels for this Engine version, then restart the Engine.");

    const auto disabled = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderDisabled, DeviceType::CUDA);
    CHECK(disabled.fixable);
    CHECK(disabled.name == "Neural providers turned off");

    // Nothing offered: the designed path, nothing to do
    const auto designed = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderNotOffered, DeviceType::CPU);
    CHECK_FALSE(designed.fixable);
    CHECK(designed.name == "No provider is offered for this on the CPU");
    CHECK(designed.fix == "ArrayFire runs it by design; there is nothing to install.");

    // A provider that failed its check on the device: run the check again
    const auto failed_check =
        DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderFailedVerification, DeviceType::CUDA);
    CHECK(failed_check.reason == BackendFallbackReason::ProviderFailedVerification);
    CHECK(failed_check.fixable);
    CHECK(failed_check.Sentence() ==
          "NVIDIA provider failed its check on this device. Preferences > Devices shows what failed and the "
          "fix; Verify again there once it is fixed.");
    CHECK(DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderFailedVerification, DeviceType::OPENCL).name ==
          "OpenCL provider failed its check on this device");

    // A module that is installed and does not load: not "install the pack"
    const auto not_loaded = DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderLoadFailed, DeviceType::CUDA);
    CHECK(not_loaded.reason == BackendFallbackReason::ProviderLoadFailed);
    CHECK(not_loaded.fixable);
    CHECK(not_loaded.name == "NVIDIA provider did not load");
    CHECK(not_loaded.fix ==
          "Its file is installed but did not load: a library it needs may be missing, or the file may be damaged. "
          "Check the NVIDIA driver or reinstall the CUDA GPU pack, then start the Engine again.");
    CHECK(not_loaded.fix.find("Install the") == std::string::npos);
    // With the file and the system's words, as the registry gives them for its own module
    cyxwiz::provider_modules::LoadFailure failure;
    failure.file = std::filesystem::path("runtime") / "cyxwiz-opencl-provider.dll";
    failure.error = "The specified module could not be found, error 126";
    const auto opencl_not_loaded = cyxwiz::provider_modules::DescribeLoadFailure(DeviceType::OPENCL, failure);
    CHECK(opencl_not_loaded.reason == BackendFallbackReason::ProviderLoadFailed);
    CHECK(opencl_not_loaded.name == "OpenCL provider did not load");
    CHECK(opencl_not_loaded.fix ==
          failure.file.string() +
              " is installed but did not load (The specified module could not be found, error 126): a library it "
              "needs may be missing, or the file may be damaged. Check the GPU's OpenCL driver or reinstall the "
              "OpenCL GPU pack, then start the Engine again.");

    // Every reason of the family has words, and they end as a sentence does
    for (const auto reason :
         {BackendFallbackReason::ProviderNotBuilt, BackendFallbackReason::ProviderNotInstalled,
          BackendFallbackReason::ProviderAbiMismatch, BackendFallbackReason::ProviderDisabled,
          BackendFallbackReason::ProviderNotOffered, BackendFallbackReason::NvidiaProviderUnavailable,
          BackendFallbackReason::OpenclProviderUnavailable, BackendFallbackReason::OneapiProviderUnavailable,
          BackendFallbackReason::ProviderFailedVerification, BackendFallbackReason::ProviderLoadFailed}) {
        for (const auto platform : {DeviceType::CUDA, DeviceType::OPENCL, DeviceType::ONEAPI, DeviceType::CPU}) {
            const auto words = DescribeNeuralProviderAbsence(reason, platform);
            INFO(cyxwiz::BackendFallbackReasonName(reason) << " on " << cyxwiz::NeuralDevicePlatformName(platform));
            CHECK_FALSE(words.name.empty());
            REQUIRE_FALSE(words.fix.empty());
            CHECK(words.fix.back() == '.');
            CHECK(words.name.back() != '.');
        }
    }
}

TEST_CASE("The registry says why no provider serves a device in this process",
          "[gpu_execution][neural_provider][absence]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::DeviceType;
    using cyxwiz::NeuralOp;
    using cyxwiz::WhyNoNeuralProviderServes;

    CHECK(WhyNoNeuralProviderServes({DeviceType::CPU, 0}, NeuralOp::LstmForward).reason ==
          BackendFallbackReason::ProviderNotOffered);
    CHECK(WhyNoNeuralProviderServes({DeviceType::ONEAPI, 0}, NeuralOp::Conv2dForward).reason ==
          BackendFallbackReason::ProviderNotOffered);

    struct Restore {
        ~Restore() { cyxwiz::SetNeuralProvidersDisabledForTesting(false); }
    } restore;
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    CHECK(WhyNoNeuralProviderServes({DeviceType::CUDA, 0}, NeuralOp::MlpForward).reason ==
          BackendFallbackReason::ProviderDisabled);
    CHECK(WhyNoNeuralProviderServes({DeviceType::CPU, 0}, NeuralOp::MlpForward).reason ==
          BackendFallbackReason::ProviderNotOffered);
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);

    // What this build made decides the rest. With no provider serving a
    // family, the reason is one of the family's; with one serving it, the
    // question is not asked.
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    if (registry.ListServing({DeviceType::CUDA, 0}).empty()) {
        const auto reason = WhyNoNeuralProviderServes({DeviceType::CUDA, 0}, NeuralOp::MlpForward).reason;
#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
        // The build made the module: it is beside the backend, so "not built"
        // and "not installed" cannot be the answer on a build tree
        CHECK((reason == BackendFallbackReason::NvidiaProviderUnavailable ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::ProviderLoadFailed ||
               reason == BackendFallbackReason::ProviderNotInstalled));
        CHECK(reason != BackendFallbackReason::ProviderNotBuilt);
#else
        CHECK((reason == BackendFallbackReason::ProviderNotBuilt ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::ProviderLoadFailed ||
               reason == BackendFallbackReason::NvidiaProviderUnavailable));
#endif
    }
    if (registry.ListServing({DeviceType::OPENCL, 0}).empty()) {
        const auto reason = WhyNoNeuralProviderServes({DeviceType::OPENCL, 0}, NeuralOp::LstmForward).reason;
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
        // The build made the module: beside the backend it found no OpenCL
        // GPU; moved away, it is not installed
        CHECK((reason == BackendFallbackReason::OpenclProviderUnavailable ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::ProviderLoadFailed ||
               reason == BackendFallbackReason::ProviderNotInstalled));
#else
        CHECK((reason == BackendFallbackReason::ProviderNotBuilt ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::ProviderLoadFailed ||
               reason == BackendFallbackReason::OpenclProviderUnavailable));
#endif
    }
#ifndef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    CHECK(WhyNoNeuralProviderServes({DeviceType::ONEAPI, 0}, NeuralOp::AttentionForward).reason ==
          BackendFallbackReason::ProviderNotBuilt);
#endif
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    // The OpenCL provider is a module: moved away from the build, the backend
    // still loads, no provider serves OpenCL, and a recurrent or attention
    // request there is "not installed", in plain words
    if (!ProviderModuleBesideTests("cyxwiz-opencl-provider")) {
        CHECK(registry.ListServing({DeviceType::OPENCL, 0}).empty());
        for (const NeuralOp op : {NeuralOp::LstmForward, NeuralOp::GruBackward, NeuralOp::AttentionForward}) {
            const auto absence = WhyNoNeuralProviderServes({DeviceType::OPENCL, 0}, op);
            CHECK(absence.reason == BackendFallbackReason::ProviderNotInstalled);
            CHECK(absence.Sentence() == "OpenCL provider not installed. Install the OpenCL GPU pack.");
        }
        CHECK(cyxwiz::OpenclProviderRetentionFloorHidden() == 16);
    }
#endif
}

// The registry's veto (the compute path standard, qualification): a provider
// that failed its check on one device is left out there, for every reader of
// the registry, with its reason; another device of the family keeps it. A
// stub provider on CUDA: no GPU is used, and a real CUDA provider, when one is
// registered, declines the stub's tuple (Float64), as the dispatch test above
// relies on.
TEST_CASE("A provider that failed its check on a device is absent there, with its reason; another device keeps it",
          "[gpu_execution][neural_provider][absence]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::DeviceType;
    using cyxwiz::NeuralOp;
    using cyxwiz::WhyNoNeuralProviderServes;
    constexpr const char* kStub = "cyxwiz.test-stub-checked";
    const cyxwiz::NeuralDeviceTarget checked{DeviceType::CUDA, 0};
    const cyxwiz::NeuralDeviceTarget other{DeviceType::CUDA, 1};
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    struct Removed {
        cyxwiz::NeuralProviderRegistry& registry;
        const cyxwiz::NeuralDeviceTarget target;
        ~Removed() {
            registry.ClearFailedVerification("cyxwiz.test-stub-checked", target);
            registry.UnregisterForTesting("cyxwiz.test-stub-checked");
        }
    } removed{registry, checked};
    registry.Register(std::make_shared<PlatformStubProvider>(kStub, DeviceType::CUDA));

    const auto serves = [&](const cyxwiz::NeuralDeviceTarget& target) {
        for (const auto& provider : registry.ListServing(target))
            if (std::string(provider->ProviderId()) == kStub) return true;
        return false;
    };
    const auto request_on = [](const cyxwiz::NeuralDeviceTarget& target) {
        cyxwiz::NeuralOpRequest request = MakeFixtureRequest(target.platform);
        request.target = target;
        return request;
    };
    REQUIRE(serves(checked));
    REQUIRE(registry.FindSupporting(request_on(checked)) != nullptr);
    CHECK_FALSE(registry.FailedVerification(kStub, checked));

    registry.MarkFailedVerification(kStub, checked, "the device probe's output differed from 2x");
    std::string detail;
    CHECK(registry.FailedVerification(kStub, checked, &detail));
    CHECK(detail == "the device probe's output differed from 2x");
    // Per device: the same family's other device, and another family, keep it
    CHECK_FALSE(registry.FailedVerification(kStub, other));
    CHECK_FALSE(registry.FailedVerification(kStub, {DeviceType::OPENCL, 0}));

    // Absent on the checked device for every reader: the list and the lookup
    CHECK_FALSE(serves(checked));
    CHECK(registry.FindSupporting(request_on(checked)) == nullptr);
    // ... with its reason, in plain words
    const auto absence = WhyNoNeuralProviderServes(checked, NeuralOp::LstmForward);
    CHECK(absence.reason == BackendFallbackReason::ProviderFailedVerification);
    CHECK(absence.Sentence() ==
          "NVIDIA provider failed its check on this device. Preferences > Devices shows what failed and the "
          "fix; Verify again there once it is fixed.");
    // The other device keeps it
    CHECK(serves(other));
    const auto other_pick = registry.FindSupporting(request_on(other));
    REQUIRE(other_pick != nullptr);
    CHECK(std::string(other_pick->ProviderId()) == kStub);
    CHECK(WhyNoNeuralProviderServes(other, NeuralOp::LstmForward).reason !=
          BackendFallbackReason::ProviderFailedVerification);

    // Turned off and nothing offered still come first
    {
        struct Restore {
            ~Restore() { cyxwiz::SetNeuralProvidersDisabledForTesting(false); }
        } restore;
        cyxwiz::SetNeuralProvidersDisabledForTesting(true);
        CHECK(WhyNoNeuralProviderServes(checked, NeuralOp::LstmForward).reason ==
              BackendFallbackReason::ProviderDisabled);
    }
    CHECK(WhyNoNeuralProviderServes({DeviceType::CPU, 0}, NeuralOp::LstmForward).reason ==
          BackendFallbackReason::ProviderNotOffered);

    // Marking again replaces what was found; clearing gives the device back
    registry.MarkFailedVerification(kStub, checked, "a later check differed too");
    CHECK(registry.FailedVerification(kStub, checked, &detail));
    CHECK(detail == "a later check differed too");
    registry.ClearFailedVerification(kStub, checked);
    CHECK_FALSE(registry.FailedVerification(kStub, checked));
    CHECK(serves(checked));
    const auto back = registry.FindSupporting(request_on(checked));
    REQUIRE(back != nullptr);
    CHECK(std::string(back->ProviderId()) == kStub);
    CHECK(WhyNoNeuralProviderServes(checked, NeuralOp::LstmForward).reason !=
          BackendFallbackReason::ProviderFailedVerification);
}

// The loader tells a module file that is there and cannot be loaded (a
// library it needs is missing, a damaged file) from one that is not
// installed, by the rules of the process's one load attempt. A zero-byte file
// under the module's name stands in for it: every system refuses to load it.
TEST_CASE("A failed check narrowed to families leaves the provider out for those families only",
          "[neural_provider][registry]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::DeviceType;
    using cyxwiz::NeuralOp;
    using cyxwiz::WhyNoNeuralProviderServes;
    constexpr const char* kStub = "cyxwiz.test-stub-narrowed";
    const cyxwiz::NeuralDeviceTarget checked{DeviceType::CUDA, 0};
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    struct Removed {
        cyxwiz::NeuralProviderRegistry& registry;
        const cyxwiz::NeuralDeviceTarget target;
        ~Removed() {
            registry.ClearFailedVerification("cyxwiz.test-stub-narrowed", target);
            registry.UnregisterForTesting("cyxwiz.test-stub-narrowed");
        }
    } removed{registry, checked};
    registry.Register(std::make_shared<PlatformStubProvider>(kStub, DeviceType::CUDA));

    const auto lists = [&](const std::vector<std::shared_ptr<cyxwiz::INeuralNetworkProvider>>& providers) {
        for (const auto& provider : providers)
            if (std::string(provider->ProviderId()) == kStub) return true;
        return false;
    };
    cyxwiz::NeuralOpRequest lstm = MakeFixtureRequest(DeviceType::CUDA);  // the stub takes LstmForward
    lstm.target = checked;

    // Wrong numbers in the fused MLP only: the recurrent op it serves stays
    registry.MarkFailedVerification(kStub, checked, "fused_mlp differed", {"fused_mlp"});
    CHECK(registry.FailedVerification(kStub, checked));
    CHECK(registry.FailedVerificationFor(kStub, checked, NeuralOp::MlpForward));
    CHECK(registry.FailedVerificationFor(kStub, checked, NeuralOp::MlpBackward));
    CHECK_FALSE(registry.FailedVerificationFor(kStub, checked, NeuralOp::LstmForward));
    CHECK_FALSE(registry.FailedVerificationFor(kStub, checked, NeuralOp::AttentionForward));
    CHECK(lists(registry.ListServing(checked, NeuralOp::LstmForward)));
    CHECK_FALSE(lists(registry.ListServing(checked, NeuralOp::MlpForward)));
    // The whole-device list stays strict for readers that name no op
    CHECK_FALSE(lists(registry.ListServing(checked)));
    const auto pick = registry.FindSupporting(lstm);
    REQUIRE(pick != nullptr);
    CHECK(std::string(pick->ProviderId()) == kStub);
    CHECK(WhyNoNeuralProviderServes(checked, NeuralOp::MlpForward).reason ==
          BackendFallbackReason::ProviderFailedVerification);
    CHECK(WhyNoNeuralProviderServes(checked, NeuralOp::LstmForward).reason !=
          BackendFallbackReason::ProviderFailedVerification);

    // Narrowed to the op's own family: left out for it
    registry.MarkFailedVerification(kStub, checked, "recurrent differed", {"recurrent"});
    CHECK(registry.FindSupporting(lstm) == nullptr);
    CHECK_FALSE(registry.FailedVerificationFor(kStub, checked, NeuralOp::MlpForward));

    // No family named: every op, as before
    registry.MarkFailedVerification(kStub, checked, "the device probe differed");
    CHECK(registry.FindSupporting(lstm) == nullptr);
    CHECK(registry.FailedVerificationFor(kStub, checked, NeuralOp::AttentionForward));
}

TEST_CASE("A provider module file that is there and does not load is not reported as not installed",
          "[gpu_execution][neural_provider][absence]") {
    namespace fs = std::filesystem;
    using cyxwiz::DeviceType;
    using cyxwiz::provider_absence::ModuleState;
    using cyxwiz::provider_modules::CheckProviderModuleFileForTesting;
    using cyxwiz::provider_modules::Module;
#ifdef _WIN32
    const std::string file_name = "cyxwiz-nvidia-provider.dll";
#else
    const std::string file_name = "libcyxwiz-nvidia-provider.so";
#endif
    std::error_code ec;
    const fs::path folder = fs::temp_directory_path() / "cyxwiz_provider_module_load_test";
    fs::remove_all(folder, ec);
    REQUIRE(fs::create_directories(folder, ec));
    struct FolderRemoved {
        fs::path folder;
        ~FolderRemoved() {
            std::error_code ignored;
            fs::remove_all(folder, ignored);
        }
    } folder_removed{folder};
    const fs::path damaged = folder / file_name;
    { std::ofstream(damaged, std::ios::binary).flush(); }
    REQUIRE(fs::exists(damaged));
    REQUIRE(fs::file_size(damaged) == 0);

    std::string error;
    CHECK(CheckProviderModuleFileForTesting(Module::Nvidia, damaged, error) == ModuleState::LoadFailed);
    INFO(error);
    CHECK_FALSE(error.empty());
#ifdef _WIN32
    CHECK(error.find(", error ") != std::string::npos);  // the system's code with its words
    CHECK(error.find("%1") == std::string::npos);
#endif
    // Its words name the file and the error, and do not say to install the pack
    cyxwiz::provider_modules::LoadFailure failure{damaged, error};
    const auto words = cyxwiz::provider_modules::DescribeLoadFailure(DeviceType::CUDA, failure);
    CHECK(words.reason == cyxwiz::BackendFallbackReason::ProviderLoadFailed);
    CHECK(words.fix.find(damaged.string()) != std::string::npos);
    CHECK(words.fix.find(error) != std::string::npos);
    CHECK(words.fix.find("Install the CUDA GPU pack") == std::string::npos);

    // No file at all: not found, not a failed load
    error.clear();
    CHECK(CheckProviderModuleFileForTesting(Module::Opencl, folder / "absent" / file_name, error) ==
          ModuleState::NotFound);
    CHECK(error.empty());
#ifdef _WIN32
    // A library that loads and is not a provider module: another ABI, as before
    wchar_t system_folder[MAX_PATH];
    const UINT length = GetSystemDirectoryW(system_folder, MAX_PATH);
    REQUIRE((length > 0 && length < MAX_PATH));
    CHECK(CheckProviderModuleFileForTesting(Module::Nvidia, fs::path(system_folder) / "kernel32.dll", error) ==
          ModuleState::WrongAbi);
#endif
}

// What a provider module is, for the record of its check: its file, ABI,
// version and the file's SHA-256, equal to the one computed apart from the
// backend (the Engine's own SHA-256 of a file). Checked for each module this
// build placed beside the backend; skipped for one that is not there.
TEST_CASE("A provider module is described by its file and the file's SHA-256",
          "[gpu_execution][neural_provider][absence]") {
    using cyxwiz::DeviceType;
    using cyxwiz::provider_absence::ModuleState;
    using cyxwiz::provider_modules::DescribeNeuralProviderModule;

    CHECK_FALSE(DescribeNeuralProviderModule(DeviceType::CPU).has_value());
    CHECK_FALSE(DescribeNeuralProviderModule(DeviceType::METAL).has_value());
    CHECK_FALSE(DescribeNeuralProviderModule(DeviceType::VULKAN).has_value());
#ifndef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    CHECK_FALSE(DescribeNeuralProviderModule(DeviceType::ONEAPI).has_value());
#endif
    // Whether this backend can hash files at all (OpenSSL in its build)
    const bool backend_hashes = cyxwiz::Utilities::HashText("x", "sha256").success;

    struct Expected {
        DeviceType platform;
        const char* provider_id;
        const char* stem;
    };
    for (const Expected expected : {Expected{DeviceType::CUDA, cyxwiz::compute_path_provider::Nvidia,
                                             "cyxwiz-nvidia-provider"},
                                    Expected{DeviceType::OPENCL, cyxwiz::compute_path_provider::Opencl,
                                             "cyxwiz-opencl-provider"}}) {
        INFO(expected.stem);
        const auto identity = DescribeNeuralProviderModule(expected.platform);
        REQUIRE(identity.has_value());
        CHECK(identity->provider_id == expected.provider_id);
#if defined(_WIN32)
        CHECK(identity->file_name == std::string(expected.stem) + ".dll");
#elif defined(__APPLE__)
        CHECK(identity->file_name == "lib" + std::string(expected.stem) + ".dylib");
#else
        CHECK(identity->file_name == "lib" + std::string(expected.stem) + ".so");
#endif
        if (identity->path.empty()) {
            CHECK(identity->state == ModuleState::NotFound);
            CHECK(identity->sha256.empty());
            WARN(expected.stem << ": not checked, no module is installed or built here");
            continue;
        }
        CHECK(identity->state != ModuleState::NotFound);
        if (identity->state == ModuleState::Present) {
            CHECK(identity->abi == CYXWIZ_NEURAL_PROVIDER_MODULE_ABI);
        }
        if (!backend_hashes) {
            CHECK(identity->sha256.empty());
            CHECK_FALSE(identity->sha256_error.empty());
            WARN(expected.stem << ": the backend has no SHA-256 in this build: " << identity->sha256_error);
            continue;
        }
        INFO(identity->sha256_error);
        REQUIRE(identity->sha256.size() == 64);
        CHECK(std::all_of(identity->sha256.begin(), identity->sha256.end(), [](char c) {
            return std::isdigit(static_cast<unsigned char>(c)) != 0 || (c >= 'a' && c <= 'f');
        }));
        std::string independent;
        std::string error;
        REQUIRE(cyxwiz::Sha256File(identity->path, independent, error));
        CHECK(identity->sha256 == independent);
        // Computed once per process: asking again gives the same
        CHECK(DescribeNeuralProviderModule(expected.platform)->sha256 == identity->sha256);
    }
}

#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
#include "../oneapi/cyxwiz_oneapi_kernels.h"
#include "algorithms/providers/oneapi_kernel_library_check.h"

// The oneAPI kernel library's version check: a library of another version, or
// one without the entry points, is provider_abi_mismatch (not a failure of a
// run's first call); one that does not load is oneapi_provider_unavailable.
// Checked with files every machine has: no oneAPI device is needed.
TEST_CASE("The oneAPI kernel library is checked for its version",
          "[gpu_execution][neural_provider][absence][oneapi]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::OneapiKernelLibraryVerdict;
    CHECK(OneapiKernelLibraryVerdict(true, true, CYXWIZ_ONEAPI_KERNELS_ABI) ==
          BackendFallbackReason::BackendInternalError);
    CHECK(OneapiKernelLibraryVerdict(true, true, CYXWIZ_ONEAPI_KERNELS_ABI - 1) ==
          BackendFallbackReason::ProviderAbiMismatch);
    CHECK(OneapiKernelLibraryVerdict(true, true, CYXWIZ_ONEAPI_KERNELS_ABI + 1) ==
          BackendFallbackReason::ProviderAbiMismatch);
    CHECK(OneapiKernelLibraryVerdict(true, false, CYXWIZ_ONEAPI_KERNELS_ABI) ==
          BackendFallbackReason::ProviderAbiMismatch);
    CHECK(OneapiKernelLibraryVerdict(false, false, 0) == BackendFallbackReason::OneapiProviderUnavailable);

    std::string detail;
    CHECK(cyxwiz::CheckOneapiKernelLibraryForTesting("no-such-folder/cyxwiz-oneapi-kernels-missing.dll", detail) ==
          BackendFallbackReason::OneapiProviderUnavailable);
    CHECK(detail.find("could not load") != std::string::npos);
    // A real library that is not the kernel library: loads, has none of its entry points
#ifdef _WIN32
    const char* other = "kernel32.dll";
#else
    const char* other = "libc.so.6";
#endif
    CHECK(cyxwiz::CheckOneapiKernelLibraryForTesting(other, detail) == BackendFallbackReason::ProviderAbiMismatch);
    CHECK(detail.find("missing entry points") != std::string::npos);
    // Its words: another Engine version, and what to do
    CHECK(cyxwiz::DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderAbiMismatch, cyxwiz::DeviceType::ONEAPI)
              .Sentence() ==
          "oneAPI kernel library from another Engine version. Rebuild or reinstall cyxwiz-oneapi-kernels for this "
          "Engine version, then restart the Engine.");
}
#endif

// ---- Verify's provider evidence, applied (ApplyComputePathEvidence) --------

namespace {

constexpr const char* kEvidenceStub = "cyxwiz.test-stub-evidence";

// The module the evidence was checked against, and the one "loaded now"
cyxwiz::LoadedProviderModule EvidenceModule() {
    cyxwiz::LoadedProviderModule module;
    module.provider_id = kEvidenceStub;
    module.file = "cyxwiz-test-provider.dll";
    module.version = "cyxwiz.test-stub-evidence 1.2.3 / evidence fixture";
    module.abi = 4;
    module.sha256 = std::string(64, 'b');
    return module;
}

cyxwiz::ComputePathEvidence EvidenceEntry(const char* family, cyxwiz::ComputePathEvidenceResult result,
                                          const cyxwiz::LoadedProviderModule& module = EvidenceModule()) {
    cyxwiz::ComputePathEvidence entry;
    entry.family = family;
    entry.provider_id = kEvidenceStub;
    entry.status = "shipped";
    entry.result = result;
    if (result == cyxwiz::ComputePathEvidenceResult::Failed) {
        entry.stage = "parity";
        entry.detail = "LSTM differs from ArrayFire's CPU backend by 0.02 of its largest value";
    }
    entry.module_file = module.file;
    entry.module_version = module.version;
    entry.module_abi = module.abi;
    entry.module_sha256 = module.sha256;
    return entry;
}

// A current CUDA route (device 0) whose evidence holds `entries`, and the
// route as this machine discovers it
cyxwiz::RouteQualificationSnapshot EvidenceSnapshot(std::vector<cyxwiz::ComputePathEvidence> entries) {
    cyxwiz::RouteQualificationRecord record;
    record.type = cyxwiz::DeviceType::CUDA;
    record.device_id = 0;
    record.physical_fingerprint = "pci:test:0000:01:00.0";
    record.operation_count = cyxwiz::kRouteQualificationOperationCount;
    record.pass_count = record.operation_count;
    record.certified = true;
    record.compute_paths = std::move(entries);
    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = cyxwiz::kRouteQualificationMatrixId;
    snapshot.routes = {record};
    return snapshot;
}

std::vector<cyxwiz::DeviceInfo> EvidenceDevices(const std::string& fingerprint = "pci:test:0000:01:00.0") {
    cyxwiz::DeviceInfo route;
    route.type = cyxwiz::DeviceType::CUDA;
    route.device_id = 0;
    route.physical_fingerprint = fingerprint;
    route.physical_fingerprint_known = true;
    return {route};
}

std::optional<cyxwiz::LoadedProviderModule> LoadedEvidenceModule(cyxwiz::DeviceType platform) {
    if (platform != cyxwiz::DeviceType::CUDA) return std::nullopt;
    return EvidenceModule();
}

}  // namespace

// What Verify's provider checks do to the registry: a check that failed,
// timed out or crashed for the module loaded now leaves the provider out on
// that device; a check of another module, of a route whose evidence is not
// current, or that judged nothing changes nothing; a check that passes again
// lifts it. A stub provider on CUDA and a stand-in for the loaded module: no
// GPU is used (a real CUDA provider, when registered, declines the fixture).
TEST_CASE("Verify's provider evidence leaves a provider out only for the module and device it judged",
          "[gpu_execution][neural_provider][qualification][compute_path]") {
    using cyxwiz::ApplyComputePathEvidence;
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::ComputePathEvidenceResult;
    using cyxwiz::ComputePathEvidenceUse;
    using cyxwiz::DeviceType;
    const cyxwiz::NeuralDeviceTarget checked{DeviceType::CUDA, 0};
    const cyxwiz::NeuralDeviceTarget other{DeviceType::CUDA, 1};
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    struct Removed {
        cyxwiz::NeuralProviderRegistry& registry;
        ~Removed() {
            registry.ClearFailedVerification(kEvidenceStub, {DeviceType::CUDA, 0});
            registry.UnregisterForTesting(kEvidenceStub);
        }
    } removed{registry};
    registry.Register(std::make_shared<PlatformStubProvider>(kEvidenceStub, DeviceType::CUDA));
    const auto request_on = [](const cyxwiz::NeuralDeviceTarget& target) {
        cyxwiz::NeuralOpRequest request = MakeFixtureRequest(target.platform);
        request.target = target;
        return request;
    };
    const auto served_by_stub = [&](const cyxwiz::NeuralDeviceTarget& target) {
        const auto found = registry.FindSupporting(request_on(target));
        return found != nullptr && std::string(found->ProviderId()) == kEvidenceStub;
    };
    REQUIRE(served_by_stub(checked));

    SECTION("failed, timed out or crashed for this module and device: left out there, with its reason") {
        for (const auto result : {ComputePathEvidenceResult::Failed, ComputePathEvidenceResult::TimedOut,
                                  ComputePathEvidenceResult::Crashed}) {
            INFO(cyxwiz::ComputePathEvidenceResultName(result));
            const auto summary = ApplyComputePathEvidence(EvidenceSnapshot({EvidenceEntry("recurrent", result)}),
                                                          EvidenceDevices(), LoadedEvidenceModule);
            CHECK(registry.FindSupporting(request_on(checked)) == nullptr);
            CHECK(cyxwiz::WhyNoNeuralProviderServes(checked, cyxwiz::NeuralOp::LstmForward).reason ==
                  BackendFallbackReason::ProviderFailedVerification);
            std::string detail;
            REQUIRE(registry.FailedVerification(kEvidenceStub, checked, &detail));
            CHECK(detail.find("recurrent") != std::string::npos);
            if (result == ComputePathEvidenceResult::Failed) {
                // Wrong numbers in one family leave the provider out for that
                // family only: the detail says so, and another family's op
                // is still served
                CHECK(detail.find("for recurrent") != std::string::npos);
                CHECK(detail.find("other operations still run") != std::string::npos);
                CHECK(registry.FailedVerificationFor(kEvidenceStub, checked, cyxwiz::NeuralOp::MlpForward) == false);
                CHECK(cyxwiz::WhyNoNeuralProviderServes(checked, cyxwiz::NeuralOp::AttentionForward).reason !=
                      BackendFallbackReason::ProviderFailedVerification);
            } else {
                // A timeout or a crash puts the driver in doubt: every operation
                CHECK(detail.find("every operation") != std::string::npos);
                CHECK(registry.FailedVerificationFor(kEvidenceStub, checked, cyxwiz::NeuralOp::MlpForward));
            }
            // The device's other devices keep it
            CHECK(served_by_stub(other));
            REQUIRE(summary.entries.size() == 1);
            CHECK(summary.entries[0].use == ComputePathEvidenceUse::Vetoed);
            CHECK(summary.Count(ComputePathEvidenceUse::Vetoed) == 1);
            REQUIRE(summary.left_out.size() == 1);
            CHECK(summary.left_out[0] == std::string(kEvidenceStub) + " on cuda device 0");
            CHECK(summary.OutcomeLine().find(kEvidenceStub) != std::string::npos);
            registry.ClearFailedVerification(kEvidenceStub, checked);
        }
    }
    SECTION("evidence for another module: the provider still serves, and is not verified for this one") {
        auto older = EvidenceModule();
        older.sha256 = std::string(64, 'c');
        const auto summary =
            ApplyComputePathEvidence(EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed, older)}),
                                     EvidenceDevices(), LoadedEvidenceModule);
        CHECK(served_by_stub(checked));
        CHECK_FALSE(registry.FailedVerification(kEvidenceStub, checked));
        REQUIRE(summary.entries.size() == 1);
        CHECK(summary.entries[0].use == ComputePathEvidenceUse::OtherModule);
        CHECK(summary.entries[0].why.find("SHA-256") != std::string::npos);
        CHECK(summary.left_out.empty());
        // Another version or ABI is another module too
        auto other_version = EvidenceModule();
        other_version.version = "cyxwiz.test-stub-evidence 1.2.2 / evidence fixture";
        auto other_abi = EvidenceModule();
        other_abi.abi = 3;
        for (const auto& module : {other_version, other_abi}) {
            const auto again = ApplyComputePathEvidence(
                EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Crashed, module)}),
                EvidenceDevices(), LoadedEvidenceModule);
            CHECK(again.Count(ComputePathEvidenceUse::OtherModule) == 1);
            CHECK(served_by_stub(checked));
        }
        // No module loaded for the device family: nothing is judged against it
        const auto none = ApplyComputePathEvidence(
            EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)}), EvidenceDevices(),
            [](DeviceType) { return std::optional<cyxwiz::LoadedProviderModule>{}; });
        CHECK(none.Count(ComputePathEvidenceUse::OtherModule) == 1);
        CHECK(served_by_stub(checked));
    }
    SECTION("a check that passes again for this module lifts the veto") {
        ApplyComputePathEvidence(EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)}),
                                 EvidenceDevices(), LoadedEvidenceModule);
        REQUIRE_FALSE(served_by_stub(checked));
        const auto summary = ApplyComputePathEvidence(
            EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Verified)}), EvidenceDevices(),
            LoadedEvidenceModule);
        CHECK(served_by_stub(checked));
        CHECK(summary.Count(ComputePathEvidenceUse::Verified) == 1);
        REQUIRE(summary.lifted.size() == 1);
        CHECK(summary.lifted[0] == std::string(kEvidenceStub) + " on cuda device 0");
    }
    SECTION("one family failed and another passed: the provider stays out on the device") {
        const auto summary = ApplyComputePathEvidence(
            EvidenceSnapshot({EvidenceEntry("device_probe", ComputePathEvidenceResult::Verified),
                              EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)}),
            EvidenceDevices(), LoadedEvidenceModule);
        CHECK_FALSE(served_by_stub(checked));
        CHECK(summary.Count(ComputePathEvidenceUse::Vetoed) == 1);
        CHECK(summary.Count(ComputePathEvidenceUse::Verified) == 1);
        CHECK(summary.lifted.empty());
    }
    SECTION("a route whose evidence is not current applies nothing") {
        // Another physical device under the same ordinal
        auto summary = ApplyComputePathEvidence(
            EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)}),
            EvidenceDevices("pci:test:0000:02:00.0"), LoadedEvidenceModule);
        CHECK(served_by_stub(checked));
        REQUIRE(summary.entries.size() == 1);
        CHECK(summary.entries[0].use == ComputePathEvidenceUse::StaleRoute);
        CHECK_FALSE(summary.entries[0].why.empty());
        // The device is not there
        summary = ApplyComputePathEvidence(EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)}),
                                           {}, LoadedEvidenceModule);
        CHECK(served_by_stub(checked));
        CHECK(summary.Count(ComputePathEvidenceUse::StaleRoute) == 1);
        // A failed route verdict is not current evidence either
        auto failed_route = EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)});
        failed_route.routes[0].certified = false;
        failed_route.routes[0].pass_count -= 1;
        failed_route.routes[0].failure_count = 1;
        summary = ApplyComputePathEvidence(failed_route, EvidenceDevices(), LoadedEvidenceModule);
        CHECK(served_by_stub(checked));
        CHECK(summary.Count(ComputePathEvidenceUse::StaleRoute) == 1);
    }
    SECTION("absent and not checked judge nothing, and lift nothing") {
        ApplyComputePathEvidence(EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::Failed)}),
                                 EvidenceDevices(), LoadedEvidenceModule);
        const auto summary = ApplyComputePathEvidence(
            EvidenceSnapshot({EvidenceEntry("recurrent", ComputePathEvidenceResult::NotChecked),
                              EvidenceEntry("fused_attention", ComputePathEvidenceResult::Absent)}),
            EvidenceDevices(), LoadedEvidenceModule);
        CHECK(summary.Count(ComputePathEvidenceUse::NotJudged) == 2);
        CHECK(summary.lifted.empty());
        CHECK_FALSE(served_by_stub(checked));
    }
    SECTION("no evidence: the provider is used") {
        const auto summary = ApplyComputePathEvidence(EvidenceSnapshot({}), EvidenceDevices(), LoadedEvidenceModule);
        CHECK(summary.entries.empty());
        CHECK(served_by_stub(checked));
    }
}
