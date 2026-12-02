// tofix68 phase 2: the provider registry and the capability-reporting-only
// NVIDIA skeleton. Valid in both build configurations — a portable build
// has an empty registry (the normal state); a provider-enabled build with
// a CUDA device registers the skeleton, which truthfully supports nothing.

#include <catch2/catch_test_macros.hpp>

#include "algorithms/providers/neural_provider_absence.h"

#include <cyxwiz/neural_provider.h>

#include <filesystem>
#include <memory>
#include <string>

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
bool ProviderModuleBesideTests(const std::string& stem) {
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
    INFO("provider-enabled build: nvidia skeleton expected when a CUDA "
         "device is present");
    CHECK(found_nvidia);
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
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::MlpForward, everything) == BackendFallbackReason::ProviderNotOffered);
        CHECK(Reason(DeviceType::ONEAPI, NeuralOp::LstmForward, everything) == BackendFallbackReason::ProviderNotOffered);
        CHECK(Reason(DeviceType::METAL, NeuralOp::AttentionForward, everything) ==
              BackendFallbackReason::ProviderNotOffered);
        // Offered and turned off
        CHECK(Reason(DeviceType::CUDA, NeuralOp::PpoGae, everything) == BackendFallbackReason::ProviderDisabled);
        CHECK(Reason(DeviceType::OPENCL, NeuralOp::GruBackward, everything) == BackendFallbackReason::ProviderDisabled);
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
        CHECK(NeuralProviderOfferedFor(DeviceType::OPENCL, op) == (recurrent || attention));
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

    // Every reason of the family has words, and they end as a sentence does
    for (const auto reason :
         {BackendFallbackReason::ProviderNotBuilt, BackendFallbackReason::ProviderNotInstalled,
          BackendFallbackReason::ProviderAbiMismatch, BackendFallbackReason::ProviderDisabled,
          BackendFallbackReason::ProviderNotOffered, BackendFallbackReason::NvidiaProviderUnavailable,
          BackendFallbackReason::OpenclProviderUnavailable, BackendFallbackReason::OneapiProviderUnavailable}) {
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

    CHECK(WhyNoNeuralProviderServes(DeviceType::CPU, NeuralOp::LstmForward).reason ==
          BackendFallbackReason::ProviderNotOffered);
    CHECK(WhyNoNeuralProviderServes(DeviceType::OPENCL, NeuralOp::PpoSample).reason ==
          BackendFallbackReason::ProviderNotOffered);

    struct Restore {
        ~Restore() { cyxwiz::SetNeuralProvidersDisabledForTesting(false); }
    } restore;
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    CHECK(WhyNoNeuralProviderServes(DeviceType::CUDA, NeuralOp::MlpForward).reason ==
          BackendFallbackReason::ProviderDisabled);
    CHECK(WhyNoNeuralProviderServes(DeviceType::CPU, NeuralOp::MlpForward).reason ==
          BackendFallbackReason::ProviderNotOffered);
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);

    // What this build made decides the rest. With no provider serving a
    // family, the reason is one of the family's; with one serving it, the
    // question is not asked.
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    if (registry.ListServing({DeviceType::CUDA, 0}).empty()) {
        const auto reason = WhyNoNeuralProviderServes(DeviceType::CUDA, NeuralOp::MlpForward).reason;
#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
        // The build made the module: it is beside the backend, so "not built"
        // and "not installed" cannot be the answer on a build tree
        CHECK((reason == BackendFallbackReason::NvidiaProviderUnavailable ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::ProviderNotInstalled));
        CHECK(reason != BackendFallbackReason::ProviderNotBuilt);
#else
        CHECK((reason == BackendFallbackReason::ProviderNotBuilt ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::NvidiaProviderUnavailable));
#endif
    }
    if (registry.ListServing({DeviceType::OPENCL, 0}).empty()) {
        const auto reason = WhyNoNeuralProviderServes(DeviceType::OPENCL, NeuralOp::LstmForward).reason;
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
        // The build made the module: beside the backend it found no OpenCL
        // GPU; moved away, it is not installed
        CHECK((reason == BackendFallbackReason::OpenclProviderUnavailable ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::ProviderNotInstalled));
#else
        CHECK((reason == BackendFallbackReason::ProviderNotBuilt ||
               reason == BackendFallbackReason::ProviderAbiMismatch ||
               reason == BackendFallbackReason::OpenclProviderUnavailable));
#endif
    }
#ifndef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    CHECK(WhyNoNeuralProviderServes(DeviceType::ONEAPI, NeuralOp::AttentionForward).reason ==
          BackendFallbackReason::ProviderNotBuilt);
#endif
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    // The OpenCL provider is a module: moved away from the build, the backend
    // still loads, no provider serves OpenCL, and a recurrent or attention
    // request there is "not installed", in plain words
    if (!ProviderModuleBesideTests("cyxwiz-opencl-provider")) {
        CHECK(registry.ListServing({DeviceType::OPENCL, 0}).empty());
        for (const NeuralOp op : {NeuralOp::LstmForward, NeuralOp::GruBackward, NeuralOp::AttentionForward}) {
            const auto absence = WhyNoNeuralProviderServes(DeviceType::OPENCL, op);
            CHECK(absence.reason == BackendFallbackReason::ProviderNotInstalled);
            CHECK(absence.Sentence() == "OpenCL provider not installed. Install the OpenCL GPU pack.");
        }
        CHECK(cyxwiz::OpenclProviderRetentionFloorHidden() == 16);
    }
#endif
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
