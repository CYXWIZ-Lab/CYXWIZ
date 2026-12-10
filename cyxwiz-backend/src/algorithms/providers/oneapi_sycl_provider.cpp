// oneAPI (SYCL) neural provider, device-resident attention (tofix112 phase
// 5b, tenant #3 of the device-keyed dispatch).
//
// The kernels live in cyxwiz-oneapi-kernels, a separate library built with
// the Intel DPC++ compiler (cyxwiz-backend/oneapi). This file is plain C++:
// it loads that library at first use through its C ABI, so the backend
// builds with any compiler and users without oneAPI never load SYCL.
//
// The library is loaded only while ArrayFire's oneAPI backend is loaded, so
// it binds the SYCL runtime ArrayFire already uses (same sycl8.dll). It is
// loaded and its version checked once, when the provider registers (the
// registry's first use); capability queries and calls only read that
// verdict, so a query never loads a library (Compile asks on the GUI thread).
// A failed verdict is kept, with its reason, for the process: installing or
// replacing the library takes effect when the Engine is started again. Data is
// host-staged by ExecuteNeuralOpOnDevice (ArrayFire 3.10 exposes no SYCL
// queue or context to share buffers safely), so buffer handles here are
// host float arrays; the kernels still run on the oneAPI device. That staging
// makes short attention slower than ArrayFire, so attention under the floor
// (oneapi_attention_floor.h, 1,024 x 1,024 scores) is declined and stays there.
#include "cyxwiz/neural_provider.h"
#include "neural_attention_contract.h"

#include "neural_provider_absence.h"
#include "neural_provider_modules.h"
#include "oneapi_attention_floor.h"
#include "oneapi_kernel_library_check.h"

#include "../../../oneapi/cyxwiz_oneapi_kernels.h"
#include "../../core/loaded_library.h"

#include <spdlog/spdlog.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <arrayfire.h>

#include <atomic>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>

namespace cyxwiz {

namespace {

constexpr const char* kProviderId = "cyxwiz.oneapi-sycl-attention";
constexpr const char* kProviderSemver = "0.2.0-attention-floor";
// Attention under this many scores (seq x kv_seq) is declined and stays on
// ArrayFire (oneapi_attention_floor.h). Test-overridable only
// (SetOneapiProviderAttentionFloorForTesting).
std::atomic<size_t> g_attention_floor_scores{provider_modules::kOneapiAttentionFloorScoresDefault};

#ifdef _WIN32
constexpr const char* kKernelLibrary = "cyxwiz-oneapi-kernels.dll";
#else
constexpr const char* kKernelLibrary = "libcyxwiz-oneapi-kernels.so";
#endif

bool ArrayFireOneapiLoaded() { return detail::IsLibraryLoaded("afoneapi"); }

// How the process found the kernel library: not checked yet (Present until a
// load says otherwise), or known to be of another ABI, or not loadable.
std::atomic<provider_absence::ModuleState> g_kernel_state{provider_absence::ModuleState::Present};

}  // namespace

// Why a kernel library file cannot be used, from what its load found:
// BackendInternalError when it can; ProviderAbiMismatch when an entry point
// is missing or its ABI number is another one (a library of another Engine
// version); OneapiProviderUnavailable when it does not load at all (the oneAPI
// runtime it needs is missing).
BackendFallbackReason OneapiKernelLibraryVerdict(bool loaded, bool entry_points, int abi) {
    if (!loaded) return BackendFallbackReason::OneapiProviderUnavailable;
    if (!entry_points || abi != CYXWIZ_ONEAPI_KERNELS_ABI) return BackendFallbackReason::ProviderAbiMismatch;
    return BackendFallbackReason::BackendInternalError;
}

namespace {

// Lazily loaded kernel library (never unloaded: SYCL objects it owns live
// for the process).
class KernelLibrary {
public:
    // installed: the installed library (provider_modules::Locate), whose verdict the absence
    // reason reports (OneapiKernelLibraryState); false for a check of another file.
    explicit KernelLibrary(std::filesystem::path path, bool installed = true)
        : path_(std::move(path)), installed_(installed) {}

    const std::filesystem::path& Path() const { return path_; }

    // The verdict of the one load, without loading: true once the entry
    // points are bound; false with why and the reason when the load failed or
    // has not happened (the provider is then not registered).
    bool Ready(std::string& failure, BackendFallbackReason& failure_reason) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (loaded_) return true;
        failure_reason = failure_.empty() ? BackendFallbackReason::OneapiProviderUnavailable : reason_;
        failure = failure_.empty() ? std::string("the oneAPI kernel library was not loaded when the providers "
                                                 "registered; restart the Engine to load it")
                                   : failure_;
        return false;
    }

    // Loads and checks the library, once: true once the entry points are
    // bound; a failure is kept and explained for the process, with its reason
    // (OneapiKernelLibraryVerdict) in failure_reason. Called at registration.
    bool Ensure(std::string& failure, BackendFallbackReason* failure_reason = nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (loaded_) return true;
        if (failure_reason) *failure_reason = reason_;
        if (!failure_.empty()) {
            failure = failure_;
            return false;
        }
        if (!ArrayFireOneapiLoaded()) {
            // Not sticky: ArrayFire loads its oneAPI backend on first use.
            failure = "ArrayFire's oneAPI backend is not loaded in this process";
            if (failure_reason) *failure_reason = BackendFallbackReason::OneapiProviderUnavailable;
            return false;
        }
        return LoadLocked(failure, failure_reason);
    }

    // Loads the library and checks it, whatever ArrayFire has loaded (for a
    // check of the file alone). Same verdict and stickiness as Ensure.
    bool Check(std::string& failure, BackendFallbackReason& failure_reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (loaded_) return true;
        failure_reason = reason_;
        if (!failure_.empty()) {
            failure = failure_;
            return false;
        }
        return LoadLocked(failure, &failure_reason);
    }

private:
    bool LoadLocked(std::string& failure, BackendFallbackReason* failure_reason) {
#ifdef _WIN32
        HMODULE module = LoadLibraryExW(path_.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        const auto symbol = [&](const char* name) {
            return module ? reinterpret_cast<void*>(GetProcAddress(module, name)) : nullptr;
        };
#else
        void* module = dlopen(path_.string().c_str(), RTLD_NOW | RTLD_LOCAL);
        const auto symbol = [&](const char* name) { return module ? dlsym(module, name) : nullptr; };
#endif
        if (!module) {
            failure_ = "could not load " + path_.string() + " (the oneAPI runtime it needs may be missing)";
            reason_ = OneapiKernelLibraryVerdict(false, false, 0);
            failure = failure_;
            if (failure_reason) *failure_reason = reason_;
            return false;
        }
        abi_ = reinterpret_cast<int (*)()>(symbol("cyxwiz_oneapi_kernels_abi"));
        info_ = reinterpret_cast<int (*)(char*, size_t)>(symbol("cyxwiz_oneapi_runtime_info"));
        probe_ = reinterpret_cast<decltype(probe_)>(symbol("cyxwiz_oneapi_device_probe"));
        forward_ = reinterpret_cast<decltype(forward_)>(symbol("cyxwiz_oneapi_attention_forward"));
        backward_ = reinterpret_cast<decltype(backward_)>(symbol("cyxwiz_oneapi_attention_backward"));
        const bool entry_points = abi_ && info_ && probe_ && forward_ && backward_;
        const int abi = abi_ ? abi_() : 0;
        reason_ = OneapiKernelLibraryVerdict(true, entry_points, abi);
        if (!entry_points) {
            failure_ = path_.string() + " is missing entry points";
        } else if (abi != CYXWIZ_ONEAPI_KERNELS_ABI) {
            failure_ = path_.string() + " has ABI " + std::to_string(abi) + ", this Engine needs " +
                       std::to_string(CYXWIZ_ONEAPI_KERNELS_ABI);
        }
        if (!failure_.empty()) {
            if (installed_ && reason_ == BackendFallbackReason::ProviderAbiMismatch)
                g_kernel_state = provider_absence::ModuleState::WrongAbi;
            failure = failure_;
            if (failure_reason) *failure_reason = reason_;
            return false;
        }
        char info[2048] = {};
        if (info_(info, sizeof(info)) == 0) runtime_info_ = info;
        spdlog::info("oneAPI neural provider kernels loaded: {}", runtime_info_);
        loaded_ = true;
        return true;
    }

public:
    std::string RuntimeInfo() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return loaded_ ? runtime_info_ : std::string("kernels not loaded yet");
    }

    int (*abi_)() = nullptr;
    int (*info_)(char*, size_t) = nullptr;
    int (*probe_)(const CyxOneapiDevice*, CyxOneapiBuffer, CyxOneapiBuffer, char*, size_t) = nullptr;
    int (*forward_)(const CyxOneapiDevice*, const CyxOneapiAttentionArgs*, char*, size_t) = nullptr;
    int (*backward_)(const CyxOneapiDevice*, const CyxOneapiAttentionArgs*, char*, size_t) = nullptr;

private:
    std::filesystem::path path_;
    bool installed_ = true;
    mutable std::mutex mutex_;
    bool loaded_ = false;
    std::string failure_;
    BackendFallbackReason reason_ = BackendFallbackReason::BackendInternalError;
    std::string runtime_info_;
};

NeuralOpStatus Fail(BackendFallbackReason reason, std::string detail) {
    NeuralOpStatus status;
    status.reason = reason;
    status.detail = std::move(detail);
    return status;
}

NeuralOpStatus Ok() {
    NeuralOpStatus status;
    status.ok = true;
    status.reason = BackendFallbackReason::BackendInternalError;
    return status;
}

class OneapiSyclProvider final : public INeuralNetworkProvider {
public:
    explicit OneapiSyclProvider(std::filesystem::path library) : library_(std::move(library)) {}

    const char* ProviderId() const override { return kProviderId; }
    DeviceType Platform() const override { return DeviceType::ONEAPI; }

    std::string Version() const override {
        return std::string(kProviderId) + " " + kProviderSemver + " / kernels " + library_.Path().string() + " / " +
               library_.RuntimeInfo();
    }

    NeuralCapability QueryCapability(const NeuralOpRequest& request) const override {
        NeuralCapability capability;
        capability.reason = BackendFallbackReason::OneapiProviderUnsupportedContract;
        if (request.target.platform != DeviceType::ONEAPI) {
            capability.detail = std::string("request targets ") + NeuralDevicePlatformName(request.target.platform) +
                                "; this provider serves oneapi only";
            return capability;
        }
        if (!request.device_resident) {
            capability.detail = "the oneAPI provider runs device-resident requests only";
            return capability;
        }
        if (request.op == NeuralOp::AttentionForward || request.op == NeuralOp::AttentionBackward) {
            capability.detail = attention_contract::Error(request);
            // Padded keys (TOFIX242 2.5h, review amendment): this kernel takes
            // them once it is verified on a oneAPI device; until then
            // ArrayFire's masked path runs them on the same device.
            if (capability.detail.empty() && request.key_lengths) {
                capability.detail =
                    "the oneAPI attention kernel takes no key lengths yet (ArrayFire's masked path runs padded keys)";
            }
            if (!capability.detail.empty()) return capability;
            // ExecuteDevice asks this too, so a declined size never runs here
            if (oneapi_attention_floor::Declines(request, g_attention_floor_scores.load(), capability)) {
                return capability;
            }
        } else if (request.op == NeuralOp::DeviceProbe) {
            if (request.dtype != DataType::Float32 || request.elements == 0) {
                capability.detail = "device_probe needs Float32 and at least one element";
                return capability;
            }
        } else {
            capability.detail = "the oneAPI provider covers device_probe and attention";
            return capability;
        }
        // The registration's verdict; nothing is loaded here
        std::string failure;
        BackendFallbackReason reason = BackendFallbackReason::OneapiProviderUnavailable;
        if (!library_.Ready(failure, reason)) {
            capability.reason = reason;
            capability.detail = failure;
            return capability;
        }
        capability.supported = true;
        capability.reason = BackendFallbackReason::BackendInternalError;
        return capability;
    }

    NeuralResourceEstimate EstimateResources(const NeuralOpRequest&) const override { return {}; }

    // Loads and checks the kernel library, once for the process; false,
    // logged with the reason and what to do, when it cannot be used.
    bool CheckKernels() {
        std::string failure;
        BackendFallbackReason reason = BackendFallbackReason::OneapiProviderUnavailable;
        if (library_.Ensure(failure, &reason)) return true;
        spdlog::warn("oneAPI neural provider not registered (reason={}): {}. {} The kernel library is checked once, "
                     "when the Engine starts.",
                     BackendFallbackReasonName(reason), failure,
                     DescribeNeuralProviderAbsence(reason, DeviceType::ONEAPI).fix);
        return false;
    }

    NeuralOpStatus Execute(const NeuralOpRequest&, NeuralOpBuffers&) override {
        return Fail(BackendFallbackReason::OneapiProviderUnsupportedContract,
                    "the oneAPI provider has no host-copy (v1) path; device-resident requests run through "
                    "ExecuteDevice");
    }

    NeuralOpStatus ExecuteDevice(const NeuralOpRequest& request, NeuralDeviceOpBuffers& buffers) override {
        const NeuralCapability capability = QueryCapability(request);
        if (!capability.supported) return Fail(capability.reason, capability.detail);
        if (buffers.queue.platform != DeviceType::ONEAPI || buffers.queue.oneapi_device_name.empty()) {
            return Fail(BackendFallbackReason::OneapiProviderUnsupportedContract,
                        "device-resident execution needs the ArrayFire oneAPI device identity");
        }
        std::string failure;
        BackendFallbackReason reason = BackendFallbackReason::OneapiProviderUnavailable;
        if (!library_.Ready(failure, reason)) return Fail(reason, failure);
        CyxOneapiDevice device{};
        device.name = buffers.queue.oneapi_device_name.c_str();
        device.platform = buffers.queue.oneapi_platform_name.c_str();
        device.is_gpu = -1;  // match by name; names do not collide across types
        char error[1024] = {};
        const auto buffer = [](const NeuralDeviceBuffer& b) { return CyxOneapiBuffer{b.handle, b.elements}; };
        if (request.op == NeuralOp::DeviceProbe) {
            if (buffers.inputs.size() != 1 || buffers.outputs.size() != 1 ||
                buffers.inputs[0].elements != request.elements || buffers.outputs[0].elements != request.elements) {
                return Fail(BackendFallbackReason::OneapiProviderUnsupportedContract,
                            "device_probe needs one input and one output of request.elements");
            }
            if (library_.probe_(&device, buffer(buffers.inputs[0]), buffer(buffers.outputs[0]), error,
                                sizeof(error)) != 0) {
                return Fail(BackendFallbackReason::OneapiProviderExecutionFailed, error);
            }
            return Ok();
        }
        const bool backward = request.op == NeuralOp::AttentionBackward;
        const bool alibi = request.position_strategy == NeuralPositionStrategy::Alibi;
        const auto& r = request;
        const size_t q_elements = r.head_dim * r.seq * r.batch * r.heads;
        const size_t kv_elements = r.head_dim * r.kv_seq * r.batch * r.kv_heads;
        const size_t rows = r.seq * r.batch * r.heads;
        const auto& in = buffers.inputs;
        const auto& out = buffers.outputs;
        const bool shapes_ok = backward
            ? (in.size() == (alibi ? 7u : 6u) && out.size() == 4 && in[0].elements == q_elements &&
               in[1].elements == kv_elements && in[2].elements == kv_elements && in[3].elements == q_elements &&
               in[4].elements == q_elements && in[5].elements == rows && (!alibi || in[6].elements == r.heads) &&
               out[0].elements == q_elements && out[1].elements == kv_elements && out[2].elements == kv_elements &&
               out[3].elements == rows)
            : (in.size() == (alibi ? 4u : 3u) && out.size() == 2 && in[0].elements == q_elements &&
               in[1].elements == kv_elements && in[2].elements == kv_elements &&
               (!alibi || in[3].elements == r.heads) && out[0].elements == q_elements && out[1].elements == rows);
        if (!shapes_ok) {
            return Fail(BackendFallbackReason::OneapiProviderUnsupportedContract,
                        "attention buffers do not match the request");
        }
        CyxOneapiAttentionArgs args{};
        args.q = buffer(in[0]);
        args.k = buffer(in[1]);
        args.v = buffer(in[2]);
        if (alibi) args.slopes = buffer(in[backward ? 6 : 3]);
        if (backward) {
            args.o = buffer(in[3]);
            args.d_o = buffer(in[4]);
            args.lse = buffer(in[5]);
            args.d_q = buffer(out[0]);
            args.d_k = buffer(out[1]);
            args.d_v = buffer(out[2]);
            args.delta = buffer(out[3]);
        } else {
            args.o = buffer(out[0]);
            args.lse = buffer(out[1]);
        }
        args.batch = static_cast<int>(r.batch);
        args.heads = static_cast<int>(r.heads);
        args.kv_heads = static_cast<int>(r.kv_heads);
        args.seq = static_cast<int>(r.seq);
        args.kv_seq = static_cast<int>(r.kv_seq);
        args.head_dim = static_cast<int>(r.head_dim);
        args.query_offset = static_cast<int>(r.query_offset);
        args.causal = r.causal ? 1 : 0;
        args.window = static_cast<int>(r.sliding_window);
        args.softcap = r.logit_softcap;
        args.scale = r.softmax_scale;
        args.dropout = r.training ? r.attention_dropout : 0.0f;
        args.seed = r.dropout_seed;
        const int status = backward ? library_.backward_(&device, &args, error, sizeof(error))
                                    : library_.forward_(&device, &args, error, sizeof(error));
        if (status != 0) return Fail(BackendFallbackReason::OneapiProviderExecutionFailed, error);
        return Ok();
    }

private:
    mutable KernelLibrary library_;
};

}  // namespace

size_t OneapiProviderAttentionFloorScores() { return g_attention_floor_scores.load(); }

void SetOneapiProviderAttentionFloorForTesting(size_t floor_scores) { g_attention_floor_scores.store(floor_scores); }

BackendFallbackReason CheckOneapiKernelLibraryForTesting(const std::string& path, std::string& detail) {
    KernelLibrary library{std::filesystem::path(path), false};
    BackendFallbackReason reason = BackendFallbackReason::BackendInternalError;
    detail.clear();
    library.Check(detail, reason);
    return reason;
}

// How the process found the kernel library, for the reason a oneAPI device
// has no provider (WhyNoNeuralProviderServes)
provider_absence::ModuleState OneapiKernelLibraryState() {
    if (provider_modules::Locate(kKernelLibrary).empty()) return provider_absence::ModuleState::NotFound;
    return g_kernel_state.load();
}

// The kernel library's module identity (provider_modules::DescribeNeuralProviderModule)
const char* OneapiKernelLibraryFile() { return kKernelLibrary; }

int OneapiKernelLibraryAbi() { return CYXWIZ_ONEAPI_KERNELS_ABI; }

void RegisterOneapiSyclNeuralProvider(NeuralProviderRegistry& registry) {
    // Where the provider modules are looked for: the library search path (the
    // oneAPI GPU pack's runtime folder), then beside the backend
    const std::filesystem::path library = provider_modules::Locate(kKernelLibrary);
    if (library.empty()) {
        spdlog::info("oneAPI neural provider not registered (reason={}): {} is not installed. {}",
                     BackendFallbackReasonName(BackendFallbackReason::ProviderNotInstalled), kKernelLibrary,
                     DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderNotInstalled, DeviceType::ONEAPI).fix);
        return;
    }
    // The kernels load only beside ArrayFire's oneAPI backend (the library
    // must share its SYCL runtime). ArrayFire's unified library loads its
    // backend libraries on its first use; asking which are available makes
    // sure it has, without starting any device.
    try {
        (void)af::getAvailableBackends();
    } catch (...) {
    }
    if (!ArrayFireOneapiLoaded()) {
        spdlog::info("oneAPI neural provider not registered (reason={}): ArrayFire's oneAPI backend is not loaded in "
                     "this process",
                     BackendFallbackReasonName(BackendFallbackReason::OneapiProviderUnavailable));
        return;
    }
    auto provider = std::make_shared<OneapiSyclProvider>(library);
    // Loaded and checked once, now: queries and calls read this verdict. A
    // library that does not load, or is of another version, is not
    // registered: a oneAPI device then has no provider, with the reason
    // (provider_abi_mismatch, oneapi_provider_unavailable), until the Engine
    // is started again.
    if (!provider->CheckKernels()) return;
    spdlog::info("oneAPI neural provider registered: {}", provider->Version());
    registry.Register(std::move(provider));
}

}  // namespace cyxwiz
