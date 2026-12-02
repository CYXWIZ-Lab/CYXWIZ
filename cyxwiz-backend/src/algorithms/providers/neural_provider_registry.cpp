#include "cyxwiz/neural_provider.h"

#include "cyxwiz/gpu_execution_modes.h"
#include "cyxwiz/neural_provider_dispatch.h"
#include "neural_provider_absence.h"
#include "neural_provider_modules.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cyxwiz {

namespace {
std::atomic<bool> g_neural_providers_disabled_for_testing{false};
} // namespace

void SetNeuralProvidersDisabledForTesting(bool disabled) {
    g_neural_providers_disabled_for_testing.store(disabled);
}

bool NeuralProvidersDisabledForTesting() { return g_neural_providers_disabled_for_testing.load(); }

// The provider modules (neural_provider_modules.h): cyxwiz-nvidia-provider
// (TOFIX178 1.0(c)) and cyxwiz-opencl-provider (TOFIX116 S3), each loaded at
// the registry's first use: installed with its GPU pack, or beside the backend
// in a build. Absent, their devices use the portable path.
namespace provider_modules {

namespace {

struct ModuleSpec {
    Module module;
    DeviceType platform;
    const char* word;  // "NVIDIA": "NVIDIA neural provider module ..."
#if defined(_WIN32)
    const wchar_t* file;
#else
    const char* file;
#endif
    const char* abi_symbol;
    const char* register_symbol;
    bool built;        // CYXWIZ_HAS_*_DNN_PROVIDER: this build made the module
    bool route_built;  // the build has the device family's ArrayFire route
};

#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
constexpr bool kNvidiaBuilt = true;
#else
constexpr bool kNvidiaBuilt = false;
#endif
#ifdef CYXWIZ_ENABLE_CUDA
constexpr bool kCudaRoute = true;
#else
constexpr bool kCudaRoute = false;
#endif
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
constexpr bool kOpenclBuilt = true;
#else
constexpr bool kOpenclBuilt = false;
#endif
#ifdef CYXWIZ_ENABLE_OPENCL
constexpr bool kOpenclRoute = true;
#else
constexpr bool kOpenclRoute = false;
#endif

#if defined(_WIN32)
#define CYXWIZ_PROVIDER_MODULE_FILE(stem) L"" stem ".dll"
#else
#define CYXWIZ_PROVIDER_MODULE_FILE(stem) "lib" stem ".so"
#endif

constexpr ModuleSpec kModules[] = {
    {Module::Nvidia, DeviceType::CUDA, "NVIDIA", CYXWIZ_PROVIDER_MODULE_FILE("cyxwiz-nvidia-provider"),
     "cyxwiz_nvidia_provider_abi", "cyxwiz_nvidia_provider_register", kNvidiaBuilt, kCudaRoute},
    {Module::Opencl, DeviceType::OPENCL, "OpenCL", CYXWIZ_PROVIDER_MODULE_FILE("cyxwiz-opencl-provider"),
     "cyxwiz_opencl_provider_abi", "cyxwiz_opencl_provider_register", kOpenclBuilt, kOpenclRoute},
};

#undef CYXWIZ_PROVIDER_MODULE_FILE

const ModuleSpec& Spec(Module module) {
    for (const auto& spec : kModules)
        if (spec.module == module) return spec;
    return kModules[0];
}

struct LoadedModule {
    void* handle = nullptr;
    void (*register_fn)(NeuralProviderRegistry*) = nullptr;
    // What the one load attempt of the process found (the reason a device
    // of the module's family has no provider: WhyNoNeuralProviderServes)
    provider_absence::ModuleState state = provider_absence::ModuleState::NotFound;
};

void* SymbolOf(void* handle, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

std::string FileName(const ModuleSpec& spec) { return std::filesystem::path(spec.file).string(); }

LoadedModule Load(const ModuleSpec& spec) {
    LoadedModule loaded;
    void* handle = nullptr;
    std::string where;
    const std::filesystem::path backend_dir = BackendDirectory();
    const std::filesystem::path beside = backend_dir.empty() ? std::filesystem::path() : backend_dir / spec.file;
    std::error_code ec;
#if defined(_WIN32)
    // The runtime's DLL folders (the GPU packs), then the backend's own.
    handle = LoadLibraryW(spec.file);
    if (!handle && !beside.empty() && std::filesystem::exists(beside, ec))
        handle = LoadLibraryExW(beside.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (handle) {
        wchar_t path[MAX_PATH];
        const DWORD length = GetModuleFileNameW(static_cast<HMODULE>(handle), path, MAX_PATH);
        where = length > 0 && length < MAX_PATH ? std::filesystem::path(path).string() : FileName(spec);
    }
#else
    handle = dlopen(spec.file, RTLD_NOW | RTLD_LOCAL);
    if (!handle && !beside.empty() && std::filesystem::exists(beside, ec))
        handle = dlopen(beside.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle) where = spec.file;
#endif
    if (!handle) {
        // Once per process (this is the one load attempt). Info where the
        // build has the device family's ArrayFire route, so a run there on
        // ArrayFire alone is explained in the log; Debug in a build without
        // it, where the provider could never be used.
        const BackendFallbackReason reason =
            spec.built ? BackendFallbackReason::ProviderNotInstalled : BackendFallbackReason::ProviderNotBuilt;
        if (spec.route_built) {
            spdlog::info("{} neural provider module not found ({}): {} devices run on ArrayFire alone (reason={}). {}",
                         spec.word, FileName(spec), spec.word, BackendFallbackReasonName(reason),
                         DescribeNeuralProviderAbsence(reason, spec.platform).fix);
        } else {
            spdlog::debug("{} neural provider module not found ({}): this build has no {} route (reason={})",
                          spec.word, FileName(spec), NeuralDevicePlatformName(spec.platform),
                          BackendFallbackReasonName(reason));
        }
        return loaded;
    }
    loaded.handle = handle;
    const auto abi = reinterpret_cast<int (*)()>(SymbolOf(handle, spec.abi_symbol));
    const auto register_fn =
        reinterpret_cast<void (*)(NeuralProviderRegistry*)>(SymbolOf(handle, spec.register_symbol));
    if (!abi || !register_fn) {
        loaded.state = provider_absence::ModuleState::WrongAbi;
        spdlog::warn("{} neural provider module {} lacks its entry points; not used (reason={})", spec.word, where,
                     BackendFallbackReasonName(BackendFallbackReason::ProviderAbiMismatch));
        return loaded;
    }
    if (abi() != CYXWIZ_NEURAL_PROVIDER_MODULE_ABI) {
        loaded.state = provider_absence::ModuleState::WrongAbi;
        spdlog::warn("{} neural provider module {} has ABI {}, this Engine needs {}; not used (reason={}). {}",
                     spec.word, where, abi(), CYXWIZ_NEURAL_PROVIDER_MODULE_ABI,
                     BackendFallbackReasonName(BackendFallbackReason::ProviderAbiMismatch),
                     DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderAbiMismatch, spec.platform).fix);
        return loaded;
    }
    // The module stays loaded for the process: its provider lives in the
    // registry until exit.
    loaded.state = provider_absence::ModuleState::Present;
    loaded.register_fn = register_fn;
    spdlog::info("{} neural provider module loaded: {}", spec.word, where);
    return loaded;
}

// The one load attempt of each module in the process, made at its first use.
const LoadedModule& Loaded(Module module) {
    if (module == Module::Nvidia) {
        static const LoadedModule nvidia = Load(Spec(Module::Nvidia));
        return nvidia;
    }
    static const LoadedModule opencl = Load(Spec(Module::Opencl));
    return opencl;
}

}  // namespace

provider_absence::ModuleState State(Module module) { return Loaded(module).state; }

void* Symbol(Module module, const char* name) {
    const LoadedModule& loaded = Loaded(module);
    return loaded.state == provider_absence::ModuleState::Present ? SymbolOf(loaded.handle, name) : nullptr;
}

void Register(Module module, NeuralProviderRegistry& registry) {
    if (const auto& loaded = Loaded(module); loaded.register_fn) loaded.register_fn(&registry);
}

std::filesystem::path BackendDirectory() {
#if defined(_WIN32)
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&BackendDirectory), &self))
        return {};
    wchar_t path[MAX_PATH];
    const DWORD length = GetModuleFileNameW(self, path, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) return {};
    return std::filesystem::path(path).parent_path();
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&BackendDirectory), &info) == 0 || !info.dli_fname) return {};
    return std::filesystem::path(info.dli_fname).parent_path();
#endif
}

std::filesystem::path Locate(const char* file_name) {
    std::error_code ec;
#if defined(_WIN32)
    // The order LoadLibrary searches by name: the Engine's folder, the system
    // folders, then PATH (where the bootstrapper puts the GPU packs' runtime
    // folders).
    const std::wstring name = std::filesystem::path(file_name).wstring();
    wchar_t found[MAX_PATH];
    const DWORD length = SearchPathW(nullptr, name.c_str(), nullptr, MAX_PATH, found, nullptr);
    if (length > 0 && length < MAX_PATH) return std::filesystem::path(found);
#else
#if defined(__APPLE__)
    const char* search = std::getenv("DYLD_LIBRARY_PATH");
#else
    const char* search = std::getenv("LD_LIBRARY_PATH");
#endif
    const std::string folders = search ? search : "";
    for (size_t start = 0; start <= folders.size();) {
        const size_t end = std::min(folders.find(':', start), folders.size());
        const std::filesystem::path folder = folders.substr(start, end - start);
        if (!folder.empty() && std::filesystem::exists(folder / file_name, ec)) return folder / file_name;
        start = end + 1;
    }
#endif
    const std::filesystem::path beside = BackendDirectory();
    if (!beside.empty() && std::filesystem::exists(beside / file_name, ec)) return beside / file_name;
    return {};
}

}  // namespace provider_modules

#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
bool NvidiaProviderDeviceMemoryForTesting(size_t& free_bytes, size_t& total_bytes) {
    free_bytes = total_bytes = 0;
    const auto device_memory = reinterpret_cast<provider_modules::NvidiaDeviceMemoryFn>(
        provider_modules::Symbol(provider_modules::Module::Nvidia, provider_modules::kNvidiaDeviceMemory));
    return device_memory && device_memory(&free_bytes, &total_bytes);
}
#endif
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
// The floor is the OpenCL module's (its policy): read and set there; the
// default when the module is not loaded.
size_t OpenclProviderRetentionFloorHidden() {
    const auto floor = reinterpret_cast<provider_modules::OpenclRetentionFloorFn>(
        provider_modules::Symbol(provider_modules::Module::Opencl, provider_modules::kOpenclRetentionFloor));
    return floor ? floor() : provider_modules::kOpenclRetentionFloorHiddenDefault;
}

void SetOpenclProviderRetentionFloorForTesting(size_t hidden_floor) {
    const auto set_floor = reinterpret_cast<provider_modules::OpenclSetRetentionFloorFn>(
        provider_modules::Symbol(provider_modules::Module::Opencl, provider_modules::kOpenclSetRetentionFloor));
    if (set_floor) set_floor(hidden_floor);
}
#endif
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
// Defined in oneapi_sycl_provider.cpp; registers when the SYCL kernel
// library is installed next to the backend. Tenant #3.
void RegisterOneapiSyclNeuralProvider(NeuralProviderRegistry& registry);
// How the process found the kernel library (oneapi_sycl_provider.cpp).
provider_absence::ModuleState OneapiKernelLibraryState();
#endif

static bool NeuralProvidersDisabledByEnvironment();

// Read from the registry of record (gpu_execution_modes.h): a provider is
// offered where the op's family has a Shipped or Experimental provider entry
// on the device family. A Planned entry is not an offer, and a device family
// without rows (Metal, Vulkan) has none.
bool NeuralProviderOfferedFor(DeviceType platform, NeuralOp op) {
    const auto family = NeuralOpFamily(op);
    const DeclaredComputePath* entry = family ? FindDeclaredComputePath(*family, platform) : nullptr;
    return entry != nullptr && ComputePathRunsOnProvider(*entry);
}

namespace {

const char* PlatformWord(DeviceType platform) {
    switch (platform) {
    case DeviceType::CPU: return "the CPU";
    case DeviceType::CUDA: return "CUDA";
    case DeviceType::OPENCL: return "OpenCL";
    case DeviceType::ONEAPI: return "oneAPI";
    case DeviceType::METAL: return "Metal";
    case DeviceType::VULKAN: return "Vulkan";
    }
    return "this device";
}

// The provider family of a device family, as the user knows it.
const char* ProviderWord(DeviceType platform) {
    switch (platform) {
    case DeviceType::CUDA: return "NVIDIA";
    case DeviceType::OPENCL: return "OpenCL";
    case DeviceType::ONEAPI: return "oneAPI";
    default: return "neural";
    }
}

}  // namespace

NeuralProviderAbsence DescribeNeuralProviderAbsence(BackendFallbackReason reason, DeviceType platform) {
    using R = BackendFallbackReason;
    NeuralProviderAbsence absence;
    absence.reason = reason;
    absence.fixable = true;
    const std::string provider = ProviderWord(platform);
    const bool cuda = platform == DeviceType::CUDA;
    const bool oneapi = platform == DeviceType::ONEAPI;
    switch (reason) {
    case R::ProviderNotBuilt:
        absence.name = provider + " provider not built";
        absence.fix = cuda     ? "This build has no NVIDIA provider: install the CUDA GPU pack, or build with the "
                                 "gpu-dev preset."
                      : oneapi ? "This build has no oneAPI provider: build with the gpu-dev preset and the DPC++ "
                                 "compiler."
                               : "This build has no " + provider + " provider: build with the gpu-dev preset.";
        break;
    case R::ProviderNotInstalled:
        // The NVIDIA and OpenCL providers come with their GPU packs
        absence.name = oneapi ? std::string("oneAPI kernel library not installed") : provider + " provider not installed";
        absence.fix = oneapi ? std::string("Put cyxwiz-oneapi-kernels beside the Engine's backend library (a gpu-dev "
                                           "build makes it), then restart the Engine.")
                             : "Install the " + std::string(cuda ? "CUDA" : provider) + " GPU pack.";
        break;
    case R::ProviderAbiMismatch:
        absence.name = (oneapi ? std::string("oneAPI kernel library") : provider + " provider") +
                       " from another Engine version";
        absence.fix = oneapi ? std::string("Rebuild or reinstall cyxwiz-oneapi-kernels for this Engine version, then "
                                           "restart the Engine.")
                             : "Install the " + std::string(cuda ? "CUDA" : provider) +
                                   " GPU pack of this Engine version.";
        break;
    case R::ProviderDisabled:
        absence.name = "Neural providers turned off";
        absence.fix = "Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them.";
        break;
    case R::NvidiaProviderUnavailable:
        absence.name = "NVIDIA provider found no CUDA device";
        absence.fix = "Check the NVIDIA driver, then start the Engine again.";
        break;
    case R::OpenclProviderUnavailable:
        absence.name = "OpenCL provider found no GPU device";
        absence.fix = "Check the GPU's OpenCL driver, then start the Engine again.";
        break;
    case R::OneapiProviderUnavailable:
        absence.name = "oneAPI provider not available";
        absence.fix = "Check the oneAPI runtime and the GPU driver, then start the Engine again.";
        break;
    case R::TargetMismatch:
        absence.name = "Not on the run's device";
        absence.fix = "ArrayFire runs it where its data is; start the run again, and report it if this repeats.";
        break;
    case R::ProviderLatched:
        absence.name = std::string("Turned off for this run after a provider failure");
        absence.fix = "The next run asks the provider again; under Strict a provider failure stops the run instead.";
        break;
    default:
        absence.reason = R::ProviderNotOffered;
        absence.fixable = false;
        absence.name = std::string("No provider is offered for this on ") + PlatformWord(platform);
        absence.fix = "ArrayFire runs it by design; there is nothing to install.";
        break;
    }
    return absence;
}

NeuralProviderAbsence WhyNoNeuralProviderServes(DeviceType platform, NeuralOp op) {
    provider_absence::Facts facts;
    facts.disabled = g_neural_providers_disabled_for_testing.load() || NeuralProvidersDisabledByEnvironment();
#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
    facts.nvidia_built = true;
#endif
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    facts.opencl_built = true;
#endif
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    facts.oneapi_built = true;
    if (platform == DeviceType::ONEAPI) facts.oneapi_kernels = OneapiKernelLibraryState();
#endif
    // The one load attempt of the process, made here if nothing asked before
    if (platform == DeviceType::CUDA && !facts.disabled)
        facts.nvidia_module = provider_modules::State(provider_modules::Module::Nvidia);
    if (platform == DeviceType::OPENCL && !facts.disabled)
        facts.opencl_module = provider_modules::State(provider_modules::Module::Opencl);
    return DescribeNeuralProviderAbsence(provider_absence::Reason(platform, op, facts), platform);
}

const char* NeuralOpName(NeuralOp op) {
    switch (op) {
    case NeuralOp::RnnForward: return "rnn_forward";
    case NeuralOp::RnnBackward: return "rnn_backward";
    case NeuralOp::LstmForward: return "lstm_forward";
    case NeuralOp::LstmBackward: return "lstm_backward";
    case NeuralOp::GruForward: return "gru_forward";
    case NeuralOp::GruBackward: return "gru_backward";
    case NeuralOp::AttentionForward: return "attention_forward";
    case NeuralOp::AttentionBackward: return "attention_backward";
    case NeuralOp::DeviceProbe: return "device_probe";
    case NeuralOp::Conv2dForward: return "conv2d_forward";
    case NeuralOp::Conv2dBackward: return "conv2d_backward";
    case NeuralOp::MlpForward: return "mlp_forward";
    case NeuralOp::MlpBackward: return "mlp_backward";
    case NeuralOp::AdamStep: return "adam_step";
    case NeuralOp::PpoSample: return "ppo_sample";
    case NeuralOp::PpoLoss: return "ppo_loss";
    case NeuralOp::PpoGae: return "ppo_gae";
    }
    return "unknown_neural_op";
}

const char* NeuralDevicePlatformName(DeviceType platform) {
    switch (platform) {
    case DeviceType::CPU: return "cpu";
    case DeviceType::CUDA: return "cuda";
    case DeviceType::OPENCL: return "opencl";
    case DeviceType::METAL: return "metal";
    case DeviceType::VULKAN: return "vulkan";
    case DeviceType::ONEAPI: return "oneapi";
    }
    return "unknown";
}

namespace {

// The bound target of this thread's run (ScopedNeuralRunTarget)
thread_local bool g_run_target_bound = false;
thread_local NeuralDeviceTarget g_run_target;
std::atomic<bool> g_target_query_failure_logged{false};

}  // namespace

ScopedNeuralRunTarget::ScopedNeuralRunTarget(NeuralDeviceTarget target)
    : had_previous_(g_run_target_bound), previous_(g_run_target) {
    g_run_target_bound = true;
    g_run_target = target;
}

ScopedNeuralRunTarget::~ScopedNeuralRunTarget() {
    g_run_target_bound = had_previous_;
    g_run_target = previous_;
}

bool BoundNeuralRunTarget(NeuralDeviceTarget& target) {
    if (!g_run_target_bound) return false;
    target = g_run_target;
    return true;
}

bool QueryArrayFireNeuralTarget(NeuralDeviceTarget& target, std::string& error) {
    target = NeuralDeviceTarget{};
    try {
        switch (af::getActiveBackend()) {
        case AF_BACKEND_CUDA: target.platform = DeviceType::CUDA; break;
        case AF_BACKEND_OPENCL: target.platform = DeviceType::OPENCL; break;
        case AF_BACKEND_ONEAPI: target.platform = DeviceType::ONEAPI; break;
        default: target.platform = DeviceType::CPU; break;
        }
        target.device_id = af::getDevice();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown ArrayFire error";
    }
    target = NeuralDeviceTarget{};
    return false;
}

NeuralDeviceTarget CaptureCurrentNeuralDeviceTarget() {
    // A run's target is the device it bound, not the thread's ArrayFire
    // state; the dispatch checks that the two agree
    NeuralDeviceTarget target;
    if (BoundNeuralRunTarget(target)) return target;
    std::string error;
    if (QueryArrayFireNeuralTarget(target, error)) return target;
    // Not a placement, and never silent: the CPU target (no provider serves
    // it), and a warning that says why
    if (!g_target_query_failure_logged.exchange(true))
        spdlog::warn("Neural providers: ArrayFire's active device could not be read ({}); no provider is used for "
                     "requests made outside a run until it can (reason={})",
                     error, BackendFallbackReasonName(BackendFallbackReason::TargetMismatch));
    return NeuralDeviceTarget{};
}

struct NeuralProviderRegistry::State {
    mutable std::mutex mutex;
    std::vector<std::shared_ptr<INeuralNetworkProvider>> providers;
};

NeuralProviderRegistry::State& NeuralProviderRegistry::GetState() const {
    static State state;
    return state;
}

NeuralProviderRegistry& NeuralProviderRegistry::Instance() {
    static NeuralProviderRegistry registry;
    static std::once_flag built_ins_registered;
    std::call_once(built_ins_registered, [] {
        provider_modules::Register(provider_modules::Module::Nvidia, registry);
        provider_modules::Register(provider_modules::Module::Opencl, registry);
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
        RegisterOneapiSyclNeuralProvider(registry);
#endif
    });
    return registry;
}

void NeuralProviderRegistry::Register(
    std::shared_ptr<INeuralNetworkProvider> provider) {
    if (!provider) {
        return;
    }
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.providers.push_back(std::move(provider));
}

void NeuralProviderRegistry::UnregisterForTesting(const std::string& provider_id) {
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    std::erase_if(state.providers, [&](const std::shared_ptr<INeuralNetworkProvider>& provider) {
        return provider->ProviderId() == provider_id;
    });
}

// Operator escape hatch: CYXWIZ_DISABLE_NEURAL_PROVIDERS=1 hides every
// provider for the process (portable path everywhere). Read once.
static bool NeuralProvidersDisabledByEnvironment() {
    static const bool disabled = [] {
        const char* value = std::getenv("CYXWIZ_DISABLE_NEURAL_PROVIDERS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return disabled;
}

std::vector<std::shared_ptr<INeuralNetworkProvider>>
NeuralProviderRegistry::List() const {
    if (g_neural_providers_disabled_for_testing.load() ||
        NeuralProvidersDisabledByEnvironment()) {
        return {};
    }
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.providers;
}

std::vector<std::shared_ptr<INeuralNetworkProvider>>
NeuralProviderRegistry::ListServing(const NeuralDeviceTarget& target) const {
    std::vector<std::shared_ptr<INeuralNetworkProvider>> serving;
    for (const auto& provider : List()) {
        if (provider->Platform() == target.platform) {
            serving.push_back(provider);
        }
    }
    return serving;
}

std::shared_ptr<INeuralNetworkProvider>
NeuralProviderRegistry::FindSupporting(
    const NeuralOpRequest& request) const {
    // Device-keyed dispatch: platform filter first, capability second.
    for (const auto& provider : ListServing(request.target)) {
        if (provider->QueryCapability(request).supported) {
            return provider;
        }
    }
    return nullptr;
}

} // namespace cyxwiz
