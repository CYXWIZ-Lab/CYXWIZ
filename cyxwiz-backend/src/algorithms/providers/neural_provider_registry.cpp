#include "cyxwiz/neural_provider.h"

#include "cyxwiz/gpu_execution_modes.h"
#include "cyxwiz/neural_provider_dispatch.h"
#include "cyxwiz/utilities.h"
#include "neural_provider_absence.h"
#include "neural_provider_modules.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>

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
    const char* word;         // "NVIDIA": "NVIDIA neural provider module ..."
    const char* provider_id;  // the provider it registers (the registry of record's id)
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
#elif defined(__APPLE__)
#define CYXWIZ_PROVIDER_MODULE_FILE(stem) "lib" stem ".dylib"
#else
#define CYXWIZ_PROVIDER_MODULE_FILE(stem) "lib" stem ".so"
#endif

constexpr ModuleSpec kModules[] = {
    {Module::Nvidia, DeviceType::CUDA, "NVIDIA", compute_path_provider::Nvidia,
     CYXWIZ_PROVIDER_MODULE_FILE("cyxwiz-nvidia-provider"), "cyxwiz_nvidia_provider_abi",
     "cyxwiz_nvidia_provider_register", kNvidiaBuilt, kCudaRoute},
    {Module::Opencl, DeviceType::OPENCL, "OpenCL", compute_path_provider::Opencl,
     CYXWIZ_PROVIDER_MODULE_FILE("cyxwiz-opencl-provider"), "cyxwiz_opencl_provider_abi",
     "cyxwiz_opencl_provider_register", kOpenclBuilt, kOpenclRoute},
};

#undef CYXWIZ_PROVIDER_MODULE_FILE

const ModuleSpec& Spec(Module module) {
    for (const auto& spec : kModules)
        if (spec.module == module) return spec;
    return kModules[0];
}

// The module of a device family; null for a family without one.
const ModuleSpec* SpecServing(DeviceType platform) {
    for (const auto& spec : kModules)
        if (spec.platform == platform) return &spec;
    return nullptr;
}

struct LoadedModule {
    void* handle = nullptr;
    void (*register_fn)(NeuralProviderRegistry*) = nullptr;
    // What the one load attempt of the process found (the reason a device
    // of the module's family has no provider: WhyNoNeuralProviderServes)
    provider_absence::ModuleState state = provider_absence::ModuleState::NotFound;
    // The file loaded, or found and not usable; empty when none was found
    std::filesystem::path path;
    bool entry_points = false;  // both required entry points are there
    int abi = 0;                // what the ABI entry point gave; 0 without one
    std::string load_error;     // LoadFailed: the system's words
};

void* SymbolOf(void* handle, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

std::string FileName(const ModuleSpec& spec) { return std::filesystem::path(spec.file).string(); }

// The system's words for the load that just failed on this thread; `file`
// stands in for the "%1" some Windows messages carry.
std::string LastLoadError(const std::string& file) {
#if defined(_WIN32)
    const DWORD code = GetLastError();
    std::string words = std::system_category().message(static_cast<int>(code));
    if (const size_t insert = words.find("%1"); insert != std::string::npos) words.replace(insert, 2, file);
    while (!words.empty() && (words.back() == '.' || std::isspace(static_cast<unsigned char>(words.back())) != 0))
        words.pop_back();
    return words + ", error " + std::to_string(code);
#else
    (void)file;  // dlerror names the file itself
    const char* error = dlerror();
    return error ? std::string(error) : std::string("unknown error");
#endif
}

// Loads a library: `by_name` searches as the system does (the Engine's folder,
// the system folders, PATH: where the bootstrapper puts the GPU packs' runtime
// folders), else `file` is a full path and the libraries beside it are found
// first. Null, with the system's words in `error`, when it does not load. No
// system dialog is shown for a file that cannot load: the reason says it.
void* OpenLibrary(const std::filesystem::path& file, bool by_name, std::string& error) {
#if defined(_WIN32)
    DWORD previous_mode = 0;
    const bool quiet = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &previous_mode) != 0;
    HMODULE handle = by_name ? LoadLibraryW(file.c_str())
                             : LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!handle) error = LastLoadError(file.filename().string());  // before anything resets the last error
    if (quiet) SetThreadErrorMode(previous_mode, nullptr);
    return handle;
#else
    (void)by_name;  // dlopen searches for a bare name and opens a path as it is
    void* handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) error = LastLoadError(file.filename().string());
    return handle;
#endif
}

void CloseLibrary(void* handle) {
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

// The file a loaded library came from.
std::filesystem::path LoadedPath(void* handle, const ModuleSpec& spec) {
#if defined(_WIN32)
    wchar_t path[MAX_PATH];
    const DWORD length = GetModuleFileNameW(static_cast<HMODULE>(handle), path, MAX_PATH);
    if (length > 0 && length < MAX_PATH) return std::filesystem::path(path);
#else
    Dl_info info{};
    if (void* symbol = SymbolOf(handle, spec.abi_symbol); symbol && dladdr(symbol, &info) != 0 && info.dli_fname)
        return std::filesystem::path(info.dli_fname);
#endif
    const std::filesystem::path found = Locate(FileName(spec).c_str());
    return found.empty() ? std::filesystem::path(spec.file) : found;
}

// What the process makes of the module's file: `handle` the load's result
// (null when it did not load, with the system's words in `load_error`),
// `found` the file on disk (empty when there is none). A file that is there
// and did not load is LoadFailed, not NotFound: the fix is not to install it.
// Logs nothing.
LoadedModule Classify(const ModuleSpec& spec, void* handle, const std::filesystem::path& found,
                      std::string load_error) {
    LoadedModule loaded;
    loaded.path = found;
    if (!handle) {
        if (!found.empty()) {
            loaded.state = provider_absence::ModuleState::LoadFailed;
            loaded.load_error = std::move(load_error);
        }
        return loaded;
    }
    loaded.handle = handle;
    const auto abi = reinterpret_cast<int (*)()>(SymbolOf(handle, spec.abi_symbol));
    const auto register_fn =
        reinterpret_cast<void (*)(NeuralProviderRegistry*)>(SymbolOf(handle, spec.register_symbol));
    loaded.entry_points = abi && register_fn;
    loaded.abi = abi ? abi() : 0;
    if (!loaded.entry_points || loaded.abi != CYXWIZ_NEURAL_PROVIDER_MODULE_ABI) {
        loaded.state = provider_absence::ModuleState::WrongAbi;
        return loaded;
    }
    loaded.state = provider_absence::ModuleState::Present;
    loaded.register_fn = register_fn;
    return loaded;
}

LoadedModule Load(const ModuleSpec& spec) {
    const std::filesystem::path backend_dir = BackendDirectory();
    const std::filesystem::path beside = backend_dir.empty() ? std::filesystem::path() : backend_dir / spec.file;
    std::error_code ec;
    // The runtime's library folders (the GPU packs), then the backend's own
    std::string load_error;
    void* handle = OpenLibrary(spec.file, true, load_error);
    if (!handle && !beside.empty() && std::filesystem::exists(beside, ec)) handle = OpenLibrary(beside, false, load_error);
    // The file: the one loaded, else the one on disk that did not load
    const std::filesystem::path found = handle ? LoadedPath(handle, spec) : Locate(FileName(spec).c_str());
    LoadedModule loaded = Classify(spec, handle, found, std::move(load_error));
    const std::string where = loaded.path.empty() ? FileName(spec) : loaded.path.string();
    // Once per process (this is the one load attempt). A module that is
    // absent or does not load: Info or Warning where the build has the device
    // family's ArrayFire route, so a run there on ArrayFire alone is explained
    // in the log; Debug in a build without it, where the provider could never
    // be used.
    switch (loaded.state) {
    case provider_absence::ModuleState::NotFound: {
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
        break;
    }
    case provider_absence::ModuleState::LoadFailed: {
        const BackendFallbackReason reason = BackendFallbackReason::ProviderLoadFailed;
        if (spec.route_built) {
            spdlog::warn("{} neural provider module {} is installed but did not load ({}): {} devices run on "
                         "ArrayFire alone (reason={}). {}",
                         spec.word, where, loaded.load_error, spec.word, BackendFallbackReasonName(reason),
                         DescribeNeuralProviderAbsence(reason, spec.platform).fix);
        } else {
            spdlog::debug("{} neural provider module {} did not load ({}): this build has no {} route (reason={})",
                          spec.word, where, loaded.load_error, NeuralDevicePlatformName(spec.platform),
                          BackendFallbackReasonName(reason));
        }
        break;
    }
    case provider_absence::ModuleState::WrongAbi:
        if (!loaded.entry_points) {
            spdlog::warn("{} neural provider module {} lacks its entry points; not used (reason={})", spec.word, where,
                         BackendFallbackReasonName(BackendFallbackReason::ProviderAbiMismatch));
        } else {
            spdlog::warn("{} neural provider module {} has ABI {}, this Engine needs {}; not used (reason={}). {}",
                         spec.word, where, loaded.abi, CYXWIZ_NEURAL_PROVIDER_MODULE_ABI,
                         BackendFallbackReasonName(BackendFallbackReason::ProviderAbiMismatch),
                         DescribeNeuralProviderAbsence(BackendFallbackReason::ProviderAbiMismatch, spec.platform).fix);
        }
        break;
    case provider_absence::ModuleState::Present:
        // The module stays loaded for the process: its provider lives in the
        // registry until exit.
        spdlog::info("{} neural provider module loaded: {}", spec.word, where);
        break;
    }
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

LoadFailure LoadFailureOf(Module module) {
    const LoadedModule& loaded = Loaded(module);
    if (loaded.state != provider_absence::ModuleState::LoadFailed) return {};
    return {loaded.path, loaded.load_error};
}

provider_absence::ModuleState CheckProviderModuleFileForTesting(Module module, const std::filesystem::path& path,
                                                                std::string& error) {
    const ModuleSpec& spec = Spec(module);
    std::error_code ec;
    const bool on_disk = std::filesystem::exists(path, ec);
    std::string load_error;
    void* handle = on_disk ? OpenLibrary(path, false, load_error) : nullptr;
    const LoadedModule checked = Classify(spec, handle, on_disk ? path : std::filesystem::path(), std::move(load_error));
    error = checked.load_error;
    if (handle) CloseLibrary(handle);  // nothing was registered from it
    return checked.state;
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
// The floor and the small-network ceiling are the OpenCL module's (its
// policy): read and set there; the defaults when the module is not loaded.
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

size_t OpenclProviderMlpCeilingWork() {
    const auto ceiling = reinterpret_cast<provider_modules::OpenclMlpCeilingFn>(
        provider_modules::Symbol(provider_modules::Module::Opencl, provider_modules::kOpenclMlpCeiling));
    return ceiling ? ceiling() : provider_modules::kOpenclMlpCeilingWorkDefault;
}

void SetOpenclProviderMlpCeilingForTesting(size_t ceiling_work) {
    const auto set_ceiling = reinterpret_cast<provider_modules::OpenclSetMlpCeilingFn>(
        provider_modules::Symbol(provider_modules::Module::Opencl, provider_modules::kOpenclSetMlpCeiling));
    if (set_ceiling) set_ceiling(ceiling_work);
}
#endif
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
// Defined in oneapi_sycl_provider.cpp; registers when the SYCL kernel
// library is installed next to the backend. Tenant #3.
void RegisterOneapiSyclNeuralProvider(NeuralProviderRegistry& registry);
// How the process found the kernel library (oneapi_sycl_provider.cpp).
provider_absence::ModuleState OneapiKernelLibraryState();
// The kernel library's file name, and the ABI number this Engine loads it
// with (oneapi_sycl_provider.cpp): its module identity.
const char* OneapiKernelLibraryFile();
int OneapiKernelLibraryAbi();
#endif

static bool NeuralProvidersDisabledByEnvironment();

namespace {

// How many failed checks are recorded (NeuralProviderRegistry::
// MarkFailedVerification): read without the registry's lock, so the absence
// reason asks the registry only once one is (a mark is made through it, so
// the providers are registered by then).
std::atomic<size_t> g_failed_check_count{0};

// Whether a registered provider of the target's device family failed a
// check on the target's device that covers `op`.
bool RegisteredProviderFailedVerification(const NeuralDeviceTarget& target, NeuralOp op) {
    if (g_failed_check_count.load() == 0) return false;
    const NeuralProviderRegistry& registry = NeuralProviderRegistry::Instance();
    for (const auto& provider : registry.List())
        if (provider->Platform() == target.platform &&
            registry.FailedVerificationFor(provider->ProviderId(), target, op))
            return true;
    return false;
}

}  // namespace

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

// The words of an absence reason; for provider_load_failed with the file and
// the system's words when `failure` has them.
NeuralProviderAbsence DescribeAbsence(BackendFallbackReason reason, DeviceType platform,
                                      const provider_modules::LoadFailure& failure) {
    using R = BackendFallbackReason;
    NeuralProviderAbsence absence;
    absence.reason = reason;
    absence.fixable = true;
    const std::string provider = ProviderWord(platform);
    const bool cuda = platform == DeviceType::CUDA;
    const bool opencl = platform == DeviceType::OPENCL;
    const bool oneapi = platform == DeviceType::ONEAPI;
    switch (reason) {
    case R::ProviderFailedVerification:
        absence.name = provider + " provider failed its check on this device";
        absence.fix = "Preferences > Devices shows what failed and the fix; Verify again there once it is fixed.";
        break;
    case R::ProviderLoadFailed: {
        // The file is there: installing the pack again is not the first fix
        const std::string driver = cuda     ? "the NVIDIA driver"
                                   : opencl ? "the GPU's OpenCL driver"
                                   : oneapi ? "the oneAPI runtime and the GPU driver"
                                            : "the GPU driver";
        const std::string reinstall = cuda     ? "reinstall the CUDA GPU pack"
                                      : opencl ? "reinstall the OpenCL GPU pack"
                                      : oneapi ? "rebuild or reinstall cyxwiz-oneapi-kernels"
                                               : "reinstall the GPU pack";
        absence.name = (oneapi ? std::string("oneAPI kernel library") : provider + " provider") + " did not load";
        const std::string what = failure.file.empty()
                                     ? std::string("Its file is installed but did not load")
                                     : failure.file.string() + " is installed but did not load (" +
                                           (failure.error.empty() ? std::string("no reason given") : failure.error) +
                                           ")";
        absence.fix = what + ": a library it needs may be missing, or the file may be damaged. Check " + driver +
                      " or " + reinstall + ", then start the Engine again.";
        break;
    }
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

}  // namespace

NeuralProviderAbsence DescribeNeuralProviderAbsence(BackendFallbackReason reason, DeviceType platform) {
    return DescribeAbsence(reason, platform, {});
}

NeuralProviderAbsence provider_modules::DescribeLoadFailure(DeviceType platform, const LoadFailure& failure) {
    return DescribeAbsence(BackendFallbackReason::ProviderLoadFailed, platform, failure);
}

NeuralProviderAbsence WhyNoNeuralProviderServes(const NeuralDeviceTarget& target, NeuralOp op) {
    const DeviceType platform = target.platform;
    provider_absence::Facts facts;
    facts.disabled = g_neural_providers_disabled_for_testing.load() || NeuralProvidersDisabledByEnvironment();
    facts.failed_verification = !facts.disabled && RegisteredProviderFailedVerification(target, op);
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
    const BackendFallbackReason reason = provider_absence::Reason(platform, op, facts);
    // A module that did not load: its words name the file and the system's error
    const provider_modules::ModuleSpec* module = provider_modules::SpecServing(platform);
    if (reason == BackendFallbackReason::ProviderLoadFailed && module)
        return provider_modules::DescribeLoadFailure(platform, provider_modules::LoadFailureOf(module->module));
    return DescribeAbsence(reason, platform, {});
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

namespace {

// The providers that failed their check, each on one device
// (MarkFailedVerification). Kept with the registry, under its lock.
struct FailedCheck {
    std::string provider_id;
    NeuralDeviceTarget target;
    std::string detail;
    std::vector<std::string> families;  // GpuOperationFamilyName; empty: every op
};

// Whether a check leaves its provider out for `op`: every op when it names no
// family, and an op of no known family whenever there is a check
bool CheckCovers(const FailedCheck& check, NeuralOp op) {
    if (check.families.empty()) return true;
    const auto family = NeuralOpFamily(op);
    if (!family) return true;
    return std::find(check.families.begin(), check.families.end(), GpuOperationFamilyName(*family)) !=
           check.families.end();
}

FailedCheck* FindFailedCheck(std::vector<FailedCheck>& checks, std::string_view provider_id,
                             const NeuralDeviceTarget& target) {
    for (auto& check : checks)
        if (check.provider_id == provider_id && SameNeuralDeviceTarget(check.target, target)) return &check;
    return nullptr;
}

}  // namespace

struct NeuralProviderRegistry::State {
    mutable std::mutex mutex;
    std::vector<std::shared_ptr<INeuralNetworkProvider>> providers;
    std::vector<FailedCheck> failed_checks;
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
    if (serving.empty() || g_failed_check_count.load() == 0) return serving;
    // A provider that failed its check on this device is left out here only
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    std::erase_if(serving, [&](const std::shared_ptr<INeuralNetworkProvider>& provider) {
        return FindFailedCheck(state.failed_checks, provider->ProviderId(), target) != nullptr;
    });
    return serving;
}

std::vector<std::shared_ptr<INeuralNetworkProvider>>
NeuralProviderRegistry::ListServing(const NeuralDeviceTarget& target, NeuralOp op) const {
    std::vector<std::shared_ptr<INeuralNetworkProvider>> serving;
    for (const auto& provider : List()) {
        if (provider->Platform() == target.platform) {
            serving.push_back(provider);
        }
    }
    if (serving.empty() || g_failed_check_count.load() == 0) return serving;
    // A check left out here only when it covers this op's family
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    std::erase_if(serving, [&](const std::shared_ptr<INeuralNetworkProvider>& provider) {
        const FailedCheck* check = FindFailedCheck(state.failed_checks, provider->ProviderId(), target);
        return check != nullptr && CheckCovers(*check, op);
    });
    return serving;
}

void NeuralProviderRegistry::MarkFailedVerification(const std::string& provider_id, const NeuralDeviceTarget& target,
                                                    const std::string& detail, std::vector<std::string> families) {
    auto& state = GetState();
    std::string covered;
    for (const auto& family : families) covered += (covered.empty() ? "" : ", ") + family;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (FailedCheck* check = FindFailedCheck(state.failed_checks, provider_id, target)) {
            check->detail = detail;
            check->families = std::move(families);
        } else {
            state.failed_checks.push_back({provider_id, target, detail, std::move(families)});
            g_failed_check_count.store(state.failed_checks.size());
        }
    }
    spdlog::warn("Neural provider {} failed its check on {} device {}: {}. It is not used on that device {} "
                 "(reason={}).",
                 provider_id, NeuralDevicePlatformName(target.platform), target.device_id, detail,
                 covered.empty() ? std::string("for any operation") : "for " + covered,
                 BackendFallbackReasonName(BackendFallbackReason::ProviderFailedVerification));
}

void NeuralProviderRegistry::ClearFailedVerification(const std::string& provider_id, const NeuralDeviceTarget& target) {
    auto& state = GetState();
    size_t removed = 0;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        removed = std::erase_if(state.failed_checks, [&](const FailedCheck& check) {
            return check.provider_id == provider_id && SameNeuralDeviceTarget(check.target, target);
        });
        g_failed_check_count.store(state.failed_checks.size());
    }
    if (removed > 0)
        spdlog::info("Neural provider {} is used again on {} device {}", provider_id,
                     NeuralDevicePlatformName(target.platform), target.device_id);
}

bool NeuralProviderRegistry::FailedVerification(const std::string& provider_id, const NeuralDeviceTarget& target,
                                                std::string* detail) const {
    if (g_failed_check_count.load() == 0) return false;
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    const FailedCheck* check = FindFailedCheck(state.failed_checks, provider_id, target);
    if (check && detail) *detail = check->detail;
    return check != nullptr;
}

bool NeuralProviderRegistry::FailedVerificationFor(const std::string& provider_id, const NeuralDeviceTarget& target,
                                                   NeuralOp op) const {
    if (g_failed_check_count.load() == 0) return false;
    auto& state = GetState();
    std::lock_guard<std::mutex> lock(state.mutex);
    const FailedCheck* check = FindFailedCheck(state.failed_checks, provider_id, target);
    return check != nullptr && CheckCovers(*check, op);
}

std::shared_ptr<INeuralNetworkProvider>
NeuralProviderRegistry::FindSupporting(
    const NeuralOpRequest& request) const {
    // Device-keyed dispatch: platform filter first, capability second.
    for (const auto& provider : ListServing(request.target, request.op)) {
        if (provider->QueryCapability(request).supported) {
            return provider;
        }
    }
    return nullptr;
}

namespace provider_modules {

namespace {

// A module file's SHA-256, computed once per process (a module is loaded
// once, so its file does not change under it). The backend's file hash
// (Utilities::HashFile) needs OpenSSL in the build; without it the hash is
// empty and says why.
struct FileHash {
    std::once_flag once;
    std::string sha256;
    std::string error;
};

const FileHash& HashOnce(DeviceType platform, const std::filesystem::path& path) {
    static FileHash cuda;
    static FileHash opencl;
    static FileHash oneapi;
    FileHash& hash = platform == DeviceType::CUDA ? cuda : platform == DeviceType::OPENCL ? opencl : oneapi;
    std::call_once(hash.once, [&] {
        const std::u8string utf8 = path.u8string();
        const HashResult result =
            Utilities::HashFile(std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size()), "sha256");
        if (result.success && result.sha256_hash.size() == 64) {
            hash.sha256 = result.sha256_hash;
        } else {
            hash.error = result.error_message.empty() ? std::string("the SHA-256 could not be computed")
                                                      : result.error_message;
        }
    });
    return hash;
}

}  // namespace

std::optional<ModuleIdentity> DescribeNeuralProviderModule(DeviceType platform) {
    ModuleIdentity identity;
    if (const ModuleSpec* spec = SpecServing(platform)) {
        const LoadedModule& loaded = Loaded(spec->module);
        identity.provider_id = spec->provider_id;
        identity.file_name = FileName(*spec);
        identity.path = loaded.path;
        identity.state = loaded.state;
        identity.abi = loaded.abi;
    } else if (platform == DeviceType::ONEAPI) {
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
        // The provider is in the backend; its kernels are the library of its own
        identity.provider_id = compute_path_provider::Oneapi;
        identity.file_name = OneapiKernelLibraryFile();
        identity.path = Locate(OneapiKernelLibraryFile());
        identity.state = OneapiKernelLibraryState();
#else
        return std::nullopt;
#endif
    } else {
        return std::nullopt;
    }
    for (const auto& provider : NeuralProviderRegistry::Instance().List()) {
        if (provider->Platform() == platform && identity.provider_id == provider->ProviderId()) {
            identity.version = provider->Version();
            break;
        }
    }
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    // Registered only once its kernel library loaded with this Engine's ABI
    if (platform == DeviceType::ONEAPI && !identity.version.empty()) identity.abi = OneapiKernelLibraryAbi();
#endif
    if (!identity.path.empty()) {
        const FileHash& hash = HashOnce(platform, identity.path);
        identity.sha256 = hash.sha256;
        identity.sha256_error = hash.error;
    }
    return identity;
}

}  // namespace provider_modules

} // namespace cyxwiz
