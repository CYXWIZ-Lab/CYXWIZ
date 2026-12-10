#pragma once

// The neural provider modules: libraries of their own that the backend loads
// at run time when they are installed (a GPU pack's runtime folder, or beside
// the backend in a build), so the backend imports none of a provider's
// toolkit. cyxwiz-nvidia-provider (TOFIX178 1.0(c)) and cyxwiz-opencl-provider
// (TOFIX116 S3). One loader for both, driven by a table
// (neural_provider_registry.cpp). Internal to the backend and its modules;
// not part of the plugin SDK.
//
// A module exports, as C functions:
//   int  cyxwiz_<name>_abi()                                  CYXWIZ_NEURAL_PROVIDER_MODULE_ABI
//   void cyxwiz_<name>_register(cyxwiz::NeuralProviderRegistry*)
// and the optional entry points named below. A module with another ABI number,
// or without those two, is not used (provider_abi_mismatch). A module file that
// is there and does not load (a library it needs is missing) is
// provider_load_failed, with the file and the system's words.

#include "neural_provider_absence.h"

#include "cyxwiz/api_export.h"
#include "cyxwiz/device_type.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace cyxwiz {
class NeuralProviderRegistry;
struct NeuralDeviceTarget;
class INeuralNetworkProvider;
}  // namespace cyxwiz

namespace cyxwiz::provider_modules {

enum class Module { Nvidia, Opencl };

// How the one load attempt of the process found the module (made now when
// nothing asked before): the fact the absence reasons are decided from.
provider_absence::ModuleState State(Module module);

// When that attempt found the module's file and the system could not load it
// (State() is LoadFailed): the file and the system's words ("The specified
// module could not be found, error 126"); both empty otherwise.
struct LoadFailure {
    std::filesystem::path file;
    std::string error;
};
LoadFailure LoadFailureOf(Module module);
// The words of provider_load_failed on a device family with the file and the
// system's words (WhyNoNeuralProviderServes gives these for the process's
// own module). Exported for the tests.
CYXWIZ_API NeuralProviderAbsence DescribeLoadFailure(DeviceType platform, const LoadFailure& failure);

// What a device family's provider module is, in this process: the identity
// a check of the provider (Verify) is recorded against. For the NVIDIA and
// OpenCL providers their module; for the oneAPI provider its kernel library
// (cyxwiz-oneapi-kernels), whose provider is in the backend.
struct ModuleIdentity {
    std::string provider_id;  // the provider the module carries (the registry of record's id)
    std::string file_name;    // "cyxwiz-nvidia-provider.dll"
    // The file the process loaded, or found and could not use (LoadFailed,
    // WrongAbi); empty when none was found.
    std::filesystem::path path;
    provider_absence::ModuleState state = provider_absence::ModuleState::NotFound;
    // The module's ABI number as its entry point gave it (0 without one); for
    // the oneAPI kernel library, the number it was loaded with once its
    // provider registered.
    int abi = 0;
    // The registered provider's Version() (provider semver and toolkit);
    // empty when no provider of the module is registered (none found a
    // device, or providers are turned off).
    std::string version;
    // The file's SHA-256, 64 lowercase hex characters, computed once per
    // process at the first call; empty with why in sha256_error when it could
    // not be (no file, or a backend built without OpenSSL).
    std::string sha256;
    std::string sha256_error;
};
// The identity of the provider module of `platform`; no value for a device
// family without one in this build (the CPU, Metal, Vulkan; oneAPI when the
// build has no oneAPI provider). Exported for the tests and for the Verify
// probe; not part of the plugin SDK.
CYXWIZ_API std::optional<ModuleIdentity> DescribeNeuralProviderModule(DeviceType platform);

// Test-only: what the loader makes of the file at `path` as `module`'s file,
// by the rules of the one load attempt (file there and not loadable:
// LoadFailed with the system's words in `error`; loaded: its entry points
// and ABI checked), without registering anything and without changing the
// process's own verdict. The library is released again.
CYXWIZ_API provider_absence::ModuleState CheckProviderModuleFileForTesting(Module module,
                                                                           const std::filesystem::path& path,
                                                                           std::string& error);

// An entry point of the loaded module by name; null when the module is not
// loaded or has no such entry point.
void* Symbol(Module module, const char* name);

// Registers the module's provider (the registry's first use).
void Register(Module module, NeuralProviderRegistry& registry);

// The folder of the backend library.
std::filesystem::path BackendDirectory();

// Where a provider library named `file_name` would be loaded from: on the
// library search path (where a GPU pack's runtime folder is), else beside the
// backend; empty when neither has it. For a library the backend loads by its
// full path (the oneAPI kernel library).
std::filesystem::path Locate(const char* file_name);

// The OpenCL provider's retention floor (owner ruling 2026-09-23): the hidden
// size below which it declines a recurrent layer. The module owns the value;
// the backend's SDK functions read and set it through the module's optional
// entry points, and give this default when the module is not loaded.
inline constexpr size_t kOpenclRetentionFloorHiddenDefault = 16;

// The OpenCL provider's small-network ceiling: the work (rows times the
// weights of the call's networks, opencl_mlp_ceiling.h) above which it
// declines MlpForward and MlpBackward, where it measured slower than
// ArrayFire. Owned by the module, read and set as the retention floor is.
inline constexpr size_t kOpenclMlpCeilingWorkDefault = 5000000;

// The oneAPI provider's attention floor: the score-matrix size (query tokens x
// key tokens) below which it declines attention, 1,024 x 1,024. The provider
// is in the backend (only its kernels are a library of their own), so the
// value lives there (oneapi_sycl_provider.cpp), with no entry point.
inline constexpr size_t kOneapiAttentionFloorScoresDefault = size_t{1024} * 1024;

// The optional entry points' names and types.
inline constexpr const char* kNvidiaDeviceMemory = "cyxwiz_nvidia_provider_device_memory";
using NvidiaDeviceMemoryFn = bool (*)(size_t* free_bytes, size_t* total_bytes);
inline constexpr const char* kOpenclGpuIndex = "cyxwiz_opencl_provider_gpu_index";
// The OpenCL provider's own GPU index for ArrayFire's OpenCL device of
// `target`; false, with why in `why` (a C string), when it has none.
using OpenclGpuIndexFn = bool (*)(const INeuralNetworkProvider* provider, const NeuralDeviceTarget* target,
                                  int* index, char* why, size_t why_size);
inline constexpr const char* kOpenclRetentionFloor = "cyxwiz_opencl_provider_retention_floor";
using OpenclRetentionFloorFn = size_t (*)();
inline constexpr const char* kOpenclSetRetentionFloor = "cyxwiz_opencl_provider_set_retention_floor";
using OpenclSetRetentionFloorFn = void (*)(size_t hidden_floor);
inline constexpr const char* kOpenclMlpCeiling = "cyxwiz_opencl_provider_mlp_ceiling";
using OpenclMlpCeilingFn = size_t (*)();
inline constexpr const char* kOpenclSetMlpCeiling = "cyxwiz_opencl_provider_set_mlp_ceiling";
using OpenclSetMlpCeilingFn = void (*)(size_t ceiling_work);

}  // namespace cyxwiz::provider_modules
