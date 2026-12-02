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
// or without those two, is not used (provider_abi_mismatch).

#include "neural_provider_absence.h"

#include <cstddef>
#include <filesystem>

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

}  // namespace cyxwiz::provider_modules
