#pragma once

// Why no provider serves a device family: the decision, as a pure function of
// the facts of a process, so every outcome can be tested on any machine. The
// registry gathers the facts (neural_provider_registry.cpp) and
// WhyNoNeuralProviderServes answers with this.

#include "cyxwiz/neural_provider.h"

namespace cyxwiz::provider_absence {

// A provider's module or kernel library, as the process found it.
enum class ModuleState {
    NotFound,    // not on the library path and not beside the backend
    WrongAbi,    // found, with another ABI number or without its entry points
    Present,     // found and usable
    // The file is there and the system could not load it (a library it needs
    // is missing). The provider modules only: the oneAPI kernel library that
    // does not load keeps its own reason, oneapi_provider_unavailable (the
    // oneAPI runtime it needs), decided by the oneAPI provider.
    LoadFailed,
};

struct Facts {
    bool disabled = false;  // CYXWIZ_DISABLE_NEURAL_PROVIDERS, or a test
    // A registered provider of the device family failed its check on the
    // request's device (NeuralProviderRegistry::MarkFailedVerification).
    bool failed_verification = false;
    // CYXWIZ_HAS_*_DNN_PROVIDER: what this build made.
    bool nvidia_built = false;
    bool opencl_built = false;
    bool oneapi_built = false;
    // The provider modules (neural_provider_modules.h), as the one load
    // attempt of the process found them.
    ModuleState nvidia_module = ModuleState::NotFound;
    ModuleState opencl_module = ModuleState::NotFound;
    ModuleState oneapi_kernels = ModuleState::NotFound;
};

inline BackendFallbackReason Reason(DeviceType platform, NeuralOp op, const Facts& facts) {
    using R = BackendFallbackReason;
    if (!NeuralProviderOfferedFor(platform, op)) return R::ProviderNotOffered;
    if (facts.disabled) return R::ProviderDisabled;
    // The provider is there and was left out on this device: its check failed
    if (facts.failed_verification) return R::ProviderFailedVerification;
    switch (platform) {
        // The NVIDIA and OpenCL providers are modules: a module that is found
        // is used whatever this build made, so the build flag decides only
        // when none is found. A module that loaded and registered nothing
        // found no device of its family. A module file that is there and did
        // not load is not "not installed".
        case DeviceType::CUDA:
            if (facts.nvidia_module == ModuleState::LoadFailed) return R::ProviderLoadFailed;
            if (facts.nvidia_module == ModuleState::WrongAbi) return R::ProviderAbiMismatch;
            if (facts.nvidia_module == ModuleState::Present) return R::NvidiaProviderUnavailable;
            return facts.nvidia_built ? R::ProviderNotInstalled : R::ProviderNotBuilt;
        case DeviceType::OPENCL:
            if (facts.opencl_module == ModuleState::LoadFailed) return R::ProviderLoadFailed;
            if (facts.opencl_module == ModuleState::WrongAbi) return R::ProviderAbiMismatch;
            if (facts.opencl_module == ModuleState::Present) return R::OpenclProviderUnavailable;
            return facts.opencl_built ? R::ProviderNotInstalled : R::ProviderNotBuilt;
        case DeviceType::ONEAPI:
            if (!facts.oneapi_built) return R::ProviderNotBuilt;
            if (facts.oneapi_kernels == ModuleState::WrongAbi) return R::ProviderAbiMismatch;
            if (facts.oneapi_kernels == ModuleState::Present) return R::OneapiProviderUnavailable;
            return R::ProviderNotInstalled;
        default:
            return R::ProviderNotOffered;
    }
}

}  // namespace cyxwiz::provider_absence
