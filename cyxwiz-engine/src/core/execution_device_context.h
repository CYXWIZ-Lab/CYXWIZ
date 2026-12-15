#pragma once

#include "algorithms/arrayfire_backend_utils.h"
#include "execution_policy.h"
#include "route_qualification_snapshot.h"
#include "../../../redist/bootstrapper/runtime_mutation_gate.h"

#include <cyxwiz/device.h>
#include <cyxwiz/neural_provider.h>

#include <atomic>
#include <cstdint>
#include <sstream>
#include <string>

#include <arrayfire.h>

namespace cyxwiz {

struct ExecutionRouteQualification {
    bool evidence_available = false;
    bool qualified = false;
    std::string matrix_id;
    std::string message;
};

// Why a Compatibility run is not on the device that was picked
enum class SelectionFallbackCause {
    None,
    DeviceNotFound,        // the saved device is not on this PC now
    ModelUnsupported,      // the run's model cannot run on that device here
    NotVerified,           // no verification of that device on this PC
    VerificationNotValid,  // verified, and the result is a failure or is for another driver or runtime
    DidNotStart,           // verified, and it failed when the run activated it
};

struct ExecutionDeviceContext {
    std::string platform = "arrayfire";
    std::string requested_backend;
    int requested_device_id = 0;
    std::string effective_backend;
    int effective_device_id = 0;
    std::string device_name;
    std::string route_identity;
    std::string physical_fingerprint;
    DeviceIdentityConfidence identity_confidence =
        DeviceIdentityConfidence::Unknown;
    ExecutionRouteQualification requested_qualification;
    ExecutionRouteQualification effective_qualification;
    uint64_t capability_generation = 0;
    ExecutionPolicy execution_policy =
        ExecutionPolicy::Compatibility;
    bool valid = false;
    bool activation_succeeded = false;
    bool execution_validated = false;
    bool selection_fallback_applied = false;
    SelectionFallbackCause selection_fallback_cause = SelectionFallbackCause::None;
    // The picked device's failure in its own words, without stage or code
    std::string selection_fallback_reason;
    std::string preflight_stage = "not_started";
    int preflight_error_code = 0;
    std::string error;

    std::string ExecutionPolicyName() const {
        return cyxwiz::ExecutionPolicyName(execution_policy);
    }

    std::string Describe() const {
        std::ostringstream out;
        out << "platform=" << platform
            << " requested_backend=" << requested_backend
            << " requested_device=" << requested_device_id
            << " effective_backend=" << effective_backend
            << " effective_device=" << effective_device_id
            << " device_name='" << device_name << "'"
            << " route_identity='" << route_identity << "'"
            << " physical_identity='"
            << (physical_fingerprint.empty() ? "unknown"
                                             : physical_fingerprint)
            << "' identity_confidence="
            << DeviceIdentityConfidenceName(identity_confidence)
            << " requested_qualification="
            << (requested_qualification.qualified ? "certified" : "rejected")
            << " requested_verification="
            << RouteQualificationEvidenceLabel(
                   requested_qualification.matrix_id)
            << " effective_qualification="
            << (effective_qualification.qualified ? "certified" : "rejected")
            << " effective_verification="
            << RouteQualificationEvidenceLabel(
                   effective_qualification.matrix_id)
            << " generation=" << capability_generation
            << " execution_policy=" << ExecutionPolicyName()
            << " activation=" << (activation_succeeded ? "ok" : "failed")
            << " execution="
            << (execution_validated ? "validated" : "not_validated")
            << " preflight_stage=" << preflight_stage
            << " selection_fallback="
            << (selection_fallback_applied ? "true" : "false");
        if (preflight_error_code != 0) {
            out << " preflight_error=" << preflight_error_code;
        }
        if (!error.empty()) {
            out << " error='" << error << "'";
        }
        return out.str();
    }
};

inline uint64_t NextExecutionDeviceCapabilityGeneration() {
    static std::atomic<uint64_t> generation{0};
    return generation.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline std::string ArrayFireBackendNameForContext(int backend) {
    switch (backend) {
        case AF_BACKEND_CPU: return "arrayfire_cpu";
        case AF_BACKEND_CUDA: return "arrayfire_cuda";
        case AF_BACKEND_OPENCL: return "arrayfire_opencl";
        case AF_BACKEND_ONEAPI: return "arrayfire_oneapi";
        default: return "arrayfire_unknown";
    }
}

inline DeviceType DeviceTypeForContextBackend(int backend) {
    switch (backend) {
        case AF_BACKEND_CUDA: return DeviceType::CUDA;
        case AF_BACKEND_OPENCL: return DeviceType::OPENCL;
        case AF_BACKEND_ONEAPI: return DeviceType::ONEAPI;
        case AF_BACKEND_CPU:
        default:
            return DeviceType::CPU;
    }
}

inline ExecutionDeviceContext CaptureCurrentExecutionDeviceContext(
    ExecutionPolicy execution_policy) {
    ExecutionDeviceContext context;
    context.execution_policy = execution_policy;
    context.capability_generation = NextExecutionDeviceCapabilityGeneration();

    try {
        const af::Backend backend = af::getActiveBackend();
        const int device_id = af::getDevice();
        context.platform = "arrayfire";
        context.requested_backend =
            ArrayFireBackendNameForContext(static_cast<int>(backend));
        context.requested_device_id = device_id;
        context.effective_backend = context.requested_backend;
        context.effective_device_id = device_id;

        const DeviceInfo info =
            Device(DeviceTypeForContextBackend(static_cast<int>(backend)),
                   device_id)
                .GetInfo();
        context.device_name = info.name;
        context.route_identity =
            context.platform + ":" + context.effective_backend + ":" +
            std::to_string(context.effective_device_id);
        context.physical_fingerprint = info.physical_fingerprint;
        context.identity_confidence = info.identity_confidence;
        context.activation_succeeded = true;
        context.preflight_stage = "capture";
        context.valid = true;
    } catch (af::exception& e) {
        context.valid = false;
        context.platform = "arrayfire";
        context.requested_backend = "query_failed";
        context.effective_backend = "query_failed";
        context.route_identity = "arrayfire:query_failed";
        context.preflight_stage = "effective_state_query";
        context.preflight_error_code = static_cast<int>(e.err());
        const char* error_name = af_err_to_string(e.err());
        context.error = error_name != nullptr ? error_name
                                              : "unknown ArrayFire error";
    }

    return context;
}

// The device a run bound, as a provider target.
inline NeuralDeviceTarget NeuralTargetOfExecutionContext(const ExecutionDeviceContext& context) {
    NeuralDeviceTarget target;
    target.device_id = context.effective_device_id;
    if (context.effective_backend == "arrayfire_cuda") target.platform = DeviceType::CUDA;
    else if (context.effective_backend == "arrayfire_opencl") target.platform = DeviceType::OPENCL;
    else if (context.effective_backend == "arrayfire_oneapi") target.platform = DeviceType::ONEAPI;
    else target.platform = DeviceType::CPU;
    return target;
}

inline const ExecutionDeviceContext*& CurrentExecutionDeviceContextSlot() {
    thread_local const ExecutionDeviceContext* context = nullptr;
    return context;
}

inline const ExecutionDeviceContext* CurrentExecutionDeviceContext() {
    return CurrentExecutionDeviceContextSlot();
}

inline std::atomic<int>& ActiveExecutionDeviceContextCount() {
    static std::atomic<int> active_count{0};
    return active_count;
}

inline bool HasActiveExecutionDeviceContext() {
    return ActiveExecutionDeviceContextCount().load(std::memory_order_acquire) >
           0;
}

class ScopedActiveExecutionDeviceContext {
public:
    ScopedActiveExecutionDeviceContext() {
        ActiveExecutionDeviceContextCount().fetch_add(
            1, std::memory_order_acq_rel);
    }

    ScopedActiveExecutionDeviceContext(
        const ScopedActiveExecutionDeviceContext&) = delete;
    ScopedActiveExecutionDeviceContext& operator=(
        const ScopedActiveExecutionDeviceContext&) = delete;

    ~ScopedActiveExecutionDeviceContext() {
        ActiveExecutionDeviceContextCount().fetch_sub(
            1, std::memory_order_acq_rel);
    }

private:
    runtime::RuntimeExecutionLease runtime_execution_lease_;
};

// Binds a run's device context to this thread, and with it the run's neural
// provider target (ScopedNeuralRunTarget): every provider request of the run
// takes the bound device, and a thread whose ArrayFire state differs from it
// is reported as target_mismatch instead of being served.
class ScopedExecutionDeviceContext {
public:
    explicit ScopedExecutionDeviceContext(const ExecutionDeviceContext& context)
        : previous_(CurrentExecutionDeviceContextSlot()), neural_target_(NeuralTargetOfExecutionContext(context)) {
        CurrentExecutionDeviceContextSlot() = &context;
    }

    ScopedExecutionDeviceContext(const ScopedExecutionDeviceContext&) = delete;
    ScopedExecutionDeviceContext& operator=(
        const ScopedExecutionDeviceContext&) = delete;

    ~ScopedExecutionDeviceContext() {
        CurrentExecutionDeviceContextSlot() = previous_;
    }

private:
    const ExecutionDeviceContext* previous_ = nullptr;
    ScopedNeuralRunTarget neural_target_;
};

} // namespace cyxwiz
