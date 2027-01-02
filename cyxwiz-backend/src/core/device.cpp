#include "cyxwiz/device.h"
#include "device_enumeration_count.h"
#include "arrayfire_kernel_cache.h"
#include "device_identity.h"
#include "device_probe.h"
#include "../algorithms/arrayfire_matmul.h"
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <set>
#include <tuple>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

const char* DeviceTypeDisplayName(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "CPU";
        case DeviceType::CUDA: return "CUDA";
        case DeviceType::OPENCL: return "OpenCL";
        case DeviceType::ONEAPI: return "oneAPI";
        case DeviceType::METAL: return "Metal";
        case DeviceType::VULKAN: return "Vulkan";
        default: return "Unknown";
    }
}

std::string FallbackDeviceName(DeviceType type, int device_id) {
    return std::string(DeviceTypeDisplayName(type)) + " device " +
           std::to_string(device_id);
}

bool TryGetArrayFireBackend(DeviceType type, af::Backend& backend) {
    switch (type) {
        case DeviceType::CPU:
            backend = AF_BACKEND_CPU;
            return true;
        case DeviceType::CUDA:
            backend = AF_BACKEND_CUDA;
            return true;
        case DeviceType::OPENCL:
            backend = AF_BACKEND_OPENCL;
            return true;
        case DeviceType::ONEAPI:
            backend = AF_BACKEND_ONEAPI;
            return true;
        default:
            return false;
    }
}

bool IsArrayFireBackendBuilt(DeviceType type) {
    switch (type) {
        case DeviceType::CPU:
        case DeviceType::ONEAPI:
            return true;
        case DeviceType::CUDA:
#ifdef CYXWIZ_ENABLE_CUDA
            return true;
#else
            return false;
#endif
        case DeviceType::OPENCL:
#ifdef CYXWIZ_ENABLE_OPENCL
            return true;
#else
            return false;
#endif
        default:
            return false;
    }
}

// ArrayFire loads each backend's library when it starts. A backend whose
// library it could not load (not installed, as CUDA or OpenCL on a CPU-only
// PC, or its devices hidden) is reported here rather than by af::setBackend
// failing: that error carries a stack trace, and building one on Windows
// fetched system .pdb files into a sym/ folder under the working folder (the
// install folder on a fresh CI runner).
bool IsArrayFireBackendLoaded(af::Backend backend) {
    try {
        return (af::getAvailableBackends() & backend) != 0;
    } catch (const af::exception&) {
        return false;
    }
}

DeviceType DeviceTypeFromArrayFireBackend(af::Backend backend) {
    switch (backend) {
        case AF_BACKEND_CUDA: return DeviceType::CUDA;
        case AF_BACKEND_OPENCL: return DeviceType::OPENCL;
        case AF_BACKEND_ONEAPI: return DeviceType::ONEAPI;
        case AF_BACKEND_CPU:
        default:
            return DeviceType::CPU;
    }
}

const char* ArrayFireErrorName(af_err error) {
    const char* name = af_err_to_string(error);
    return name != nullptr ? name : "unknown ArrayFire error";
}

// A failed activation records its error and the backend and device ArrayFire
// still has active.
void RecordActivationFailure(DeviceActivationResult& result, af_err error) {
    result.error_code = static_cast<int>(error);
    result.message = ArrayFireErrorName(error);
    try {
        result.effective_type =
            DeviceTypeFromArrayFireBackend(af::getActiveBackend());
        result.effective_device_id = af::getDevice();
    } catch (const af::exception&) {
        // The failed stage and error remain authoritative.
    }
}

class ScopedArrayFireDeviceState {
public:
    ScopedArrayFireDeviceState() {
        try {
            backend_ = af::getActiveBackend();
            backend_known_ = true;
            device_ = af::getDevice();
            device_known_ = true;
        } catch (const af::exception&) {
            backend_known_ = false;
            device_known_ = false;
        }
    }

    ~ScopedArrayFireDeviceState() {
        if (!restore_ || !backend_known_) return;
        try {
            af::setBackend(backend_);
            if (device_known_) af::setDevice(device_);
        } catch (af::exception& error) {
            spdlog::warn(
                "Temporary ArrayFire device query could not restore backend/device: error={} ({})",
                static_cast<int>(error.err()),
                ArrayFireErrorName(error.err()));
        }
    }

    ScopedArrayFireDeviceState(const ScopedArrayFireDeviceState&) = delete;
    ScopedArrayFireDeviceState& operator=(const ScopedArrayFireDeviceState&) = delete;

    bool Matches(af::Backend backend, int device) const noexcept {
        return backend_known_ && device_known_ && device >= 0 &&
               backend_ == backend && device_ == device;
    }

    void Dismiss() noexcept { restore_ = false; }

private:
    af::Backend backend_ = AF_BACKEND_DEFAULT;
    int device_ = 0;
    bool backend_known_ = false;
    bool device_known_ = false;
    bool restore_ = true;
};

void LogMetadataLimitationOnce(const DeviceInfo& info) {
    if (info.type != DeviceType::ONEAPI ||
        info.metadata_status == DeviceMetadataStatus::Available) {
        return;
    }
    static std::once_flag warning_once;
    std::call_once(warning_once, [&info]() {
        spdlog::warn(
            "oneAPI device {} discovered; detailed device properties are {} "
            "category=device backend=arrayfire_oneapi device_id={} "
            "probe_stage=metadata capability_status={} arrayfire_error={}",
            info.device_id,
            info.metadata_status == DeviceMetadataStatus::Unsupported
                ? "unsupported by the installed ArrayFire oneAPI plugin"
                : "unavailable",
            info.device_id,
            DeviceMetadataStatusName(info.metadata_status),
            info.metadata_error_code);
    });
}

// ArrayFire's oneAPI plugin rejects af::deviceInfo (AF_ERR_NOT_SUPPORTED) but
// still lists its devices in af_info_string: the active one is marked "[N]"
// and formatted "<platform>: <name>, <memory> MB (...)". Same parsing as the
// provider interop (neural_device_interop.cpp).
bool ActiveDeviceIdentityFromInfoString(std::string& name, std::string& platform) {
    char* text = nullptr;
    if (af_info_string(&text, false) != AF_SUCCESS || !text) return false;
    const std::string info(text);
    af_free_host(text);
    size_t start = 0;
    while (start < info.size()) {
        size_t end = info.find('\n', start);
        if (end == std::string::npos) end = info.size();
        const std::string line = info.substr(start, end - start);
        start = end + 1;
        if (line.empty() || line[0] != '[') continue;
        const size_t marker = line.find("] ");
        const size_t colon = line.find(": ", marker == std::string::npos ? 0 : marker);
        const size_t memory = line.rfind(" MB");
        const size_t comma = memory == std::string::npos ? std::string::npos
                                                         : line.rfind(", ", memory);
        if (marker == std::string::npos || colon == std::string::npos ||
            comma == std::string::npos || comma <= colon) {
            return false;
        }
        platform = line.substr(marker + 2, colon - marker - 2);
        name = line.substr(colon + 2, comma - colon - 2);
        return !name.empty();
    }
    return false;
}

DeviceInfo QuerySelectedArrayFireDeviceInfo(DeviceType type, int device_id) {
    DeviceInfo info{};
    info.type = type;
    info.device_id = device_id;
    info.name = FallbackDeviceName(type, device_id);
    info.name_is_fallback = true;
    info.backend_available = true;
    info.device_selectable = true;
    info.identity_confidence = DeviceIdentityConfidence::BackendLocal;
    if (type == DeviceType::CPU) {
        info.kind = DeviceKind::CPU;
    } else if (type == DeviceType::CUDA) {
        info.kind = DeviceKind::GPU;
    }

    char name[256] = {};
    char platform[256] = {};
    char toolkit[256] = {};
    char compute[256] = {};
    try {
        af::deviceInfo(name, platform, toolkit, compute);
        info.name = DeviceDisplayName(name);
        info.name_known = true;
        info.name_is_fallback = false;
        info.metadata_status = DeviceMetadataStatus::Available;
        if (platform[0] != '\0') {
            info.provider = platform;
            info.provider_known = true;
        }
        spdlog::debug("Device info: {}, Platform: {}", name, platform);
    } catch (af::exception& error) {
        info.metadata_error_code = static_cast<int>(error.err());
        info.metadata_status = error.err() == AF_ERR_NOT_SUPPORTED
            ? DeviceMetadataStatus::Unsupported
            : DeviceMetadataStatus::Failed;
        info.metadata_message = error.err() == AF_ERR_NOT_SUPPORTED
            ? "Detailed device properties are unsupported by the installed ArrayFire backend"
            : "Detailed device properties could not be queried";
        LogMetadataLimitationOnce(info);
        std::string reported_name;
        std::string reported_platform;
        if (type == DeviceType::ONEAPI &&
            ActiveDeviceIdentityFromInfoString(reported_name, reported_platform)) {
            info.name = reported_name;
            info.name_known = true;
            info.name_is_fallback = false;
            info.identity_confidence = DeviceIdentityConfidence::ProviderReported;
            if (!reported_platform.empty()) {
                info.provider = reported_platform;
                info.provider_known = true;
            }
            if (reported_name.find("Graphics") != std::string::npos ||
                reported_name.find("GPU") != std::string::npos) {
                info.kind = DeviceKind::GPU;
            } else if (reported_name.find("CPU") != std::string::npos) {
                info.kind = DeviceKind::CPU;
            }
        }
    }

    // The precisions ArrayFire computes in on this device: the same answer the
    // analysis code reads before choosing float64 or float32
    // (algorithms/arrayfire_host_values.h, DeviceHasDouble).
    try {
        info.supports_fp64 = af::isDoubleAvailable(device_id);
        info.supports_fp64_known = true;
    } catch (const af::exception&) {
        info.supports_fp64_known = false;
    }
    try {
        info.supports_fp16 = af::isHalfAvailable(device_id);
        info.supports_fp16_known = true;
    } catch (const af::exception&) {
        info.supports_fp16_known = false;
    }

    detail::EnrichSelectedDeviceIdentity(info);

    return info;
}

class ProductionArrayFireProbeAdapter final
    : public detail::ArrayFireProbeAdapter {
public:
    detail::DeviceProbeStatus SelectBackend(DeviceType type) override {
        af::Backend backend = AF_BACKEND_DEFAULT;
        if (!TryGetArrayFireBackend(type, backend) ||
            !IsArrayFireBackendBuilt(type)) {
            return {false, 0, "ArrayFire backend is not enabled in this build"};
        }
        if (!IsArrayFireBackendLoaded(backend)) {
            return {false, static_cast<int>(AF_ERR_LOAD_LIB), ArrayFireErrorName(AF_ERR_LOAD_LIB)};
        }
        try {
            af::setBackend(backend);
            return {true, 0, {}};
        } catch (af::exception& error) {
            return Failure(error);
        }
    }

    detail::DeviceCountProbeResult GetDeviceCount(DeviceType) override {
        try {
            return {{true, 0, {}}, af::getDeviceCount()};
        } catch (af::exception& error) {
            return {Failure(error), 0};
        }
    }

    detail::DeviceProbeStatus SelectDevice(DeviceType, int device_id) override {
        try {
            af::setDevice(device_id);
            return {true, 0, {}};
        } catch (af::exception& error) {
            return Failure(error);
        }
    }

    DeviceInfo QuerySelectedDeviceMetadata(DeviceType type,
                                           int device_id) override {
        return QuerySelectedArrayFireDeviceInfo(type, device_id);
    }

private:
    static detail::DeviceProbeStatus Failure(af::exception& error) {
        return {false,
                static_cast<int>(error.err()),
                ArrayFireErrorName(error.err())};
    }
};

const char* DeviceProbeStageName(detail::DeviceProbeStage stage) {
    switch (stage) {
        case detail::DeviceProbeStage::BackendSelection:
            return "backend_selection";
        case detail::DeviceProbeStage::Enumeration:
            return "enumeration";
        case detail::DeviceProbeStage::DeviceSelection:
            return "device_selection";
        case detail::DeviceProbeStage::Metadata:
            return "metadata";
        default:
            return "unknown";
    }
}

const char* DeviceProbeFailureCategory(
    const detail::DeviceProbeFailure& failure) {
    switch (static_cast<af_err>(failure.error_code)) {
        case AF_ERR_LOAD_LIB:
        case AF_ERR_LOAD_SYM:
        case AF_ERR_NOT_CONFIGURED:
            return "backend_pack_missing_or_incompatible";
        case AF_ERR_DRIVER:
            return "driver_or_provider_failure";
        case AF_ERR_RUNTIME:
            return "runtime_or_provider_initialization_failure";
        default:
            break;
    }
    if (failure.stage == detail::DeviceProbeStage::Enumeration &&
        failure.error_code == 0) {
        return "no_compatible_device_or_provider";
    }
    return "backend_probe_failure";
}

const char* DeviceProbeFailureRemediation(
    const detail::DeviceProbeFailure& failure) {
    switch (static_cast<af_err>(failure.error_code)) {
        case AF_ERR_LOAD_LIB:
        case AF_ERR_LOAD_SYM:
        case AF_ERR_NOT_CONFIGURED:
            return "Install the matching ArrayFire backend pack and its exact transitive runtime dependencies";
        case AF_ERR_DRIVER:
            return "Install or update the hardware vendor driver/provider";
        case AF_ERR_RUNTIME:
            return "Verify the backend runtime, provider, and hardware driver versions";
        default:
            break;
    }
    if (failure.stage == detail::DeviceProbeStage::Enumeration &&
        failure.error_code == 0) {
        return "Install a compatible provider/driver or select another backend";
    }
    return "Inspect the backend pack, runtime provider, and driver configuration";
}

void LogDeviceProbeFailureOnce(const detail::DeviceProbeFailure& failure) {
    static std::mutex mutex;
    static std::set<std::tuple<int, int, int>> logged_failures;
    const auto key = std::make_tuple(static_cast<int>(failure.type),
                                     static_cast<int>(failure.stage),
                                     failure.error_code);
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!logged_failures.insert(key).second) {
            return;
        }
    }

    spdlog::warn(
        "{} backend unavailable: category={} stage={} device={} error={} ({}) remediation={}",
        DeviceTypeDisplayName(failure.type),
        DeviceProbeFailureCategory(failure),
        DeviceProbeStageName(failure.stage),
        failure.device_id,
        failure.error_code,
        failure.message,
        DeviceProbeFailureRemediation(failure));
}

} // namespace

const char* DeviceMetadataStatusName(DeviceMetadataStatus status) {
    switch (status) {
        case DeviceMetadataStatus::Available: return "available";
        case DeviceMetadataStatus::Unsupported: return "unsupported";
        case DeviceMetadataStatus::Failed: return "failed";
        case DeviceMetadataStatus::NotQueried:
        default:
            return "not_queried";
    }
}

const char* DeviceKindName(DeviceKind kind) {
    switch (kind) {
        case DeviceKind::CPU: return "cpu";
        case DeviceKind::GPU: return "gpu";
        case DeviceKind::Accelerator: return "accelerator";
        case DeviceKind::Unknown:
        default:
            return "unknown";
    }
}

const char* DeviceIdentityConfidenceName(
    DeviceIdentityConfidence confidence) {
    switch (confidence) {
        case DeviceIdentityConfidence::BackendLocal:
            return "backend_local";
        case DeviceIdentityConfidence::ProviderReported:
            return "provider_reported";
        case DeviceIdentityConfidence::StableHardware:
            return "stable_hardware";
        case DeviceIdentityConfidence::Unknown:
        default:
            return "unknown";
    }
}

const char* DeviceActivationStageName(DeviceActivationStage stage) {
    switch (stage) {
        case DeviceActivationStage::BackendSelection:
            return "backend_selection";
        case DeviceActivationStage::DeviceSelection:
            return "device_selection";
        case DeviceActivationStage::ExecutionValidation:
            return "execution_validation";
        case DeviceActivationStage::EffectiveStateQuery:
            return "effective_state_query";
        case DeviceActivationStage::Complete:
            return "complete";
        case DeviceActivationStage::NotStarted:
        default:
            return "not_started";
    }
}

bool IsUncertifiedOneAPITrainingEnabled() {
    const char* value =
        std::getenv("CYXWIZ_ENABLE_UNCERTIFIED_ONEAPI_TRAINING");
    return value != nullptr && std::string(value) == "1";
}

Device::Device(DeviceType type, int device_id)
    : type_(type), device_id_(device_id) {
}

Device::~Device() = default;

DeviceInfo Device::GetInfo() const {
    DeviceInfo info{};
    info.type = type_;
    info.device_id = device_id_;
    info.name = FallbackDeviceName(type_, device_id_);
    info.name_is_fallback = true;

    af::Backend backend = AF_BACKEND_DEFAULT;
    if (TryGetArrayFireBackend(type_, backend) &&
        IsArrayFireBackendBuilt(type_)) {
        if (!IsArrayFireBackendLoaded(backend)) return info;
        ScopedArrayFireDeviceState restore_state;
        // Startup has already selected each OpenCL candidate before asking
        // for metadata. Query it in place, including live native identity and
        // memory information, without setting and restoring the same device.
        if (restore_state.Matches(backend, device_id_)) {
            restore_state.Dismiss();
            return QuerySelectedArrayFireDeviceInfo(type_, device_id_);
        }
        try {
            af::setBackend(backend);
            info.backend_available = true;
            const int count = af::getDeviceCount();
            if (device_id_ < 0 || device_id_ >= count) {
                return info;
            }
            af::setDevice(device_id_);
            info.device_selectable = true;
        } catch (const af::exception&) {
            return info;
        }

        info = QuerySelectedArrayFireDeviceInfo(type_, device_id_);
    } else
    {
        info.backend_available = type_ == DeviceType::CPU;
        info.device_selectable = type_ == DeviceType::CPU;
        if (info.device_selectable) {
            info.kind = DeviceKind::CPU;
            info.shares_host_memory = info.shares_host_memory_known = true;
            info.identity_confidence =
                DeviceIdentityConfidence::BackendLocal;
        }
    }

    return info;
}

DeviceActivationResult Device::ActivateExact(bool validate_execution) const {
    DeviceActivationResult result{};
    result.requested_type = type_;
    result.requested_device_id = device_id_;

    af::Backend backend = AF_BACKEND_DEFAULT;
    if (!TryGetArrayFireBackend(type_, backend) ||
        !IsArrayFireBackendBuilt(type_)) {
        result.stage = DeviceActivationStage::BackendSelection;
        result.message =
            "Requested ArrayFire backend is not enabled in this build";
        return result;
    }
    if (!IsArrayFireBackendLoaded(backend)) {
        result.stage = DeviceActivationStage::BackendSelection;
        RecordActivationFailure(result, AF_ERR_LOAD_LIB);
        return result;
    }
    ScopedArrayFireDeviceState restore_on_failure;

    try {
        result.stage = DeviceActivationStage::BackendSelection;
        af::setBackend(backend);

        result.stage = DeviceActivationStage::DeviceSelection;
        const int count = af::getDeviceCount();
        if (device_id_ < 0 || device_id_ >= count) {
            result.message = "Requested ArrayFire device ID is out of range";
            return result;
        }
        af::setDevice(device_id_);
        detail::ConfigureKernelCache(backend);

        if (validate_execution) {
            result.stage = DeviceActivationStage::ExecutionValidation;
            if (backend == AF_BACKEND_OPENCL || backend == AF_BACKEND_CUDA) {
                // Use a real training operation. CUDA dispatches this small
                // matrix product directly to BLAS without a probe-only JIT
                // kernel. Keep OpenCL's non-vector transpose (not a view).
                const float values[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
                const af::array input(2, 3, values);
                af::array output = backend == AF_BACKEND_CUDA
                                       ? DeviceMatMulNT(input, input)
                                       : af::transpose(input);
                output.eval();
                af::sync(device_id_);
            } else {
                af::array input = af::constant(1.0f, af::dim4(4), f32);
                af::array output = input + 2.0f;
                output.eval();
                af::sync();
            }
            result.execution_validated = true;
        }

        result.stage = DeviceActivationStage::EffectiveStateQuery;
        result.effective_type =
            DeviceTypeFromArrayFireBackend(af::getActiveBackend());
        result.effective_device_id = af::getDevice();
        if (result.effective_type != type_ ||
            result.effective_device_id != device_id_) {
            result.message =
                "ArrayFire effective backend/device differs from the request";
            return result;
        }

        result.stage = DeviceActivationStage::Complete;
        result.success = true;
        result.message = "Requested ArrayFire backend/device activated";
        restore_on_failure.Dismiss();
    } catch (af::exception& error) {
        RecordActivationFailure(result, error.err());
    }

    return result;
}

void Device::SetActive() {
    const auto activation = ActivateExact(false);
    if (activation.success) {
        RecordProcessDevice(type_, device_id_);
        spdlog::info("Switched to {} backend, device {}",
                     DeviceTypeDisplayName(type_), device_id_);
        return;
    }

    spdlog::warn(
        "Failed to switch to requested backend: type={} device={} stage={} error={} ({}); falling back to ArrayFire CPU",
        static_cast<int>(type_),
        device_id_,
        DeviceActivationStageName(activation.stage),
        activation.error_code,
        activation.message);
    const auto cpu_activation =
        Device(DeviceType::CPU, 0).ActivateExact(false);
    if (cpu_activation.success) {
        type_ = DeviceType::CPU;
        device_id_ = 0;
        RecordProcessDevice(type_, device_id_);
    } else {
        spdlog::error(
            "ArrayFire CPU activation failed: stage={} error={} ({})",
            DeviceActivationStageName(cpu_activation.stage),
            cpu_activation.error_code,
            cpu_activation.message);
    }
}

bool Device::IsActive() const {
    const auto* active = GetCurrentDevice();
    return active != nullptr &&
           active->GetType() == type_ &&
           active->GetDeviceId() == device_id_;
}

namespace {
std::atomic<uint64_t> g_device_enumerations{0};
}  // namespace

uint64_t detail::DeviceEnumerationCount() { return g_device_enumerations.load(); }

bool detail::HasSelectableArrayFireDevice(DeviceType type) {
    if (!IsArrayFireBackendBuilt(type)) return false;
    ScopedArrayFireDeviceState restore_state;
    ProductionArrayFireProbeAdapter adapter;
    return ProbeSelectableArrayFireDevice(adapter, type);
}

std::vector<DeviceInfo> Device::GetAvailableDevices() {
    ++g_device_enumerations;
    std::vector<DeviceInfo> devices;

    ScopedArrayFireDeviceState restore_state;
    ProductionArrayFireProbeAdapter adapter;
    std::vector<DeviceType> backend_types = {DeviceType::CPU};
#ifdef CYXWIZ_ENABLE_CUDA
    backend_types.push_back(DeviceType::CUDA);
#endif
    backend_types.push_back(DeviceType::ONEAPI);
#ifdef CYXWIZ_ENABLE_OPENCL
    backend_types.push_back(DeviceType::OPENCL);
#endif
    auto probe = detail::ProbeAvailableArrayFireDevices(adapter, backend_types);
    devices = std::move(probe.devices);
    for (const auto& failure : probe.failures) {
        if (failure.stage == detail::DeviceProbeStage::Metadata) {
            continue;
        }
        LogDeviceProbeFailureOnce(failure);
    }

    spdlog::debug("Total devices found: {}", devices.size());
    return devices;
}

namespace {
std::mutex& ProcessDeviceMutex() {
    static std::mutex mutex;
    return mutex;
}
std::optional<ProcessDeviceSelection>& ProcessDeviceSlot() {
    static std::optional<ProcessDeviceSelection> slot;
    return slot;
}
}  // namespace

std::optional<ProcessDeviceSelection> Device::GetProcessDevice() {
    std::lock_guard<std::mutex> lock(ProcessDeviceMutex());
    return ProcessDeviceSlot();
}

void Device::RecordProcessDevice(DeviceType type, int device_id) {
    std::lock_guard<std::mutex> lock(ProcessDeviceMutex());
    ProcessDeviceSlot() = ProcessDeviceSelection{type, device_id};
}

void Device::ActivateProcessDeviceOnThisThread() {
    if (const auto selected = GetProcessDevice()) {
        Device(selected->type, selected->device_id).ActivateExact(false);
    }
}

Device* Device::GetCurrentDevice() {
    // Query ArrayFire directly. The previous implementation retained a pointer
    // to the Device object passed to SetActive(); GUI callers use temporary
    // Device values, so that pointer became null/dangling as soon as the caller
    // returned even though ArrayFire remained on the selected backend.
    thread_local Device active_device(DeviceType::CPU, 0);
    try {
        switch (af::getActiveBackend()) {
            case AF_BACKEND_CUDA:
                active_device.type_ = DeviceType::CUDA;
                break;
            case AF_BACKEND_OPENCL:
                active_device.type_ = DeviceType::OPENCL;
                break;
            case AF_BACKEND_ONEAPI:
                active_device.type_ = DeviceType::ONEAPI;
                break;
            case AF_BACKEND_CPU:
            default:
                active_device.type_ = DeviceType::CPU;
                break;
        }
        active_device.device_id_ = af::getDevice();
        return &active_device;
    } catch (const af::exception&) {
        return nullptr;
    }
}

} // namespace cyxwiz
