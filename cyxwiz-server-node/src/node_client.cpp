#include "auth/account_service.h"
#include "common/server_address.h"
#include "core/jwt_expiry.h"
#include "node_client.h"
#include "core/backend_manager.h"
#include "core/grpc_listen.h"
#include "job_limits.h"
#include "node_group_state.h"
#include <cyxwiz/cyxwiz.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#pragma comment(lib, "iphlpapi.lib")
#elif defined(__APPLE__)
#include <unistd.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#else
// Linux
#include <unistd.h>
#include <sys/sysinfo.h>
#include <sys/types.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#endif

#include "core/execution_device_preferences.h"
#include "core/lent_devices.h"
#include "core/machine_capability.h"
#include "node_data_dir.h"
#include "node_job_route.h"
#include "node_job_timing.h"

// Workaround for MSVC protobuf arena allocation issue
// Force explicit template instantiation to avoid linker errors
namespace google {
namespace protobuf {
// Forward declare to avoid needing full protobuf internals
class Arena;
}
}

namespace cyxwiz {
namespace servernode {

// ============================================================================
// HardwareDetector Implementation
// ============================================================================

namespace {

// Whether this machine is there for others, also while its owner uses the card
bool LendsItself() {
    const auto& limits = JobLimits();
    return limits.takes_jobs && !limits.checking_devices && limits.offline_since == 0 && core::LentProblem().empty() &&
           core::JobProgramProblem().why.empty() && DiskKeepsItOffOffer().empty();
}

const char* const kServerTooOld = "It is older than this node and signs no tickets that the node can check. It has to be updated";

// Whether somebody new can have this machine now. The central server offers no
// node that says no; who has it reserved keeps it.
bool TakesNewJobs() { return LendsItself() && !JobLimits().BusyWithOwnWork(); }

void SayWhetherOffered(protocol::NodeInfo& info, bool leaving) {
    const bool lends = !leaving && LendsItself(), used = JobLimits().BusyWithOwnWork();
    info.set_is_online(lends && !used);
    info.set_not_offered(lends && used ? protocol::NOT_OFFERED_OWNER_USES_IT : protocol::NOT_OFFERED_UNSPECIFIED);
}

}  // namespace

protocol::NodeInfo HardwareDetector::DetectHardwareInfo(const std::string& node_id) {
    protocol::NodeInfo info;

    // Basic identification
    info.set_node_id(node_id);
    const auto& settings = core::BackendManager::Instance().GetConfig();
    info.set_name(settings.node_name);

    auto* version = info.mutable_version();
    // Parse version string (e.g., "0.1.0") or use defaults
    std::string version_str = cyxwiz::GetVersionString();
    int major = 0, minor = 1, patch = 0;
    sscanf(version_str.c_str(), "%d.%d.%d", &major, &minor, &patch);
    version->set_major(major);
    version->set_minor(minor);
    version->set_patch(patch);
    version->set_build(version_str);

    // Hardware
    info.set_cpu_cores(GetCPUCores());
    info.set_ram_total(GetTotalRAM());
    info.set_ram_available(GetAvailableRAM());

    // Detect GPU/compute devices
    // TODO: Fix protobuf arena allocation issue with add_devices()
    // DetectDevices(&info);

    // Network
    info.set_port(core::PortOf(settings.p2p_address));
    info.set_region(settings.region.empty() ? "unknown" : settings.region);

    // Performance: measured training capability (TOFIX118 P3)
    HardwareDetector::FillMeasuredCapability(&info);
    info.set_reputation_score(0.5);  // Start with neutral reputation
    info.set_total_jobs_completed(0);
    info.set_total_compute_hours(0);
    info.set_average_rating(0.0);

    // Staking (not implemented yet)
    info.set_staked_amount(0.0);

    // Status
    SayWhetherOffered(info, false);
    info.set_last_heartbeat(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count()
    );
    info.set_uptime_percentage(0.0);

    // Deployment capabilities
    info.add_supported_formats("ONNX");
    info.add_supported_formats("GGUF");
    info.add_supported_formats("PyTorch");
    info.set_max_model_size(10LL * 1024 * 1024 * 1024);  // 10 GB
    info.add_available_runtimes("onnxruntime");
    info.add_available_runtimes("llama.cpp");
    info.add_available_runtimes("pytorch");

    return info;
}

void HardwareDetector::FillMeasuredCapability(protocol::NodeInfo* info) {
    // Only what the owner lends, and the speed of the path its jobs take
    const auto capability = DetectMachineCapability();
    const auto lent = core::GetLentPaths();
    const auto job_route = NodeJobRoute();
    double score = 0.0;
    for (const auto& entry : capability.routes) {
        const auto& route = entry.route;
        if (lent && std::none_of(lent->begin(), lent->end(), [&](const core::LentPath& path) {
                return path.type == route.type && path.device_id == route.device_id;
            })) {
            continue;
        }
        if (job_route && job_route->type == route.type && job_route->device_id == route.device_id && route.certified &&
            entry.benchmark && entry.benchmark_current && entry.benchmark->ok) {
            score = entry.benchmark->tokens_per_second;
        }
        auto* out = info->add_routes();
        out->set_backend(ExecutionDeviceSelectionBackendName(route.type));
        out->set_device_id(route.device_id);
        out->set_device_name(route.display_name);
        out->set_device_kind(route.device_kind_known ? DeviceKindName(route.device_kind) : "");
        out->set_physical_fingerprint(route.physical_fingerprint);
        out->set_provider(route.provider);
        out->set_driver_version(route.driver_version);
        out->set_runtime_version(route.runtime_version);
        out->set_certified(route.certified);
        out->set_operations_passed(route.pass_count);
        out->set_operation_count(route.operation_count);
        if (entry.benchmark) {
            const auto& measured = *entry.benchmark;
            auto* benchmark = out->mutable_benchmark();
            benchmark->set_benchmark_id(measured.benchmark_id);
            benchmark->set_ok(measured.ok);
            benchmark->set_error(measured.error);
            benchmark->set_current(entry.benchmark_current);
            benchmark->set_tokens_per_second(measured.tokens_per_second);
            benchmark->set_step_ms_median(measured.step_ms_median);
            benchmark->set_step_ms_p90(measured.step_ms_p90);
            benchmark->set_build(measured.build);
            benchmark->set_measured_at(measured.measured_at);
        }
        // Verify's provider checks on the route, as recorded
        for (const auto& path : route.compute_paths) {
            auto* checked = out->add_compute_paths();
            checked->set_family(path.family);
            checked->set_provider_id(path.provider_id);
            checked->set_status(path.status);
            checked->set_module_version(path.module_version);
            checked->set_module_sha256(path.module_sha256);
            checked->set_result(ComputePathEvidenceResultName(path.result));
            checked->set_reason(path.reason);
        }
    }
    FillEnvironmentFingerprint(capability.environment, info->mutable_environment());
    info->set_compute_score(score);
}

int HardwareDetector::GetCPUCores() {
#ifdef _WIN32
    SYSTEM_INFO sysinfo;
    GetSystemInfo(&sysinfo);
    return static_cast<int>(sysinfo.dwNumberOfProcessors);
#else
    return static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
#endif
}

int64_t HardwareDetector::GetTotalRAM() {
#ifdef _WIN32
    MEMORYSTATUSEX memInfo;
    memInfo.dwLength = sizeof(MEMORYSTATUSEX);
    GlobalMemoryStatusEx(&memInfo);
    return static_cast<int64_t>(memInfo.ullTotalPhys);
#elif defined(__APPLE__)
    // macOS: Use sysctl to get total physical memory
    int mib[2] = { CTL_HW, HW_MEMSIZE };
    int64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctl(mib, 2, &memsize, &len, NULL, 0) == 0) {
        return memsize;
    }
    return 0;
#else
    // Linux
    struct sysinfo memInfo;
    sysinfo(&memInfo);
    return static_cast<int64_t>(memInfo.totalram) * memInfo.mem_unit;
#endif
}

int64_t HardwareDetector::GetAvailableRAM() {
#ifdef _WIN32
    MEMORYSTATUSEX memInfo;
    memInfo.dwLength = sizeof(MEMORYSTATUSEX);
    GlobalMemoryStatusEx(&memInfo);
    return static_cast<int64_t>(memInfo.ullAvailPhys);
#elif defined(__APPLE__)
    // macOS: Use vm_statistics to get available memory
    vm_size_t page_size;
    mach_port_t mach_port = mach_host_self();
    vm_statistics64_data_t vm_stats;
    mach_msg_type_number_t count = sizeof(vm_stats) / sizeof(natural_t);

    host_page_size(mach_port, &page_size);

    if (host_statistics64(mach_port, HOST_VM_INFO64,
                         (host_info64_t)&vm_stats, &count) == KERN_SUCCESS) {
        // Available = free + inactive + speculative
        int64_t available = (vm_stats.free_count + vm_stats.inactive_count +
                            vm_stats.speculative_count) * page_size;
        return available;
    }
    return 0;
#else
    // Linux
    struct sysinfo memInfo;
    sysinfo(&memInfo);
    return static_cast<int64_t>(memInfo.freeram) * memInfo.mem_unit;
#endif
}

void HardwareDetector::DetectDevices(protocol::NodeInfo* node_info) {
    // TODO: Fix protobuf arena allocation linker error with add_devices()
    // This function is disabled to avoid arena allocation issues with MSVC 19.50 and protobuf
    // The devices field in NodeInfo uses RepeatedPtrField which triggers internal arena class
    // instantiation (DeviceCapabilitiesA) that cannot be resolved with the current protobuf build
    (void)node_info; // Suppress unused parameter warning

    // Device detection is disabled until we can either:
    // 1. Verify dynamic protobuf DLL exports all required arena symbols
    // 2. Use an older protobuf version without arena optimization
    // 3. Manually construct and copy DeviceCapabilities instead of add_devices()
    spdlog::warn("Device detection disabled due to protobuf arena allocation compatibility issue");

    /* COMMENTED OUT - Triggers DeviceCapabilitiesA arena allocation linker error
    // Get available devices from the backend
    auto devices = cyxwiz::Device::GetAvailableDevices();

    spdlog::info("Detected {} device(s)", devices.size());

    for (const auto& device_info : devices) {
        // Add a new HardwareCapabilities message for each device
        auto* hw_cap = node_info->add_devices();

        // Map cyxwiz::DeviceType to protocol::DeviceType
        switch (device_info.type) {
            case cyxwiz::DeviceType::CPU:
                hw_cap->set_device_type(protocol::DEVICE_CPU);
                break;
            case cyxwiz::DeviceType::CUDA:
                hw_cap->set_device_type(protocol::DEVICE_CUDA);
                break;
            case cyxwiz::DeviceType::OPENCL:
                hw_cap->set_device_type(protocol::DEVICE_OPENCL);
                break;
            case cyxwiz::DeviceType::METAL:
                hw_cap->set_device_type(protocol::DEVICE_METAL);
                break;
            case cyxwiz::DeviceType::VULKAN:
                hw_cap->set_device_type(protocol::DEVICE_VULKAN);
                break;
            default:
                hw_cap->set_device_type(protocol::DEVICE_UNKNOWN);
                break;
        }

        // Set basic device info
        hw_cap->set_device_name(device_info.name);
        hw_cap->set_memory_total(static_cast<int64_t>(device_info.memory_total));
        hw_cap->set_memory_available(static_cast<int64_t>(device_info.memory_available));
        hw_cap->set_compute_units(device_info.compute_units);
        hw_cap->set_supports_fp64(device_info.supports_fp64);
        hw_cap->set_supports_fp16(device_info.supports_fp16);

        // Set extended GPU info (for GPU devices)
        if (device_info.type == cyxwiz::DeviceType::CUDA ||
            device_info.type == cyxwiz::DeviceType::OPENCL) {
            hw_cap->set_gpu_model(device_info.name);
            hw_cap->set_vram_total(static_cast<int64_t>(device_info.memory_total));
            hw_cap->set_vram_available(static_cast<int64_t>(device_info.memory_available));

            // TODO: Extract more detailed GPU info (driver version, CUDA version, PCIe info, compute capability)
            // This would require direct ArrayFire/CUDA API calls for full details
        }

        spdlog::info("  [{}] {} - {:.2f} GB total, {:.2f} GB available",
                     device_info.device_id,
                     device_info.name,
                     device_info.memory_total / (1024.0 * 1024.0 * 1024.0),
                     device_info.memory_available / (1024.0 * 1024.0 * 1024.0));
    }
    */
}

std::vector<std::string> HardwareDetector::GetLocalAddresses() {
    std::vector<std::string> addresses;
    const auto add = [&addresses](const sockaddr* address) {
        char text[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(address)->sin_addr, text, sizeof(text));
        if (std::strncmp(text, "127.", 4) != 0) addresses.push_back(text);
    };
#ifdef _WIN32
    char hostname[256];
    addrinfo hints{}, *found = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    if (gethostname(hostname, sizeof(hostname)) == SOCKET_ERROR || getaddrinfo(hostname, nullptr, &hints, &found) != 0) {
        return addresses;
    }
    for (const auto* entry = found; entry; entry = entry->ai_next) add(entry->ai_addr);
    freeaddrinfo(found);
#else
    ifaddrs* found = nullptr;
    if (getifaddrs(&found) != 0) return addresses;
    for (const auto* entry = found; entry; entry = entry->ifa_next) {
        // Skips the loopback interface, "lo"
        if (entry->ifa_addr && entry->ifa_addr->sa_family == AF_INET && entry->ifa_name[0] != 'l') add(entry->ifa_addr);
    }
    freeifaddrs(found);
#endif
    return addresses;
}

// ============================================================================
// NodeClient Implementation
// ============================================================================

NodeClient::NodeClient(const std::string& central_server_address, const std::string& node_id)
    : central_server_address_(central_server_address)
    , node_id_(node_id)
    , is_registered_(false)
    , heartbeat_interval_seconds_(10)
{
    spdlog::info("NodeClient created for Central Server: {}", central_server_address);

    // Create gRPC channel
    grpc::ChannelArguments arguments;
    // By default gRPC waits up to two minutes between attempts: too long for a
    // node that says it tries again every few seconds
    arguments.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, 10'000);
    channel_ = cyxwiz::protocol::CreateServerChannel(central_server_address, arguments);
    stub_ = protocol::NodeService::NewStub(channel_);
    job_status_stub_ = protocol::JobStatusService::NewStub(channel_);
    reservation_stub_ = protocol::JobReservationService::NewStub(channel_);
}

void NodeClient::AddAuthMetadata(grpc::ClientContext& context) {
    const std::string token = CurrentToken();
    if (!token.empty()) {
        // Add Bearer token to authorization header
        context.AddMetadata("authorization", "Bearer " + token);
        spdlog::debug("Added auth token to gRPC request (token length: {})", token.length());
    } else {
        spdlog::warn("AddAuthMetadata called but auth_token_ is empty!");
    }
}

NodeClient::~NodeClient() {
    StopHeartbeat();
}

void NodeClient::SetAuthToken(const std::string& token) {
    {
        std::lock_guard<std::mutex> lock(token_mutex_);
        TakeToken(token);
    }
    Keep();
    BeatNow();
}

void NodeClient::TakeToken(const std::string& token) {
    auth_token_ = token;
    needs_sign_in_ = false;
    refresh_after_ = 0;
    const auto state = Link().state;
    if (state == core::ServerLink::State::SignInNeeded || state == core::ServerLink::State::NoSignInService) {
        StoreLink(takes_part_ ? core::ServerLink::State::Connecting : core::ServerLink::State::NotJoined);
    }
}

void NodeClient::RememberIn(core::NodeMemoryFile& memory) {
    const auto known = memory.Get();
    if (!known.node_id.empty()) {
        std::lock_guard<std::mutex> lock(node_id_mutex_);
        node_id_ = known.node_id;
    }
    if (!known.sign_in.empty()) {
        SetAuthToken(known.sign_in);
    } else if (!known.signed_out.empty()) {
        std::lock_guard<std::mutex> lock(token_mutex_);
        needs_sign_in_ = true;
        StoreLink(core::ServerLink::State::SignInNeeded, known.signed_out);
    }
    if (!known.ticket_keys.empty()) HearTicketKeys(known.ticket_keys);
    memory_ = &memory;
}

void NodeClient::Keep(const MachineKey* signed_in) {
    if (!memory_) return;
    // Read inside, so that of two threads the last to write has the latest
    memory_->Change([this, signed_in](core::NodeMemory& memory) {
        if (is_registered_) memory.node_id = GetNodeId();
        memory.sign_in = CurrentToken();
        if (const auto account = cyxwiz::JwtSubject(memory.sign_in); signed_in && !signed_in->key.empty()) {
            memory.machine_id = signed_in->id;
            memory.machine_key = signed_in->key;
            memory.machine_account = account;
        } else if (signed_in && memory.machine_account == account) {
            memory.machine_key.clear();
        }
        if (!NeedsSignIn()) memory.signed_out.clear();
    });
}

void NodeClient::Wish(bool takes_part) {
    if (!takes_part) core::EndLentOpen();
    if (!memory_) return;
    memory_->Change([&](core::NodeMemory& memory) {
        memory.takes_part = takes_part;
        if (takes_part) return;
        memory.offline_since = 0;
        for (auto& device : memory.devices) device.not_closed_in = false;  // asked again with the next place
    });
}

void NodeClient::SetLink(core::ServerLink::State state, const std::string& reason, bool too_old) {
    std::lock_guard<std::mutex> lock(token_mutex_);
    if (!needs_sign_in_) StoreLink(state, reason, too_old);
}

void NodeClient::StoreLink(core::ServerLink::State state, const std::string& reason, bool too_old) {
    std::lock_guard<std::mutex> lock(link_mutex_);
    if (link_.state != state) link_.since = static_cast<std::int64_t>(std::time(nullptr));
    link_.state = state;
    link_.reason = reason;
    link_.too_old = too_old;
}

void NodeClient::BeatNow() {
    {
        std::lock_guard<std::mutex> lock(heartbeat_due_mutex_);
        heartbeat_due_now_ = true;
    }
    heartbeat_due_.notify_all();
}

void NodeClient::AskNow(std::chrono::seconds limit) {
    // After failures the channel waits before it dials again, and until then a call
    // fails without having asked anybody
    grpc::experimental::ChannelResetConnectionBackoff(channel_.get());
    channel_->WaitForConnected(std::chrono::system_clock::now() + std::min(limit, std::chrono::seconds(5)));
    std::unique_lock<std::mutex> lock(heartbeat_due_mutex_);
    const auto next = rounds_begun_ + 1;  // one that runs already can have an older answer
    heartbeat_due_now_ = true;
    heartbeat_due_.notify_all();
    heartbeat_due_.wait_for(lock, limit, [&] { return should_stop_heartbeat_ || rounds_done_ >= next; });
}

bool NodeClient::OffersJobs() const {
    return takes_part_ && Link().state == core::ServerLink::State::Connected && TakesNewJobs() && !NodeInGroup();
}

void NodeClient::OfferDevices(const std::vector<DeviceAllocation>& allocations) {
    {
        std::lock_guard<std::mutex> round(round_mutex_);
        if (takes_part_ && is_registered_ && devices_ == allocations) return;
        devices_ = allocations;
        must_register_ = true;
        takes_part_ = true;
        if (!is_registered_) SetLink(core::ServerLink::State::Connecting);
    }
    Wish(true);
    BeatNow();
}

bool NodeClient::TakePart(const std::vector<DeviceAllocation>& allocations, std::string* refusal) {
    bool registered = false;
    const bool signed_in = cyxwiz::JwtExpiry(CurrentToken()) > static_cast<long long>(std::time(nullptr));
    {
        std::lock_guard<std::mutex> round(round_mutex_);
        devices_ = allocations;
        must_register_ = true;
        takes_part_ = true;
        // Without a sign-in that counts, or in a group, the loop does it afterwards
        registered = signed_in && !NodeInGroup() && Register(refusal);
    }
    Keep();
    Wish(true);
    BeatNow();
    return registered;
}

void NodeClient::HearTicketKeys(std::vector<std::string> keys) {
    std::lock_guard<std::mutex> lock(ticket_keys_mutex_);
    if (ticket_keys_ == keys) return;
    if (ticket_keys_ && !keys.empty()) {
        spdlog::info("The central server signs its tickets with another key from now on");
    }
    if (on_ticket_keys_) on_ticket_keys_(keys);
    if (memory_) memory_->Change([&](core::NodeMemory& memory) { memory.ticket_keys = keys; });
    ticket_keys_ = std::move(keys);
}

bool NodeClient::Register(std::string* refusal) {
    // It is tried again and again while the server is away: only what comes of it
    // goes into the log
    const auto& allocations = devices_;

    // Detect basic hardware capabilities (without device detection)
    auto node_info = HardwareDetector::DetectHardwareInfo(GetNodeId());

    const auto addresses = local_addresses_();
    node_info.set_ip_address(addresses.empty() ? "127.0.0.1" : addresses.front());
    // Nobody would get in at a server that signed nothing when this node asked it before
    bool asks_first = false;
    {
        std::lock_guard<std::mutex> lock(ticket_keys_mutex_);
        asks_first = ticket_keys_ && ticket_keys_->empty();
    }
    if (asks_first) SayWhetherOffered(node_info, true);

    // Clear any default devices and add only user-enabled devices from allocations
    node_info.clear_devices();

    // Add device information from allocations
    // Workaround for protobuf arena allocation issue: use mutable_devices()->Add()
    // and copy the message instead of using add_devices() return value
    for (const auto& alloc : allocations) {
        if (!alloc.is_enabled) {
            continue;
        }

        // Create device capability locally to avoid arena allocation issues
        protocol::DeviceCaps device;

        // DeviceAllocation::device_type: 0=CPU, 1=CUDA, 2=OpenCL, 3=Metal
        // (core/lent_devices.h); the protocol has its own values.
        switch (alloc.device_type) {
            case 0: device.set_device_type(protocol::DEVICE_CPU); break;
            case 1: device.set_device_type(protocol::DEVICE_CUDA); break;
            case 2: device.set_device_type(protocol::DEVICE_OPENCL); break;
            case 3: device.set_device_type(protocol::DEVICE_METAL); break;
            default: device.set_device_type(protocol::DEVICE_UNKNOWN); break;
        }

        device.set_device_name(alloc.device_name);
        device.set_memory_total(static_cast<int64_t>(alloc.memory_total));
        // Use allocated VRAM as "available" since that's what the user wants to share
        device.set_memory_available(static_cast<int64_t>(alloc.vram_allocated_mb) * 1024 * 1024);
        device.set_compute_units(alloc.compute_units);

        // For GPU devices, set GPU-specific fields
        if (alloc.device_type >= 1) {
            device.set_gpu_model(alloc.device_name);
            device.set_vram_total(static_cast<int64_t>(alloc.vram_total_mb) * 1024 * 1024);
            device.set_vram_available(static_cast<int64_t>(alloc.vram_allocated_mb) * 1024 * 1024);
        }

        // For CPU devices, store cores in compute_units
        if (alloc.device_type == 0) {
            device.set_compute_units(alloc.cores_allocated);
        }

        // Copy device to repeated field using mutable pointer
        // This approach avoids direct arena allocation that caused linker errors
        *node_info.mutable_devices()->Add() = std::move(device);
    }

    // Create registration request
    protocol::RegisterNodeRequest request;
    *request.mutable_info() = node_info;
    request.set_authentication_token(CurrentToken());  // JWT from user login
    request.set_public_key("");            // TODO: Implement crypto

    // Send registration request
    protocol::RegisterNodeResponse response;
    grpc::ClientContext context;

    // Set timeout
    auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(10);
    context.set_deadline(deadline);

    // Add auth header to gRPC metadata
    const std::string token = CurrentToken();
    AddAuthMetadata(context);

    grpc::Status status = stub_->RegisterNode(&context, request, &response);

    if (status.ok()) {
        if (response.status() == protocol::STATUS_SUCCESS) {
            {
                std::lock_guard<std::mutex> lock(node_id_mutex_);
                node_id_ = response.node_id();
            }
            session_token_ = response.session_token();
            HearTicketKeys({response.ticket_keys().begin(), response.ticket_keys().end()});
            registered_address_ = node_info.ip_address();
            is_registered_ = true;
            if (response.ticket_keys().empty()) {
                if (!asks_first) SendHeartbeat(true);  // it offers this node now
                SetLink(core::ServerLink::State::Refused, kServerTooOld, true);
                if (refusal) *refusal = kServerTooOld;
                return false;
            }
            must_register_ = false;
            SetLink(core::ServerLink::State::Connected);

            spdlog::info("Registered as {} with {} device(s)", GetNodeId(), node_info.devices_size());
            for (const auto& device : node_info.devices()) {
                const auto lent = device.memory_available() / (1024 * 1024);
                spdlog::info("  {}{}", device.device_name(), lent > 0 ? ": " + std::to_string(lent) + " MB lent" : "");
            }
            if (node_info.compute_score() > 0.0) {
                spdlog::info("  Measured: {:.0f} tokens/s", node_info.compute_score());
            } else {
                spdlog::warn("No current training benchmark for the path jobs take; others see no speed for this "
                             "machine (run cyxwiz-node check-devices)");
            }
            return true;
        } else {
            const std::string reason = response.has_error() ? response.error().message() : "Unknown error";
            SetLink(core::ServerLink::State::Refused, reason);
            if (refusal) *refusal = reason;
            return false;
        }
    } else {
        const bool answered = status.error_code() != grpc::StatusCode::UNAVAILABLE &&
                              status.error_code() != grpc::StatusCode::DEADLINE_EXCEEDED;
        if (status.error_code() == grpc::StatusCode::UNAUTHENTICATED) {
            SignInRefused(token, status.error_message());
        } else {
            SetLink(answered ? core::ServerLink::State::Refused : core::ServerLink::State::NotAnswering,
                    status.error_message());
        }
        if (refusal && answered) *refusal = status.error_message();
        return false;
    }
}

void NodeClient::StartHeartbeat(int interval_seconds) {
    std::lock_guard<std::mutex> lock(heartbeat_mutex_);
    if (heartbeat_thread_.joinable()) return;  // running already
    heartbeat_interval_seconds_ = interval_seconds;
    should_stop_heartbeat_ = false;
    reports_over_ = false;
    heartbeat_thread_ = std::thread([this]() { HeartbeatLoop(); });
    report_thread_ = std::thread([this]() { ReportLoop(); });
}

void NodeClient::StopHeartbeat() {
    std::lock_guard<std::mutex> lock(heartbeat_mutex_);
    should_stop_heartbeat_ = true;
    if (!heartbeat_thread_.joinable()) return;
    BeatNow();
    heartbeat_thread_.join();
    {
        // What it still has to say goes out now, unless the server is away
        std::unique_lock<std::mutex> reports(reports_mutex_);
        reports_over_ = true;
        server_answered_ = Link().state == core::ServerLink::State::Connected;
        reports_due_.notify_all();
        reports_due_.wait_for(reports, std::chrono::seconds(5), [this] { return reports_.empty() || !server_answered_; });
        server_answered_ = false;
        if (sending_) sending_->TryCancel();
    }
    report_thread_.join();
    std::lock_guard<std::mutex> round(round_mutex_);
    SayGoodbye();
}

void NodeClient::SayGoodbye() {
    if (is_registered_ && Link().state == core::ServerLink::State::Connected) SendHeartbeat(true);
}

void NodeClient::Disconnect() {
    const bool took_part = takes_part_.exchange(false);  // a round that has not started yet does not
    {
        std::lock_guard<std::mutex> round(round_mutex_);
        SayGoodbye();
        is_registered_ = false;
        reserved_until_ = 0;
        must_register_ = false;
        session_token_.clear();
        SetLink(core::ServerLink::State::NotJoined);
    }
    JobLimits().offline_since = 0;
    Wish(false);
    if (took_part) spdlog::info("This node takes no part any more");
}

bool NodeClient::SignOut() {
    Disconnect();
    {
        std::lock_guard<std::mutex> lock(token_mutex_);
        auth_token_.clear();
        needs_sign_in_ = false;
        StoreLink(core::ServerLink::State::NotJoined);
    }
    Keep();
    spdlog::info("Signed out");
    return !memory_ || memory_->Saved(std::chrono::seconds(3));
}

bool NodeClient::SendHeartbeat(bool leaving) {
    if (!is_registered_) {
        return false;
    }

    protocol::HeartbeatRequest request;
    request.set_node_id(GetNodeId());

    // Add current status
    auto* current_status = request.mutable_current_status();
    current_status->set_node_id(GetNodeId());
    SayWhetherOffered(*current_status, leaving);
    current_status->set_ram_available(HardwareDetector::GetAvailableRAM());
    current_status->set_last_heartbeat(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count()
    );

    // Add active jobs
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (const auto& job_id : active_jobs_) {
            request.add_active_jobs(job_id);
        }
    }

    protocol::HeartbeatResponse response;
    grpc::ClientContext context;

    auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(5);
    context.set_deadline(deadline);
    const std::string token = CurrentToken();
    AddAuthMetadata(context);

    grpc::Status status = stub_->Heartbeat(&context, request, &response);

    if (status.ok() && response.status() == protocol::STATUS_SUCCESS && response.keep_alive()) {
        reserved_until_ = response.reserved_until();
        HearTicketKeys({response.ticket_keys().begin(), response.ticket_keys().end()});
        if (response.ticket_keys().empty()) {
            must_register_ = true;
            SetLink(core::ServerLink::State::Refused, kServerTooOld, true);
            return false;
        }
        std::lock_guard<std::mutex> lock(token_mutex_);
        if (auth_token_ == token) needs_sign_in_ = false;
        if (!needs_sign_in_) StoreLink(core::ServerLink::State::Connected);
        return true;
    }
    switch (status.error_code()) {
        case grpc::StatusCode::UNAUTHENTICATED:
            SignInRefused(token, status.error_message());
            break;
        case grpc::StatusCode::OK:
            SetLink(core::ServerLink::State::Refused,
                    response.has_error() ? response.error().message() : "It does not keep this node.");
            break;
        case grpc::StatusCode::NOT_FOUND:  // it has lost its list of nodes
            must_register_ = true;
            [[fallthrough]];
        case grpc::StatusCode::PERMISSION_DENIED:
        case grpc::StatusCode::INVALID_ARGUMENT:
        case grpc::StatusCode::FAILED_PRECONDITION:
        case grpc::StatusCode::UNIMPLEMENTED:
            SetLink(core::ServerLink::State::Refused, status.error_message());
            break;
        default:  // away, too slow, or in trouble itself: that passes
            SetLink(core::ServerLink::State::NotAnswering, status.error_message());
    }
    return false;
}

void NodeClient::SetActiveJobs(const std::vector<std::string>& job_ids) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    active_jobs_ = job_ids;
}

bool NodeClient::KeepsItsAccount() const {
    const auto link = Link();
    return takes_part_ && !NeedsSignIn() && (link.state != core::ServerLink::State::Refused || link.too_old);
}

bool NodeClient::SignIn(const std::string& token, const MachineKey& machine) {
    const std::string current = CurrentToken();
    // Signed out by the service, the node still knows whose it was
    const std::string account = current.empty() && memory_ ? memory_->Get().machine_account : cyxwiz::JwtSubject(current);
    if (cyxwiz::JwtSubject(token) == account) {
        // The app keeps its own copy; the one this node renewed may last longer.
        if (machine.key.empty() && !NeedsSignIn() && cyxwiz::JwtExpiry(token) <= cyxwiz::JwtExpiry(current)) return true;
    } else {
        if (KeepsItsAccount()) {
            spdlog::warn("Another account signed in; this node stays with the account it is registered under");
            return false;
        }
        if (takes_part_) spdlog::info("Another account signed in; the node leaves the account it could not work for");
        Disconnect();  // also when only the file says that it took part
    }
    {
        std::lock_guard<std::mutex> lock(token_mutex_);
        TakeToken(token);
    }
    Keep(&machine);
    BeatNow();
    spdlog::info("Signed in{}", takes_part_ ? "; the node goes online" : "");
    return true;
}

void NodeClient::SignInRenewed(const std::string& token, const std::string& renewed) {
    {
        std::lock_guard<std::mutex> lock(token_mutex_);
        if (auth_token_ != token) return;
        TakeToken(renewed);
    }
    Keep();
}

void NodeClient::SignInEnded(const std::string& token, const std::string& reason) {
    {
        std::lock_guard<std::mutex> round(round_mutex_);
        if (CurrentToken() != token) return;  // the owner signed in meanwhile
        SayGoodbye();  // the central server still takes it
        std::lock_guard<std::mutex> lock(token_mutex_);
        if (auth_token_ != token) return;
        auth_token_.clear();
        needs_sign_in_ = true;
        StoreLink(core::ServerLink::State::SignInNeeded, reason);
    }
    if (memory_) {
        memory_->Change([&](core::NodeMemory& memory) {
            if (!NeedsSignIn() || HasAuthToken()) return;  // the owner was quicker
            memory.sign_in.clear();
            memory.machine_key.clear();
            memory.machine_account = cyxwiz::JwtSubject(token);
            memory.signed_out = reason;
        });
    }
    spdlog::error("The accounts service ended this node's sign-in ({}). Nobody can reserve this machine until you sign in again.",
                  reason);
}

void NodeClient::SignInRefused(const std::string& token, const std::string& reason) {
    {
        std::lock_guard<std::mutex> lock(token_mutex_);
        // An answer to a token the owner has replaced since, or said already.
        if (auth_token_ != token || needs_sign_in_) return;
        needs_sign_in_ = true;
        StoreLink(core::ServerLink::State::SignInNeeded, reason);
    }
    spdlog::error("The sign-in is no longer valid ({}). Nobody can reserve this machine until you sign in again.",
                  reason.empty() ? "it ran out" : reason);
}

bool NodeClient::RefreshAuthTokenIfDue() {
    const std::string token = CurrentToken();
    if (token.empty()) return false;
    const long long now = static_cast<long long>(std::time(nullptr));
    const long long end = cyxwiz::JwtExpiry(token);
    const long long left = end - now;
    // In the second half of its life, so that a machine that was off for the
    // night still finds a sign-in that counts
    const long long issued = cyxwiz::JwtTime(token, "iat");
    const long long half_life = issued > 0 ? (end - issued) / 2 : 0;
    if (left >= std::max(cyxwiz::kJwtRefreshBeforeSeconds, half_life)) return true;
    const auto known = memory_ ? memory_->Get() : core::NodeMemory{};
    const bool by_key = !known.machine_key.empty() && known.machine_account == cyxwiz::JwtSubject(token);
    if (left <= 0 && !by_key) {
        SignInRefused(token, {});  // the service renews none that ran out
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(token_mutex_);
        if (left > 0 && now < refresh_after_) return true;
    }

    const auto answer = by_key ? auth::RenewByKey(auth_api_url_, known.machine_key) : auth::RenewByToken(auth_api_url_, token);
    if (answer.Done()) {
        SignInRenewed(token, answer.token);
        spdlog::info("Sign-in renewed{}", left > 0 ? " (" + std::to_string(left / 60) + " min were left)" : "; it had run out");
        return true;
    }
    if (answer.Refused()) {
        SignInEnded(token, answer.error);
        return false;
    }
    std::lock_guard<std::mutex> lock(token_mutex_);
    if (auth_token_ != token) return true;
    if (left <= 0) {  // no lost sign-in: the key brings a new one once the service answers
        needs_sign_in_ = false;
        StoreLink(core::ServerLink::State::NoSignInService, answer.error);
        return false;
    }
    spdlog::warn("The sign-in could not be renewed yet; {}: {}", auth_api_url_, answer.error);
    refresh_after_ = now + std::clamp(left / 20, 10LL, 600LL);  // still valid: no hurry
    return true;
}

bool NodeClient::HasMoved() const {
    const auto addresses = local_addresses_();
    // It has several when a VPN or a second network is on: the old one still counts
    // then. Without a network it stays where it was.
    return !addresses.empty() && std::find(addresses.begin(), addresses.end(), registered_address_) == addresses.end();
}

bool NodeClient::Report() {
    if (is_registered_ && HasMoved()) must_register_ = true;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (must_register_ && !Register(nullptr)) return false;
        if (SendHeartbeat()) return true;
        if (!must_register_) return false;
    }
    return false;  // it registers the node and does not know it
}

void NodeClient::HeartbeatLoop() {
    using Link = core::ServerLink::State;
    const std::string server = core::ServerName(central_server_address_);
    const auto interval = std::chrono::seconds(heartbeat_interval_seconds_);
    constexpr std::chrono::seconds kAfterRefusal{60};
    bool online = false;
    core::SaidOnce said;
    const auto begin = [this] {  // heartbeat_due_mutex_
        heartbeat_due_now_ = false;
        ++rounds_begun_;
    };
    {
        std::lock_guard<std::mutex> lock(heartbeat_due_mutex_);
        begin();  // one that was due comes now
    }

    while (!should_stop_heartbeat_) {
        const bool worth_sending = RefreshAuthTokenIfDue();
        bool answered = false;
        if (std::lock_guard<std::mutex> round(round_mutex_); takes_part_ && worth_sending && !NodeInGroup()) {
            answered = Report();
        }
        if (answered) {
            Keep();  // the id, when it registered
            {
                std::lock_guard<std::mutex> lock(reports_mutex_);
                server_answered_ = true;
            }
            reports_due_.notify_all();
        }

        auto pause = interval;
        if (answered) {
            if (!online) spdlog::info("{} answers; this node is online", server);
            online = true;
            said.Over();
        } else {
            online = false;
            const auto link = this->Link();
            const auto now = static_cast<std::int64_t>(std::time(nullptr));
            if (link.state == Link::NotAnswering && !NodeInGroup() && said.Say("away", now)) {
                spdlog::warn("{} does not answer ({}). Trying again every {} seconds", server, link.reason,
                             heartbeat_interval_seconds_);
            } else if (link.state == Link::NoSignInService && said.Say("no sign-in service", now)) {
                spdlog::warn("The sign-in ran out, and {} does not renew it ({}). Trying again every {} seconds",
                             auth_api_url_, link.reason, heartbeat_interval_seconds_);
            } else if (link.state == Link::Refused) {
                if (said.Say(link.reason, now)) spdlog::error("{} refused this node: {}", server, link.reason);
                pause = std::max(interval, kAfterRefusal);
            } else if (link.state == Link::SignInNeeded) {  // that was said already; a new sign-in wakes this
                pause = std::max(interval, kAfterRefusal);
            }
        }

        std::unique_lock<std::mutex> lock(heartbeat_due_mutex_);
        rounds_done_ = rounds_begun_;
        heartbeat_due_.notify_all();  // who waits for this round
        heartbeat_due_.wait_for(lock, pause, [this] { return heartbeat_due_now_; });
        begin();
    }
}

// ============================================================================
// Job Status Reporting Implementation
// ============================================================================

bool NodeClient::UpdateJobStatus(
    const std::string& job_id,
    protocol::StatusCode status,
    double progress,
    const std::map<std::string, double>& metrics,
    int32_t current_epoch,
    const std::string& log_message)
{
    if (!is_registered_) {
        spdlog::error("Cannot report job status: node not registered");
        return false;
    }

    spdlog::debug("Reporting job status for job {} - {:.1f}% complete", job_id, progress * 100.0);

    // Build request
    protocol::UpdateJobStatusRequest request;
    request.set_node_id(GetNodeId());
    request.set_job_id(job_id);
    request.set_status(status);
    request.set_progress(progress);
    request.set_current_epoch(current_epoch);
    request.set_log_message(log_message);

    // Add metrics
    auto* metrics_map = request.mutable_metrics();
    for (const auto& [key, value] : metrics) {
        (*metrics_map)[key] = value;
    }

    // Send request
    protocol::UpdateJobStatusResponse response;
    grpc::ClientContext context;

    auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(10);
    context.set_deadline(deadline);
    AddAuthMetadata(context);

    grpc::Status grpc_status = job_status_stub_->UpdateJobStatus(&context, request, &response);

    if (grpc_status.ok()) {
        if (response.status() == protocol::STATUS_SUCCESS) {
            spdlog::debug("Job status update successful");
            if (!response.should_continue()) {
                spdlog::warn("Central Server requested job cancellation");
            }
            return response.should_continue();
        } else {
            spdlog::error("Job status update failed: {}",
                         response.has_error() ? response.error().message() : "Unknown error");
            return false;
        }
    } else {
        spdlog::error("gRPC error during job status update: {} (code: {})",
                     grpc_status.error_message(), static_cast<int>(grpc_status.error_code()));
        return false;
    }
}

bool NodeClient::ReportJobResult(
    const std::string& job_id,
    protocol::StatusCode final_status,
    const std::map<std::string, double>& final_metrics,
    const std::string& model_weights_uri,
    const std::string& model_weights_hash,
    int64_t model_size,
    int64_t total_compute_time_ms,
    const std::string& error_message,
    const protocol::JobTiming* timing,
    const protocol::EnvironmentFingerprint* environment)
{
    if (!is_registered_) {
        spdlog::error("Cannot report job result: node not registered");
        return false;
    }

    spdlog::info("Reporting final result for job {} - status: {}",
                 job_id,
                 final_status == protocol::STATUS_SUCCESS ? "SUCCESS" : "FAILED");

    // Build request
    protocol::ReportJobResultRequest request;
    request.set_node_id(GetNodeId());
    request.set_job_id(job_id);
    request.set_final_status(final_status);
    request.set_model_weights_uri(model_weights_uri);
    request.set_model_weights_hash(model_weights_hash);
    request.set_model_size(model_size);
    request.set_total_compute_time(total_compute_time_ms);
    request.set_error_message(error_message);
    if (timing) *request.mutable_timing() = *timing;
    if (environment) *request.mutable_environment() = *environment;

    // Add final metrics
    auto* metrics_map = request.mutable_final_metrics();
    for (const auto& [key, value] : final_metrics) {
        (*metrics_map)[key] = value;
    }

    // Send request
    protocol::ReportJobResultResponse response;
    grpc::ClientContext context;

    auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(30);
    context.set_deadline(deadline);
    AddAuthMetadata(context);

    grpc::Status grpc_status = job_status_stub_->ReportJobResult(&context, request, &response);

    if (grpc_status.ok()) {
        if (response.status() == protocol::STATUS_SUCCESS) {
            spdlog::info("Job result reported successfully");
            return true;
        } else {
            spdlog::error("Job result reporting failed: {}",
                         response.has_error() ? response.error().message() : "Unknown error");
            return false;
        }
    } else {
        spdlog::error("gRPC error during job result reporting: {} (code: {})",
                     grpc_status.error_message(), static_cast<int>(grpc_status.error_code()));
        return false;
    }
}

// ============================================================================
// Reservation-Based Payment System Implementation
// ============================================================================

namespace {

// The central server forgets a reservation this long after its end
constexpr std::int64_t kReservationKnownSeconds = 24 * 3600;

}  // namespace

void NodeClient::ReportJobEnd(protocol::ReportJobCompleteFromNodeRequest report, std::int64_t reservation_ends) {
    KeepReport({std::move(report), reservation_ends + kReservationKnownSeconds});
}

void NodeClient::ReportReservationEnd(protocol::ReportReservationEndFromNodeRequest report, std::int64_t reservation_ends) {
    KeepReport({std::move(report), reservation_ends + kReservationKnownSeconds});
}

void NodeClient::KeepReport(EndReport report) {
    {
        std::lock_guard<std::mutex> lock(reports_mutex_);
        reports_.push_back(std::move(report));
        server_answered_ = false;  // it can be away since the last heartbeat
    }
    BeatNow();
}

void NodeClient::ReportLoop() {
    std::unique_lock<std::mutex> lock(reports_mutex_);
    while (true) {
        reports_due_.wait(lock, [this] { return reports_over_ || (server_answered_ && !reports_.empty()); });
        while (server_answered_ && !reports_.empty()) {
            grpc::ClientContext context;
            sending_ = &context;
            EndReport next = reports_.front();
            lock.unlock();
            const bool done = Send(std::move(next), context);
            lock.lock();
            sending_ = nullptr;
            if (done) {
                reports_.pop_front();
            } else {
                server_answered_ = false;  // again after the next heartbeat
            }
        }
        reports_due_.notify_all();  // StopHeartbeat waits for the last
        if (reports_over_) {
            if (!reports_.empty()) {
                spdlog::warn("The node ends, and the central server has not heard of the end of {} jobs or reservations",
                             reports_.size());
            }
            return;
        }
    }
}

bool NodeClient::Send(EndReport report, grpc::ClientContext& context) {
    auto* job = std::get_if<protocol::ReportJobCompleteFromNodeRequest>(&report.request);
    auto* reservation = std::get_if<protocol::ReportReservationEndFromNodeRequest>(&report.request);
    const std::string what = job ? "job " + job->job_id() : "reservation " + reservation->reservation_id();
    if (std::time(nullptr) > report.until) {
        spdlog::warn("The central server was away for so long that it no longer knows {}; its end is not reported", what);
        return true;
    }
    if (!is_registered_ || channel_->GetState(true) != GRPC_CHANNEL_READY) return false;

    AddAuthMetadata(context);
    // Longer for the reservation: the server pays for it before it answers
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(job ? 30 : 60));
    grpc::Status status;
    bool taken = false;
    std::string refusal;
    const auto read = [&](const auto& response) {
        taken = status.ok() && response.status() == protocol::STATUS_SUCCESS;
        refusal = !status.ok() ? status.error_message() : response.has_error() ? response.error().message() : "no reason given";
    };
    if (job) {
        job->set_node_id(GetNodeId());
        protocol::ReportJobCompleteFromNodeResponse response;
        status = reservation_stub_->ReportJobCompleteFromNode(&context, *job, &response);
        read(response);
        if (taken) {
            spdlog::info("The central server knows how {} ended ({}); this node's score is {:.1f} ({:+.1f})", what,
                         protocol::JobEnd_Name(job->end()), response.new_reputation(), response.reputation_change());
        }
    } else {
        reservation->set_node_id(GetNodeId());
        protocol::ReportReservationEndFromNodeResponse response;
        status = reservation_stub_->ReportReservationEndFromNode(&context, *reservation, &response);
        read(response);
        if (taken) {
            spdlog::info("The central server knows that {} is over; {}", what,
                         response.payment_released() ? "its payment is released" : "its payment waits for the Engine");
            if (!TakesNewJobs()) BeatNow();  // the server offers this node again now, and must not
        }
    }
    if (taken) return true;

    switch (status.error_code()) {
        case grpc::StatusCode::UNAUTHENTICATED:     // the sign-in is renewed, or the owner signs in again
        case grpc::StatusCode::RESOURCE_EXHAUSTED:  // too many calls at once
            return false;
        case grpc::StatusCode::UNAVAILABLE:
        case grpc::StatusCode::DEADLINE_EXCEEDED:
        case grpc::StatusCode::CANCELLED:
        case grpc::StatusCode::INTERNAL:
        case grpc::StatusCode::UNKNOWN:
            spdlog::warn("The central server gave no answer to the end of {} ({}). It can have counted it, so it is not "
                         "sent again", what, refusal);
            return true;
        default:  // of a reservation, as a rule: it was extended, and its Engine was away with the news
            spdlog::warn("The central server did not take the end of {}: {}", what, refusal);
            return true;
    }
}

} // namespace servernode
} // namespace cyxwiz
