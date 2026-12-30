// metrics_collector.cpp - System metrics collection implementation
#include "core/metrics_collector.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <dxgi.h>
#include <wrl/client.h>
#pragma comment(lib, "pdh.lib")
#pragma comment(lib, "dxgi.lib")
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/graphics/IOGraphicsLib.h>
#include <CoreFoundation/CoreFoundation.h>
#else
// Linux
#include <sys/sysinfo.h>
#include <fstream>
#endif

#ifndef _WIN32
#include "cyxwiz/device.h"
#include "cyxwiz/device_memory.h"
#endif

namespace cyxwiz::servernode::core {

namespace {
using Clock = std::chrono::steady_clock;
constexpr auto kInterval = std::chrono::seconds(1);
constexpr auto kLooksOn = std::chrono::seconds(5);  // who asked once will ask again
constexpr auto kOld = std::chrono::seconds(3);      // figures of before a pause
// A processor's or a card's use is that since the measurement before
constexpr auto kFirstSpan = std::chrono::milliseconds(300);
}  // namespace

// ========== NVML Types and Function Pointers ==========
#ifdef _WIN32

// NVML return type
typedef int nvmlReturn_t;
#define NVML_SUCCESS 0

// NVML device handle
typedef void* nvmlDevice_t;

// NVML memory info
typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

// NVML utilization
typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

// NVML function pointer types
typedef nvmlReturn_t (*nvmlInit_t)(void);
typedef nvmlReturn_t (*nvmlShutdown_t)(void);
typedef nvmlReturn_t (*nvmlDeviceGetCount_t)(unsigned int*);
typedef nvmlReturn_t (*nvmlDeviceGetHandleByIndex_t)(unsigned int, nvmlDevice_t*);
typedef nvmlReturn_t (*nvmlDeviceGetName_t)(nvmlDevice_t, char*, unsigned int);
typedef nvmlReturn_t (*nvmlDeviceGetMemoryInfo_t)(nvmlDevice_t, nvmlMemory_t*);
typedef nvmlReturn_t (*nvmlDeviceGetUtilizationRates_t)(nvmlDevice_t, nvmlUtilization_t*);
typedef nvmlReturn_t (*nvmlDeviceGetTemperature_t)(nvmlDevice_t, int, unsigned int*);
typedef nvmlReturn_t (*nvmlDeviceGetPowerUsage_t)(nvmlDevice_t, unsigned int*);
typedef nvmlReturn_t (*nvmlDeviceGetEncoderUtilization_t)(nvmlDevice_t, unsigned int*, unsigned int*);
typedef nvmlReturn_t (*nvmlDeviceGetDecoderUtilization_t)(nvmlDevice_t, unsigned int*, unsigned int*);

// NVML function pointers (dynamically loaded)
static HMODULE nvml_lib = nullptr;
static nvmlInit_t pNvmlInit = nullptr;
static nvmlShutdown_t pNvmlShutdown = nullptr;
static nvmlDeviceGetCount_t pNvmlDeviceGetCount = nullptr;
static nvmlDeviceGetHandleByIndex_t pNvmlDeviceGetHandleByIndex = nullptr;
static nvmlDeviceGetName_t pNvmlDeviceGetName = nullptr;
static nvmlDeviceGetMemoryInfo_t pNvmlDeviceGetMemoryInfo = nullptr;
static nvmlDeviceGetUtilizationRates_t pNvmlDeviceGetUtilizationRates = nullptr;
static nvmlDeviceGetTemperature_t pNvmlDeviceGetTemperature = nullptr;
static nvmlDeviceGetPowerUsage_t pNvmlDeviceGetPowerUsage = nullptr;
static nvmlDeviceGetEncoderUtilization_t pNvmlDeviceGetEncoderUtilization = nullptr;
static nvmlDeviceGetDecoderUtilization_t pNvmlDeviceGetDecoderUtilization = nullptr;

// Temperature sensor type
#define NVML_TEMPERATURE_GPU 0

static bool LoadNVML() {
    if (nvml_lib) return true;  // Already loaded

    nvml_lib = LoadLibraryA("nvml.dll");
    if (!nvml_lib) {
        spdlog::debug("NVML not found (nvml.dll) - NVIDIA metrics unavailable");
        return false;
    }

    pNvmlInit = (nvmlInit_t)GetProcAddress(nvml_lib, "nvmlInit_v2");
    pNvmlShutdown = (nvmlShutdown_t)GetProcAddress(nvml_lib, "nvmlShutdown");
    pNvmlDeviceGetCount = (nvmlDeviceGetCount_t)GetProcAddress(nvml_lib, "nvmlDeviceGetCount_v2");
    pNvmlDeviceGetHandleByIndex = (nvmlDeviceGetHandleByIndex_t)GetProcAddress(nvml_lib, "nvmlDeviceGetHandleByIndex_v2");
    pNvmlDeviceGetName = (nvmlDeviceGetName_t)GetProcAddress(nvml_lib, "nvmlDeviceGetName");
    pNvmlDeviceGetMemoryInfo = (nvmlDeviceGetMemoryInfo_t)GetProcAddress(nvml_lib, "nvmlDeviceGetMemoryInfo");
    pNvmlDeviceGetUtilizationRates = (nvmlDeviceGetUtilizationRates_t)GetProcAddress(nvml_lib, "nvmlDeviceGetUtilizationRates");
    pNvmlDeviceGetTemperature = (nvmlDeviceGetTemperature_t)GetProcAddress(nvml_lib, "nvmlDeviceGetTemperature");
    pNvmlDeviceGetPowerUsage = (nvmlDeviceGetPowerUsage_t)GetProcAddress(nvml_lib, "nvmlDeviceGetPowerUsage");
    pNvmlDeviceGetEncoderUtilization = (nvmlDeviceGetEncoderUtilization_t)GetProcAddress(nvml_lib, "nvmlDeviceGetEncoderUtilization");
    pNvmlDeviceGetDecoderUtilization = (nvmlDeviceGetDecoderUtilization_t)GetProcAddress(nvml_lib, "nvmlDeviceGetDecoderUtilization");

    if (!pNvmlInit || !pNvmlDeviceGetCount || !pNvmlDeviceGetHandleByIndex) {
        spdlog::warn("NVML loaded but essential functions not found");
        FreeLibrary(nvml_lib);
        nvml_lib = nullptr;
        return false;
    }

    spdlog::debug("NVML loaded successfully");
    return true;
}

static void UnloadNVML() {
    if (nvml_lib) {
        if (pNvmlShutdown) {
            pNvmlShutdown();
        }
        FreeLibrary(nvml_lib);
        nvml_lib = nullptr;
    }
}

// ========== AMD ADL Types and Function Pointers ==========

// ADL return codes
#define ADL_OK 0
#define ADL_ERR -1
#define ADL_ERR_NOT_INIT -2
#define ADL_ERR_INVALID_PARAM -3
#define ADL_ERR_NOT_SUPPORTED -8

// Maximum number of GL-Sync connectors per display
#define ADL_MAX_PATH 256

// ADL adapter info structure
typedef struct ADLAdapterInfo {
    int iSize;                          // Size of the structure
    int iAdapterIndex;                  // The ADL index handle
    char strUDID[ADL_MAX_PATH];         // UDID string
    int iBusNumber;                     // Bus number
    int iDeviceNumber;                  // Device number
    int iFunctionNumber;                // Function number
    int iVendorID;                      // Vendor ID
    char strAdapterName[ADL_MAX_PATH];  // Adapter name
    char strDisplayName[ADL_MAX_PATH];  // Display name
    int iPresent;                       // Present or not
    int iExist;                         // Exist or not
    char strDriverPath[ADL_MAX_PATH];   // Driver path
    char strDriverPathExt[ADL_MAX_PATH];// Driver path extension
    char strPNPString[ADL_MAX_PATH];    // PNP string
    int iOSDisplayIndex;                // OS display index
} ADLAdapterInfo, *LPADLAdapterInfo;

// ADL temperature structure
typedef struct ADLTemperature {
    int iSize;                  // Size of the structure
    int iTemperature;           // Temperature in millidegrees Celsius
} ADLTemperature;

// ADL PM activity structure (Overdrive5)
typedef struct ADLPMActivity {
    int iSize;                  // Size of the structure
    int iEngineClock;           // Current engine clock in 10kHz
    int iMemoryClock;           // Current memory clock in 10kHz
    int iVddc;                  // Current VDDC in mV
    int iActivityPercent;       // GPU activity percentage
    int iCurrentPerformanceLevel;// Current performance level
    int iCurrentBusSpeed;       // Current bus speed
    int iCurrentBusLanes;       // Current bus lanes
    int iMaximumBusLanes;       // Maximum bus lanes
    int iReserved;              // Reserved
} ADLPMActivity;

// ADL memory info (Overdrive6)
typedef struct ADLMemoryInfo {
    long long iMemorySize;      // Memory size in bytes
    char strMemoryType[ADL_MAX_PATH]; // Memory type string
    long long iMemoryBandwidth; // Memory bandwidth in bytes/s
} ADLMemoryInfo;

// Memory allocation callback for ADL
typedef void* (__stdcall *ADL_MAIN_MALLOC_CALLBACK)(int);

// ADL function pointer types
typedef int (*ADL_Main_Control_Create_t)(ADL_MAIN_MALLOC_CALLBACK, int);
typedef int (*ADL_Main_Control_Destroy_t)(void);
typedef int (*ADL_Adapter_NumberOfAdapters_Get_t)(int*);
typedef int (*ADL_Adapter_AdapterInfo_Get_t)(LPADLAdapterInfo, int);
typedef int (*ADL_Adapter_Active_Get_t)(int, int*);
typedef int (*ADL_Overdrive5_Temperature_Get_t)(int, int, ADLTemperature*);
typedef int (*ADL_Overdrive5_CurrentActivity_Get_t)(int, ADLPMActivity*);
typedef int (*ADL_Adapter_MemoryInfo_Get_t)(int, ADLMemoryInfo*);

// ADL function pointers (dynamically loaded)
static HMODULE adl_lib = nullptr;
static ADL_Main_Control_Create_t pADL_Main_Control_Create = nullptr;
static ADL_Main_Control_Destroy_t pADL_Main_Control_Destroy = nullptr;
static ADL_Adapter_NumberOfAdapters_Get_t pADL_Adapter_NumberOfAdapters_Get = nullptr;
static ADL_Adapter_AdapterInfo_Get_t pADL_Adapter_AdapterInfo_Get = nullptr;
static ADL_Adapter_Active_Get_t pADL_Adapter_Active_Get = nullptr;
static ADL_Overdrive5_Temperature_Get_t pADL_Overdrive5_Temperature_Get = nullptr;
static ADL_Overdrive5_CurrentActivity_Get_t pADL_Overdrive5_CurrentActivity_Get = nullptr;
static ADL_Adapter_MemoryInfo_Get_t pADL_Adapter_MemoryInfo_Get = nullptr;

// ADL global state
static std::vector<ADLAdapterInfo> adl_adapter_infos;
static std::vector<int> adl_adapter_indices;  // Active AMD adapter indices

// Memory allocation callback for ADL
static void* __stdcall ADL_Main_Memory_Alloc(int iSize) {
    void* lpBuffer = malloc(iSize);
    return lpBuffer;
}

static bool LoadADL() {
    if (adl_lib) return true;  // Already loaded

    // Try to load ADL (atiadlxx.dll for 64-bit, atiadlxy.dll for 32-bit)
    adl_lib = LoadLibraryA("atiadlxx.dll");
    if (!adl_lib) {
        adl_lib = LoadLibraryA("atiadlxy.dll");
    }

    if (!adl_lib) {
        spdlog::debug("ADL not found (atiadlxx.dll) - AMD metrics unavailable");
        return false;
    }

    // Load function pointers
    pADL_Main_Control_Create = (ADL_Main_Control_Create_t)GetProcAddress(adl_lib, "ADL_Main_Control_Create");
    pADL_Main_Control_Destroy = (ADL_Main_Control_Destroy_t)GetProcAddress(adl_lib, "ADL_Main_Control_Destroy");
    pADL_Adapter_NumberOfAdapters_Get = (ADL_Adapter_NumberOfAdapters_Get_t)GetProcAddress(adl_lib, "ADL_Adapter_NumberOfAdapters_Get");
    pADL_Adapter_AdapterInfo_Get = (ADL_Adapter_AdapterInfo_Get_t)GetProcAddress(adl_lib, "ADL_Adapter_AdapterInfo_Get");
    pADL_Adapter_Active_Get = (ADL_Adapter_Active_Get_t)GetProcAddress(adl_lib, "ADL_Adapter_Active_Get");
    pADL_Overdrive5_Temperature_Get = (ADL_Overdrive5_Temperature_Get_t)GetProcAddress(adl_lib, "ADL_Overdrive5_Temperature_Get");
    pADL_Overdrive5_CurrentActivity_Get = (ADL_Overdrive5_CurrentActivity_Get_t)GetProcAddress(adl_lib, "ADL_Overdrive5_CurrentActivity_Get");
    pADL_Adapter_MemoryInfo_Get = (ADL_Adapter_MemoryInfo_Get_t)GetProcAddress(adl_lib, "ADL_Adapter_MemoryInfo_Get");

    if (!pADL_Main_Control_Create || !pADL_Adapter_NumberOfAdapters_Get) {
        spdlog::warn("ADL loaded but essential functions not found");
        FreeLibrary(adl_lib);
        adl_lib = nullptr;
        return false;
    }

    spdlog::debug("ADL loaded successfully");
    return true;
}

static void UnloadADL() {
    if (adl_lib) {
        if (pADL_Main_Control_Destroy) {
            pADL_Main_Control_Destroy();
        }
        FreeLibrary(adl_lib);
        adl_lib = nullptr;
        adl_adapter_infos.clear();
        adl_adapter_indices.clear();
    }
}

// ========== The counters of Windows ==========

namespace {

// How busy the cards are whose maker gives no library, in the way of the Task Manager:
// a card is as busy as the busiest of its engines, and an engine is used by many programs.
class EngineCounters {
public:
    EngineCounters() {
        if (PdhOpenQueryA(nullptr, 0, &query_) == ERROR_SUCCESS &&
            PdhAddEnglishCounterA(query_, "\\GPU Engine(*)\\Utilization Percentage", 0, &counter_) != ERROR_SUCCESS) {
            counter_ = nullptr;
        }
    }
    ~EngineCounters() {
        if (query_) PdhCloseQuery(query_);
    }
    EngineCounters(const EngineCounters&) = delete;
    EngineCounters& operator=(const EngineCounters&) = delete;

    void Read() {
        engines_.clear();
        known_ = false;
        if (!counter_ || PdhCollectQueryData(query_) != ERROR_SUCCESS) return;
        DWORD bytes = 0, count = 0;
        if (PdhGetFormattedCounterArrayA(counter_, PDH_FMT_DOUBLE, &bytes, &count, nullptr) !=
            static_cast<PDH_STATUS>(PDH_MORE_DATA)) {
            return;
        }
        std::vector<char> buffer(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_A*>(buffer.data());
        if (PdhGetFormattedCounterArrayA(counter_, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS) return;
        known_ = true;
        for (DWORD i = 0; i < count; ++i) {
            // pid_4312_luid_0x00000000_0x0000C787_phys_0_eng_0_engtype_3D
            const std::string name = items[i].szName;
            const auto luid = name.find("luid_");
            if (luid == std::string::npos || items[i].FmtValue.CStatus > PDH_CSTATUS_NEW_DATA) continue;
            engines_[name.substr(luid)] += items[i].FmtValue.doubleValue;
        }
    }

    // Below 0: this system does not say
    float Of(const std::string& luid) const {
        if (!known_) return -1.0f;
        double busiest = 0.0;
        for (const auto& [engine, percent] : engines_) {
            if (engine.rfind(luid, 0) == 0) busiest = std::max(busiest, percent);
        }
        return static_cast<float>(std::min(busiest / 100.0, 1.0));
    }

private:
    PDH_HQUERY query_ = nullptr;
    PDH_HCOUNTER counter_ = nullptr;
    std::unordered_map<std::string, double> engines_;
    bool known_ = false;
};

}  // namespace

#endif // _WIN32

namespace {
struct Card {
    GPUMetrics is;  // what does not change: its name, maker and memory
#ifdef _WIN32
    nvmlDevice_t nvml = nullptr;
    int adl = -1;      // the adapter's number at AMD's library
    std::string luid;  // its name in the counters of Windows
#else
    std::string uuid;
#endif
};
}  // namespace

#ifdef _WIN32

// NVIDIA's cards and AMD's adapters, as their makers' libraries know them
static std::vector<std::pair<nvmlDevice_t, std::string>> FindNvidiaCards() {
    std::vector<std::pair<nvmlDevice_t, std::string>> cards;
    if (!LoadNVML()) return cards;
    if (pNvmlInit() != NVML_SUCCESS) {
        spdlog::warn("NVML initialization failed");
        FreeLibrary(nvml_lib);
        nvml_lib = nullptr;
        return cards;
    }
    unsigned int count = 0;
    if (pNvmlDeviceGetCount(&count) != NVML_SUCCESS) return cards;
    for (unsigned int i = 0; i < count; ++i) {
        nvmlDevice_t device = nullptr;
        if (pNvmlDeviceGetHandleByIndex(i, &device) != NVML_SUCCESS) continue;
        char name[256] = {0};
        if (pNvmlDeviceGetName) pNvmlDeviceGetName(device, name, sizeof(name));
        cards.emplace_back(device, name);
    }
    spdlog::debug("NVML: {} NVIDIA card(s)", cards.size());
    return cards;
}

static void FindAmdAdapters() {
    if (!LoadADL()) return;
    if (pADL_Main_Control_Create(ADL_Main_Memory_Alloc, 1) != ADL_OK) {
        spdlog::warn("ADL initialization failed");
        FreeLibrary(adl_lib);
        adl_lib = nullptr;
        return;
    }
    int count = 0;
    if (pADL_Adapter_NumberOfAdapters_Get(&count) != ADL_OK || count <= 0) return;
    adl_adapter_infos.resize(count);
    if (!pADL_Adapter_AdapterInfo_Get ||
        pADL_Adapter_AdapterInfo_Get(adl_adapter_infos.data(), sizeof(ADLAdapterInfo) * count) != ADL_OK) {
        return;
    }
    for (int i = 0; i < count; ++i) {
        int active = 0;
        if (!pADL_Adapter_Active_Get ||
            pADL_Adapter_Active_Get(adl_adapter_infos[i].iAdapterIndex, &active) != ADL_OK || !active) {
            continue;
        }
        // One card has an adapter for each of its screens
        const bool listed = std::any_of(adl_adapter_indices.begin(), adl_adapter_indices.end(), [&](int other) {
            return adl_adapter_infos[other].iBusNumber == adl_adapter_infos[i].iBusNumber;
        });
        if (!listed) adl_adapter_indices.push_back(i);
    }
    spdlog::debug("ADL: {} AMD card(s)", adl_adapter_indices.size());
}

static void AskNvml(nvmlDevice_t device, GPUMetrics& gpu) {
    nvmlUtilization_t use;
    if (pNvmlDeviceGetUtilizationRates && pNvmlDeviceGetUtilizationRates(device, &use) == NVML_SUCCESS) {
        gpu.usage_3d = use.gpu / 100.0f;
        gpu.usage_known = true;
    }
    nvmlMemory_t memory;
    if (pNvmlDeviceGetMemoryInfo && pNvmlDeviceGetMemoryInfo(device, &memory) == NVML_SUCCESS) {
        gpu.vram_used_bytes = memory.used;
        gpu.vram_total_bytes = memory.total;
    }
    unsigned int value = 0, period = 0;
    if (pNvmlDeviceGetTemperature && pNvmlDeviceGetTemperature(device, NVML_TEMPERATURE_GPU, &value) == NVML_SUCCESS) {
        gpu.temperature_celsius = static_cast<float>(value);
    }
    if (pNvmlDeviceGetPowerUsage && pNvmlDeviceGetPowerUsage(device, &value) == NVML_SUCCESS) {
        gpu.power_watts = value / 1000.0f;
    }
    if (pNvmlDeviceGetEncoderUtilization && pNvmlDeviceGetEncoderUtilization(device, &value, &period) == NVML_SUCCESS) {
        gpu.usage_video_encode = value / 100.0f;
    }
    if (pNvmlDeviceGetDecoderUtilization && pNvmlDeviceGetDecoderUtilization(device, &value, &period) == NVML_SUCCESS) {
        gpu.usage_video_decode = value / 100.0f;
    }
}

static void AskAdl(int adapter, GPUMetrics& gpu) {
    ADLPMActivity activity{};
    activity.iSize = sizeof(activity);
    if (pADL_Overdrive5_CurrentActivity_Get && pADL_Overdrive5_CurrentActivity_Get(adapter, &activity) == ADL_OK) {
        gpu.usage_3d = activity.iActivityPercent / 100.0f;
        gpu.usage_known = true;
    }
    ADLTemperature temperature{};
    temperature.iSize = sizeof(temperature);
    // Thermal controller 0 is typically the card
    if (pADL_Overdrive5_Temperature_Get && pADL_Overdrive5_Temperature_Get(adapter, 0, &temperature) == ADL_OK) {
        gpu.temperature_celsius = temperature.iTemperature / 1000.0f;
    }
    ADLMemoryInfo memory{};
    if (pADL_Adapter_MemoryInfo_Get && pADL_Adapter_MemoryInfo_Get(adapter, &memory) == ADL_OK) {
        gpu.vram_total_bytes = static_cast<size_t>(memory.iMemorySize);
    }
}

#endif  // _WIN32

#ifdef __APPLE__
static float MacCardUse(int device_id);
#endif

// ========== What the figures are asked with ==========

struct MetricsCollector::Sources {
    std::mutex mutex;  // of all here

    ~Sources() {
#ifdef _WIN32
        if (cpu_query) PdhCloseQuery(cpu_query);
        UnloadNVML();
        UnloadADL();
#endif
    }

    // The list of the cards: read once, and again when Windows says that it changed
    const std::vector<Card>& Cards();
    void Ask(const Card& card, GPUMetrics& gpu);
    float ProcessorUse();

    std::vector<Card> cards;
#ifdef _WIN32
    bool makers_asked = false;
    std::vector<std::pair<nvmlDevice_t, std::string>> nvidia;
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    std::unique_ptr<EngineCounters> engines;  // once a card needs them
    PDH_HQUERY cpu_query = nullptr;
    PDH_HCOUNTER cpu_counter = nullptr;
#else
    bool cards_read = false;
    unsigned long long cpu_idle = 0, cpu_total = 0;
#endif
};

#ifdef _WIN32

const std::vector<Card>& MetricsCollector::Sources::Cards() {
    if (factory && factory->IsCurrent()) return cards;
    if (!std::exchange(makers_asked, true)) {
        nvidia = FindNvidiaCards();
        FindAmdAdapters();
    }
    cards.clear();
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.ReleaseAndGetAddressOf())))) {
        spdlog::debug("Failed to create DXGI factory");
        return cards;
    }
    // Two cards of one name: each has its own at the library of their maker
    auto nvidia_left = nvidia;
    auto amd_left = adl_adapter_indices;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        char name[256] = {0};
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof(name), nullptr, nullptr);

        Card card;
        auto& gpu = card.is;
        gpu.device_id = static_cast<int>(cards.size());
        gpu.name = name;
        gpu.is_nvidia = desc.VendorId == 0x10DE;
        gpu.vendor = gpu.is_nvidia ? "NVIDIA" : desc.VendorId == 0x1002 ? "AMD" : desc.VendorId == 0x8086 ? "Intel" : "Unknown";
        gpu.vram_total_bytes = desc.DedicatedVideoMemory;
        char luid[64];
        std::snprintf(luid, sizeof(luid), "luid_0x%08X_0x%08X_", static_cast<unsigned>(desc.AdapterLuid.HighPart),
                      static_cast<unsigned>(desc.AdapterLuid.LowPart));
        card.luid = luid;

        // The libraries' names can lack the maker's
        const auto same = [&](const std::string& other) {
            return !other.empty() && (gpu.name.find(other) != std::string::npos || other.find(gpu.name) != std::string::npos);
        };
        if (gpu.is_nvidia) {
            const auto found = std::find_if(nvidia_left.begin(), nvidia_left.end(), [&](const auto& one) { return same(one.second); });
            if (found != nvidia_left.end()) {
                card.nvml = found->first;
                nvidia_left.erase(found);
            }
        } else if (desc.VendorId == 0x1002) {
            const auto called = [&](int one) { return std::string(adl_adapter_infos[one].strAdapterName); };
            auto found = std::find_if(amd_left.begin(), amd_left.end(), [&](int one) { return same(called(one)); });
            if (found == amd_left.end() && gpu.name.find("Radeon") != std::string::npos) {
                found = std::find_if(amd_left.begin(), amd_left.end(),
                                     [&](int one) { return called(one).find("Radeon") != std::string::npos; });
            }
            if (found != amd_left.end()) {
                card.adl = adl_adapter_infos[*found].iAdapterIndex;
                amd_left.erase(found);
            }
        } else if (desc.SharedSystemMemory > 0) {
            gpu.vram_total_bytes = desc.SharedSystemMemory;  // a processor's own graphics compute in the computer's memory
        }
        spdlog::debug("Graphics card {}: {}", gpu.device_id, gpu.name);
        cards.push_back(std::move(card));
    }
    return cards;
}

void MetricsCollector::Sources::Ask(const Card& card, GPUMetrics& gpu) {
    if (card.nvml) AskNvml(card.nvml, gpu);
    if (card.adl >= 0) AskAdl(card.adl, gpu);
    if (gpu.usage_known || !engines) return;
    const float use = engines->Of(card.luid);
    gpu.usage_known = use >= 0.0f;
    gpu.usage_3d = std::max(use, 0.0f);
}

float MetricsCollector::Sources::ProcessorUse() {
    if (!cpu_query) {
        if (PdhOpenQueryA(nullptr, 0, &cpu_query) != ERROR_SUCCESS) return 0.0f;
        PdhAddEnglishCounterA(cpu_query, "\\Processor(_Total)\\% Processor Time", 0, &cpu_counter);
    }
    PDH_FMT_COUNTERVALUE value;
    if (!cpu_counter || PdhCollectQueryData(cpu_query) != ERROR_SUCCESS ||
        PdhGetFormattedCounterValue(cpu_counter, PDH_FMT_DOUBLE, nullptr, &value) != ERROR_SUCCESS) {
        return 0.0f;  // the first time: it counts from now on
    }
    return static_cast<float>(value.doubleValue) / 100.0f;
}

static void AskMemory(SystemMetrics& metrics) {
    MEMORYSTATUSEX memory;
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory)) return;
    metrics.ram_total_bytes = memory.ullTotalPhys;
    metrics.ram_used_bytes = memory.ullTotalPhys - memory.ullAvailPhys;
}

#else

const std::vector<Card>& MetricsCollector::Sources::Cards() {
    if (std::exchange(cards_read, true)) return cards;
    try {
        // Starts the compute libraries: nothing for every second
        for (const auto& device : cyxwiz::Device::GetAvailableDevices()) {
            if (device.type == cyxwiz::DeviceType::CPU) continue;
            const auto named = [&](const char* part) { return device.name.find(part) != std::string::npos; };
            Card card;
            auto& gpu = card.is;
            gpu.device_id = device.device_id;
            gpu.name = device.name;
            gpu.is_nvidia = device.type == cyxwiz::DeviceType::CUDA;
            gpu.vendor = gpu.is_nvidia                                      ? "NVIDIA"
                         : named("Intel") || named("Iris") || named("UHD") ? "Intel"
                         : named("AMD") || named("Radeon")                 ? "AMD"
                                                                           : "Unknown";
            gpu.vram_total_bytes = device.memory_total;
            card.uuid = device.hardware_uuid;
            cards.push_back(std::move(card));
        }
    } catch (const std::exception& e) {
        spdlog::warn("Failed to enumerate GPUs via backend: {}", e.what());
    }
    return cards;
}

void MetricsCollector::Sources::Ask(const Card& card, GPUMetrics& gpu) {
    // Without an id the answer could be another card's
    if (!card.uuid.empty()) {
        if (const auto memory = cyxwiz::ReadDeviceMemoryFree(card.uuid); memory.known) {
            gpu.vram_total_bytes = memory.total_bytes;
            gpu.vram_used_bytes = memory.total_bytes - memory.free_bytes;
        }
    }
#ifdef __APPLE__
    const float use = MacCardUse(gpu.device_id);
    gpu.usage_known = use >= 0.0f;
    gpu.usage_3d = std::max(use, 0.0f);
#endif
}

float MetricsCollector::Sources::ProcessorUse() {
    unsigned long long total = 0, idle = 0;
#ifdef __APPLE__
    host_cpu_load_info_data_t ticks;
    mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
    if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&ticks, &count) != KERN_SUCCESS) return 0.0f;
    for (int i = 0; i < CPU_STATE_MAX; i++) total += ticks.cpu_ticks[i];
    idle = ticks.cpu_ticks[CPU_STATE_IDLE];
#else
    std::string cpu;
    unsigned long long user = 0, nice = 0, system = 0, idling = 0, iowait = 0, irq = 0, softirq = 0;
    std::ifstream stat("/proc/stat");
    if (!(stat >> cpu >> user >> nice >> system >> idling >> iowait >> irq >> softirq)) return 0.0f;
    total = user + nice + system + idling + iowait + irq + softirq;
    idle = idling + iowait;
#endif
    const auto total_before = std::exchange(cpu_total, total);
    const auto idle_before = std::exchange(cpu_idle, idle);
    if (total_before == 0 || total <= total_before || idle < idle_before) return 0.0f;
    return std::max(0.0f, 1.0f - static_cast<float>(idle - idle_before) / static_cast<float>(total - total_before));
}

#ifdef __APPLE__

static void AskMemory(SystemMetrics& metrics) {
    int mib[2] = { CTL_HW, HW_MEMSIZE };
    int64_t total = 0;
    size_t length = sizeof(total);
    if (sysctl(mib, 2, &total, &length, NULL, 0) == 0) metrics.ram_total_bytes = static_cast<size_t>(total);

    vm_size_t page_size = 0;
    vm_statistics64_data_t memory;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    host_page_size(mach_host_self(), &page_size);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&memory, &count) != KERN_SUCCESS) return;
    metrics.ram_used_bytes = (memory.wire_count + memory.active_count + memory.compressor_page_count) * page_size;
}

// How busy the driver of this card says it is. Below 0: it does not say
static float MacCardUse(int device_id) {
    io_iterator_t cards = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &cards) != kIOReturnSuccess) {
        return -1.0f;
    }
    float use = -1.0f;
    io_service_t card;
    for (int i = 0; (card = IOIteratorNext(cards)); ++i) {
        if (i == device_id) {
            const CFTypeRef statistics =
                IORegistryEntryCreateCFProperty(card, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, kNilOptions);
            if (statistics && CFGetTypeID(statistics) == CFDictionaryGetTypeID()) {
                for (const CFStringRef key : {CFSTR("Device Utilization %"), CFSTR("GPU Activity(%)")}) {
                    const CFTypeRef value = CFDictionaryGetValue((CFDictionaryRef)statistics, key);
                    double percent = 0.0;
                    if (value && CFGetTypeID(value) == CFNumberGetTypeID() &&
                        CFNumberGetValue((CFNumberRef)value, kCFNumberDoubleType, &percent)) {
                        use = static_cast<float>(std::clamp(percent / 100.0, 0.0, 1.0));
                        break;
                    }
                }
            }
            if (statistics) CFRelease(statistics);
        }
        IOObjectRelease(card);
    }
    IOObjectRelease(cards);
    return use;
}

#else

static void AskMemory(SystemMetrics& metrics) {
    struct sysinfo info;
    if (sysinfo(&info) != 0) return;
    metrics.ram_total_bytes = info.totalram * info.mem_unit;
    metrics.ram_used_bytes = (info.totalram - info.freeram) * info.mem_unit;
}

#endif
#endif  // _WIN32

// ========== MetricsCollector ==========

MetricsCollector::MetricsCollector() : sources_(std::make_unique<Sources>()) {}

MetricsCollector::~MetricsCollector() {
    StopCollection();
}

void MetricsCollector::StartCollection() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_) return;
    running_ = true;
    collection_thread_ = std::thread(&MetricsCollector::CollectionLoop, this);
}

void MetricsCollector::StopCollection() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
    }
    wake_.notify_all();
    fresh_.notify_all();
    if (collection_thread_.joinable()) collection_thread_.join();
}

void MetricsCollector::MeasureWhile(std::function<bool()> busy) {
    std::lock_guard<std::mutex> lock(mutex_);
    busy_ = std::move(busy);
}

SystemMetrics MetricsCollector::GetCurrentMetrics() {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto now = asked_ = Clock::now();
    if (running_ && now - measured_at_ > kOld) {
        wake_.notify_all();
        // Not longer: a driver that hangs must not hold up who asks
        fresh_.wait_for(lock, std::chrono::seconds(2), [&] { return measured_at_ >= now || !running_; });
    }
    return current_metrics_;
}

std::vector<GPUMetrics> MetricsCollector::Cards() {
    std::lock_guard<std::mutex> lock(sources_->mutex);
    std::vector<GPUMetrics> cards;
    for (const auto& card : sources_->Cards()) cards.push_back(card.is);
    return cards;
}

int MetricsCollector::Measured() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return measured_;
}

void MetricsCollector::CollectionLoop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (running_) {
        const auto start = Clock::now();
        if (start - asked_ > kLooksOn && !(busy_ && busy_())) {
            wake_.wait_for(lock, kInterval);
            continue;
        }
        if (start - measured_at_ > kOld) {
            lock.unlock();
            Measure();  // from here on it counts
            lock.lock();
            if (wake_.wait_for(lock, kFirstSpan, [&] { return !running_; })) return;
        }
        lock.unlock();
        auto metrics = Measure();
        lock.lock();
        current_metrics_ = std::move(metrics);
        measured_at_ = Clock::now();
        ++measured_;
        fresh_.notify_all();
        wake_.wait_until(lock, start + kInterval, [&] { return !running_; });
    }
}

SystemMetrics MetricsCollector::Measure() {
    std::lock_guard<std::mutex> lock(sources_->mutex);
    SystemMetrics metrics;
    metrics.cpu_usage = sources_->ProcessorUse();
    AskMemory(metrics);
    if (metrics.ram_total_bytes > 0) {
        metrics.ram_usage = static_cast<float>(metrics.ram_used_bytes) / metrics.ram_total_bytes;
    }

    const auto& cards = sources_->Cards();
#ifdef _WIN32
    if (!sources_->engines && std::any_of(cards.begin(), cards.end(), [](const Card& card) { return !card.nvml && card.adl < 0; })) {
        sources_->engines = std::make_unique<EngineCounters>();
    }
    if (sources_->engines) sources_->engines->Read();
#endif
    for (const auto& card : cards) {
        auto gpu = card.is;
        sources_->Ask(card, gpu);
        if (gpu.vram_total_bytes > 0) gpu.memory_usage = static_cast<float>(gpu.vram_used_bytes) / gpu.vram_total_bytes;
        metrics.gpus.push_back(std::move(gpu));
    }
    metrics.gpu_count = static_cast<int>(metrics.gpus.size());

    // The one that the figures for the whole machine mean: NVIDIA's before another
    if (!metrics.gpus.empty()) {
        const auto nvidia = std::find_if(metrics.gpus.begin(), metrics.gpus.end(), [](const auto& gpu) { return gpu.is_nvidia; });
        const auto& primary = nvidia != metrics.gpus.end() ? *nvidia : metrics.gpus.front();
        metrics.gpu_usage = primary.usage_3d;
        metrics.vram_used_bytes = primary.vram_used_bytes;
        metrics.vram_total_bytes = primary.vram_total_bytes;
        metrics.vram_usage = primary.memory_usage;
        metrics.temperature_celsius = primary.temperature_celsius;
        metrics.power_watts = primary.power_watts;
    }
    return metrics;
}

} // namespace cyxwiz::servernode::core
